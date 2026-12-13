# Apple Silicon (MPS) で未対応演算があった際に自動でCPUへフォールバックさせクラッシュを防ぐ
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"


def load_depth_model(model_id: str = DEFAULT_DEPTH_MODEL_ID):
    """
    Depth Anything V2 のプロセッサとモデルをロードし、推論デバイスと共に返す。
    呼び出し側（app.py）で @st.cache_resource によりキャッシュされることを想定。
    """
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    processor = AutoImageProcessor.from_pretrained(model_id)
    # MPS は float64 非対応のため、モデル全体を float32 に統一してからデバイスへ載せる
    model = (
        AutoModelForDepthEstimation.from_pretrained(model_id, torch_dtype=torch.float32)
        .float()
        .to(device)
        .eval()
    )
    return processor, model, device


def predict_depth_f32(
    img_8bit_rgb: np.ndarray,
    out_w: int,
    out_h: int,
    processor,
    model,
    device: str,
    invert: bool = False,
) -> np.ndarray:
    """
    8-bit RGB画像から (out_h, out_w) の np.float32 デプスマップ [0.0, 1.0] を生成する。
    invert=True の場合は極性を反転（手前＝黒 / 奥＝白）。
    """
    pil_img = Image.fromarray(np.ascontiguousarray(img_8bit_rgb, dtype=np.uint8))

    inputs = processor(images=pil_img, return_tensors="pt")
    # MPS クラッシュ防止：入力テンソルをすべて float32 に統一してからデバイスへ転送
    clean_inputs = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            t = value.to(torch.float32)
            clean_inputs[key] = t.to(device)
        else:
            clean_inputs[key] = value

    with torch.no_grad():
        outputs = model(**clean_inputs)

    # 出力解像度へ bicubic リサイズ（float32 厳守）
    pred = outputs.predicted_depth.unsqueeze(1).to(torch.float32)
    depth_resized = F.interpolate(
        pred, size=(out_h, out_w), mode="bicubic", align_corners=False
    )

    depth_np = depth_resized.squeeze().detach().cpu().numpy().astype(np.float32)

    # 最小・最大で [0.0, 1.0] へ正規化（ゼロ除算ガード、float32 厳守）
    d_min = np.float32(depth_np.min())
    d_max = np.float32(depth_np.max())
    if float(d_max - d_min) > 1e-8:
        depth_norm = ((depth_np - d_min) / (d_max - d_min)).astype(np.float32)
    else:
        depth_norm = np.zeros_like(depth_np, dtype=np.float32)
    depth_norm = np.clip(depth_norm, 0.0, 1.0).astype(np.float32)

    if invert:
        depth_norm = (1.0 - depth_norm).astype(np.float32)

    return depth_norm


def build_layer_depth_bundle(
    depth_f32: np.ndarray,
    exclusive_layers: List[Tuple[str, np.ndarray]],
) -> Dict:
    """
    全体デプスマップと排他レイヤーから、レイヤー別デプス出力に必要なデータを構築する。

    戻り値:
      depth_rgb_16: 全体深度を16-bit RGB（3チャンネル同一値）へ変換した (H, W, 3) uint16
      layers: [{"tag", "alpha_f32", "local_depth_f32"}, ...]
        - local_depth_f32: マスク領域内の1%〜99%パーセンタイルで0〜1フル階調へ
          再ストレッチし、領域外を0に落とした (H, W) float32
    """
    depth_f32 = np.clip(np.asarray(depth_f32, dtype=np.float32), 0.0, 1.0)
    d16 = (depth_f32 * 65535.0).round().astype(np.uint16)
    depth_rgb_16 = np.dstack([d16, d16, d16])

    layers: List[Dict] = []
    for layer_tag, alpha_f32 in exclusive_layers:
        alpha_f32 = np.clip(np.asarray(alpha_f32, dtype=np.float32), 0.0, 1.0)
        region = alpha_f32 > 0.05

        local_norm = depth_f32.copy()
        if bool(region.any()):
            values = depth_f32[region].astype(np.float32)
            lo = np.percentile(values, 1).astype(np.float32)
            hi = np.percentile(values, 99).astype(np.float32)
            if float(hi - lo) > 1e-5:
                local_norm = np.clip(
                    ((depth_f32 - lo) / (hi - lo)).astype(np.float32), 0.0, 1.0
                )
            # hi - lo <= 1e-5 の場合は元の深度値をそのまま維持

        # 領域外は0に落としてマスク形状に沿わせる
        local_d_f32 = (local_norm * alpha_f32).astype(np.float32)
        layers.append(
            {"tag": layer_tag, "alpha_f32": alpha_f32, "local_depth_f32": local_d_f32}
        )

    return {"depth_rgb_16": depth_rgb_16, "layers": layers}


def make_depth_preview_u8(
    depth_f32: np.ndarray,
    max_side: int = 900,
    alpha_f32: np.ndarray = None,
) -> np.ndarray:
    """
    表示用の軽量8-bitプレビュー配列を返す。
    alpha_f32 があれば RGBA（チェッカーボード確認用）、なければ RGB グレースケール。
    """
    import cv2

    depth_f32 = np.clip(np.asarray(depth_f32, dtype=np.float32), 0.0, 1.0)
    h, w = depth_f32.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    pw, ph = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(depth_f32, (pw, ph), interpolation=cv2.INTER_AREA)

    g8 = (small * 255.0).round().astype(np.uint8)
    rgb8 = np.dstack([g8, g8, g8])

    if alpha_f32 is None:
        return rgb8

    alpha_f32 = np.clip(np.asarray(alpha_f32, dtype=np.float32), 0.0, 1.0)
    a_small = cv2.resize(alpha_f32, (pw, ph), interpolation=cv2.INTER_AREA)
    a8 = (a_small * 255.0).round().astype(np.uint8)
    return np.dstack([rgb8, a8])
