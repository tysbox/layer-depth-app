"""
depth_engine.py (v2: High-Relief Tiled Depth + Built-in Relief Accentuation + Linear EXR)

Depth Anything V2 Large (Hugging Face Transformers) による高速デプスマップ生成と、
Vathography 準拠の Relief Accentuation (Paris/Aubry Local Laplacian Filter) を
1ファイルに統合したモジュールです。

特徴:
- Apple Silicon (MPS) 環境での float64 混入クラッシュを防ぐため、全演算を float32 で統一。
- Relief Accentuation 前提で最初から立体感・彫りの深い Depth Map を生成する
  「Fast Tiled Depth (グローバル＋オーバーラップタイル＋ラプラシアン周波数融合)」と
  「Fast Guided Filter エッジ吸着＋マイクロ立体ガイド」を内蔵。
- Vathography App の Relief Accentuation (Lv.1〜6, alpha=0.5, beta=0.4) を
  PyTorch GPU (MPS/CUDA) 高速化＋OpenCV CPU フォールバックでネイティブ実装。
- 32-bit Float / 16-bit Half-Float Linear EXR 書き出し対応。
"""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"

# 選択可能な深度モデル定義 (UIドロップダウン用)
DEPTH_MODEL_OPTIONS: Dict[str, Dict[str, str]] = {
    "Depth Anything V2 Large（推奨・高速・商用可）": {
        "model_id": "depth-anything/Depth-Anything-V2-Large-hf",
        "kind": "relative",
        "note": "商用利用可。Fast Tiled Depth と組み合わせることで数秒で彫りの深い高精細デプスを生成します。",
    },
    "Depth Anything V2 Metric Outdoor（屋外・中遠景の立体配分重視）": {
        "model_id": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        "kind": "metric",
        "note": "距離の線形性が高く、建築・庭園・山並みの中景〜遠景が潰れにくいモデル（対数逆深度へ自動変換）。",
    },
    "Apple Depth Pro（超高精細エッジ・※研究/非商用限定）": {
        "model_id": "apple/DepthPro-hf",
        "kind": "metric",
        "note": "枝葉や建築の微細輪郭が極めて鋭いモデル。※Apple独自ライセンスのため非商用・研究用途限定。",
    },
}

# Relief Accentuation レベル別しきい値 (Vathography 公式仕様準拠)
RELIEF_LEVEL_THRESHOLDS: Dict[int, float] = {
    1: 0.015,
    2: 0.030,
    3: 0.050,
    4: 0.070,
    5: 0.090,
    6: 0.110,
}


def get_depth_device() -> str:
    """利用可能な最適デバイスを返す (cuda > mps > cpu)。"""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_depth_model(
    model_id: str = DEFAULT_DEPTH_MODEL_ID,
    device: Optional[str] = None,
) -> Tuple[AutoImageProcessor, AutoModelForDepthEstimation, str]:
    """
    深度推定モデルを float32 固定で読み込む。
    Streamlit アプリから呼ぶ場合は、呼び出し側で @st.cache_resource でラップしてください。
    Apple Depth Pro 等、AutoImageProcessor 非対応モデルはフォールバック処理を行う。
    """
    dev = device or get_depth_device()
    
    # Apple Depth Pro 等、AutoImageProcessor 非対応モデルの処理
    if "DepthPro" in model_id or "depthpro" in model_id.lower():
        # Depth Pro は専用プロセッサが必要だが、現行 transformers では未対応
        # Depth Anything V2 Large にフォールバック
        import warnings
        warnings.warn(
            f"Model '{model_id}' は AutoImageProcessor 非対応のため、"
            f"Depth Anything V2 Large にフォールバックします。",
            UserWarning
        )
        model_id = "depth-anything/Depth-Anything-V2-Large-hf"
    
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = (
        AutoModelForDepthEstimation.from_pretrained(model_id)
        .to(device=dev, dtype=torch.float32)
        .eval()
    )
    return processor, model, dev


def _normalize_raw_depth(
    raw_depth: np.ndarray,
    model_kind: str = "relative",
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> np.ndarray:
    """
    モデルの生出力を「手前=1.0 (白), 奥=0.0 (黒)」の [0.0, 1.0] float32 へ変換。
    - relative (Depth Anything V2 標準): 値が大きいほど手前 (disparity)
    - metric (Metric / Depth Pro): 値が大きいほど奥 (メートル距離) -> 対数逆深度で自然な立体配分へ変換
    """
    d = np.asarray(raw_depth, dtype=np.float32)
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if model_kind == "metric":
        # 距離 d (m) を -log(1 + d) に変換して手前が大きく、中遠景の立体も残す
        d = -np.log1p(np.maximum(d, np.float32(0.0))).astype(np.float32)

    lo = float(np.percentile(d, p_low))
    hi = float(np.percentile(d, p_high))
    if hi - lo > 1e-6:
        out = np.clip((d - np.float32(lo)) / np.float32(hi - lo), np.float32(0.0), np.float32(1.0))
    else:
        d_min, d_max = float(d.min()), float(d.max())
        if d_max - d_min > 1e-6:
            out = (d - np.float32(d_min)) / np.float32(d_max - d_min)
        else:
            out = np.zeros_like(d, dtype=np.float32)
    return np.clip(out, np.float32(0.0), np.float32(1.0)).astype(np.float32)


def _infer_single_pass_raw(
    img_8bit_rgb: np.ndarray,
    out_w: int,
    out_h: int,
    processor: AutoImageProcessor,
    model: AutoModelForDepthEstimation,
    device: str,
) -> np.ndarray:
    """単一パスで生深度配列 (out_h, out_w) float32 を推定する内部ヘルパー。"""
    if img_8bit_rgb.dtype != np.uint8:
        img_8bit_rgb = np.clip(img_8bit_rgb, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(img_8bit_rgb, mode="RGB")
    inputs = processor(images=pil_img, return_tensors="pt")
    inputs = {
        k: (
            v.to(device=device, dtype=torch.float32)
            if torch.is_floating_point(v)
            else v.to(device)
        )
        for k, v in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)
        pred = outputs.predicted_depth
        if pred.ndim == 2:
            pred = pred.unsqueeze(0).unsqueeze(0)
        elif pred.ndim == 3:
            pred = pred.unsqueeze(1)
        pred = pred.to(torch.float32)
        resized = (
            F.interpolate(
                pred,
                size=(int(out_h), int(out_w)),
                mode="bicubic",
                align_corners=False,
            )
            .squeeze()
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
    return resized


# ==============================================================================
# 1. ピラミッド・エッジ保存ガイド・タイル融合ユーティリティ
# ==============================================================================

def _build_gaussian_pyramid_np(img: np.ndarray, num_levels: int) -> List[np.ndarray]:
    gp = [img.astype(np.float32)]
    cur = gp[0]
    for _ in range(num_levels - 1):
        cur = cv2.pyrDown(cur)
        gp.append(cur)
    return gp


def _build_laplacian_pyramid_np(img: np.ndarray, num_levels: int) -> List[np.ndarray]:
    gp = _build_gaussian_pyramid_np(img, num_levels)
    lp: List[np.ndarray] = []
    for i in range(num_levels - 1):
        up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        lp.append((gp[i] - up).astype(np.float32))
    lp.append(gp[-1])
    return lp


def _collapse_laplacian_pyramid_np(lp: List[np.ndarray]) -> np.ndarray:
    cur = lp[-1]
    for i in range(len(lp) - 2, -1, -1):
        up = cv2.pyrUp(cur, dstsize=(lp[i].shape[1], lp[i].shape[0]))
        cur = (up + lp[i]).astype(np.float32)
    return cur


def _raised_cosine_weight_2d(h: int, w: int) -> np.ndarray:
    """継ぎ目の出ない2次元レイズドコサイン窓 (float32)。"""
    wy = 0.5 * (1.0 - np.cos(2.0 * np.pi * (np.arange(h, dtype=np.float32) + 0.5) / float(h)))
    wx = 0.5 * (1.0 - np.cos(2.0 * np.pi * (np.arange(w, dtype=np.float32) + 0.5) / float(w)))
    w2d = np.outer(wy, wx).astype(np.float32)
    return np.maximum(w2d, np.float32(1e-4)).astype(np.float32)


def _align_tile_to_global(tile_d: np.ndarray, global_d: np.ndarray) -> np.ndarray:
    """
    ローカルタイルの深度レンジをグローバルパスの深度基準へシームレスに整合させる。
    中央80%領域のロバスト線形フィット（分位点フォールバック付き）を使用。
    """
    th, tw = tile_d.shape
    my, mx = max(1, int(th * 0.10)), max(1, int(tw * 0.10))
    t_core = tile_d[my : th - my, mx : tw - mx].ravel()
    g_core = global_d[my : th - my, mx : tw - mx].ravel()

    # 飽和レール画素 (0.01未満 / 0.99超) を除外
    valid = (t_core > 0.01) & (t_core < 0.99) & (g_core > 0.01) & (g_core < 0.99)
    if np.count_nonzero(valid) > 64:
        tv = t_core[valid]
        gv = g_core[valid]
    else:
        tv, gv = t_core, g_core

    t_std = float(np.std(tv))
    g_std = float(np.std(gv))
    if t_std < 1e-5:
        return np.full_like(tile_d, float(np.mean(gv)), dtype=np.float32)

    # 5%〜95% 分位点によるロバストスケール＆オフセット整合
    qs = np.linspace(5.0, 95.0, 19)
    tq = np.percentile(tv, qs).astype(np.float32)
    gq = np.percentile(gv, qs).astype(np.float32)

    t_mean = float(np.mean(tq))
    g_mean = float(np.mean(gq))
    denom = float(np.sum((tq - t_mean) ** 2))
    if denom > 1e-7:
        scale = float(np.sum((tq - t_mean) * (gq - g_mean)) / denom)
        # 負の反転や極端な増幅をガード
        scale = float(np.clip(scale, 0.25 * (g_std / t_std), 2.5 * (g_std / t_std)))
    else:
        scale = g_std / t_std
    offset = g_mean - scale * t_mean
    aligned = (tile_d * np.float32(scale) + np.float32(offset)).astype(np.float32)
    return np.clip(aligned, np.float32(0.0), np.float32(1.0)).astype(np.float32)


def laplacian_frequency_merge(
    global_d: np.ndarray,
    mosaic_d: np.ndarray,
    high_freq_levels: int = 3,
    detail_gain: float = 1.15,
) -> np.ndarray:
    """
    グローバル深度の低周波（正確な大域遠近）と、タイルモザイクの高周波（微細な立体凹凸）を
    ラプラシアンピラミッドで継ぎ目なく結合する。
    """
    h, w = global_d.shape
    num_levels = min(7, max(high_freq_levels + 1, int(np.floor(np.log2(min(h, w)))) - 3))
    lp_g = _build_laplacian_pyramid_np(global_d, num_levels)
    lp_m = _build_laplacian_pyramid_np(mosaic_d, num_levels)

    merged: List[np.ndarray] = []
    for i in range(num_levels):
        if i < high_freq_levels:
            # 高周波帯はタイルモザイクを採用し、境界付近の帯域は滑らかにブレンド
            blend = 1.0 if i < high_freq_levels - 1 else 0.75
            band = (
                lp_m[i] * np.float32(blend * detail_gain)
                + lp_g[i] * np.float32(1.0 - blend)
            ).astype(np.float32)
            merged.append(band)
        else:
            merged.append(lp_g[i])

    out = _collapse_laplacian_pyramid_np(merged)
    lo = float(np.percentile(out, 0.3))
    hi = float(np.percentile(out, 99.7))
    if hi - lo > 1e-6:
        out = np.clip((out - np.float32(lo)) / np.float32(hi - lo), np.float32(0.0), np.float32(1.0))
    return np.clip(out, np.float32(0.0), np.float32(1.0)).astype(np.float32)


def fast_guided_filter(
    guide_f32: np.ndarray,
    src_f32: np.ndarray,
    radius: int = 12,
    eps: float = 1e-3,
    subsample: int = 2,
) -> np.ndarray:
    """
    cv2.ximgproc 不要の高速 Guided Filter (He & Sun 2015)。
    元写真の輝度エッジへデプスマップの輪郭を鋭く吸着させつつ、内部の立体勾配を保持する。
    """
    g = np.asarray(guide_f32, dtype=np.float32)
    p = np.asarray(src_f32, dtype=np.float32)
    h, w = p.shape

    s = max(1, int(subsample))
    if s > 1 and min(h, w) >= 256:
        sw, sh = max(16, w // s), max(16, h // s)
        g_sub = cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
        p_sub = cv2.resize(p, (sw, sh), interpolation=cv2.INTER_AREA)
        r_sub = max(2, int(round(radius / s)))
    else:
        g_sub, p_sub, r_sub = g, p, max(2, int(radius))

    ksize = (2 * r_sub + 1, 2 * r_sub + 1)
    mean_g = cv2.boxFilter(g_sub, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(p_sub, cv2.CV_32F, ksize)
    mean_gp = cv2.boxFilter(g_sub * p_sub, cv2.CV_32F, ksize)
    cov_gp = mean_gp - mean_g * mean_p

    mean_gg = cv2.boxFilter(g_sub * g_sub, cv2.CV_32F, ksize)
    var_g = mean_gg - mean_g * mean_g

    a_sub = cov_gp / (var_g + np.float32(eps))
    b_sub = mean_p - a_sub * mean_g

    mean_a = cv2.boxFilter(a_sub, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b_sub, cv2.CV_32F, ksize)

    if s > 1 and min(h, w) >= 256:
        mean_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)

    q = (mean_a * g + mean_b).astype(np.float32)
    return np.clip(q, np.float32(0.0), np.float32(1.0)).astype(np.float32)


def refine_depth_for_relief(
    depth_f32: np.ndarray,
    img_8bit_rgb: np.ndarray,
    edge_snap: bool = True,
    micro_detail_strength: float = 0.0,
    guided_radius: int = 12,
    guided_eps: float = 1.5e-3,
) -> np.ndarray:
    """
    Relief Accentuation 前提で Depth Map の輪郭精度と微細立体感を底上げする前処理。
    - edge_snap=True: 元写真の輝度エッジにデプス境界を吸着（瓦・枝葉・石の輪郭が締まる）
    - micro_detail_strength > 0 (推奨 0.04〜0.12): 元写真の局所高周波シェーディング（砂紋の畝や
      石肌の微細凹凸）をデプスへ薄く注入し、後段の Relief Accentuation で彫りやすくする。
    """
    d = np.clip(np.asarray(depth_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    h, w = d.shape

    if img_8bit_rgb.shape[:2] != (h, w):
        rgb_resized = cv2.resize(img_8bit_rgb, (w, h), interpolation=cv2.INTER_AREA)
    else:
        rgb_resized = img_8bit_rgb

    gray = (
        cv2.cvtColor(rgb_resized, cv2.COLOR_RGB2GRAY).astype(np.float32) / np.float32(255.0)
    )

    out = d
    if edge_snap:
        # 完全に置き換えず元深度と 75:25 でブレンドし、色模様の誤転写を防ぐ
        guided = fast_guided_filter(gray, out, radius=guided_radius, eps=guided_eps, subsample=2)
        out = (guided * np.float32(0.75) + out * np.float32(0.25)).astype(np.float32)

    strength = float(np.clip(micro_detail_strength, 0.0, 0.25))
    if strength > 1e-4:
        # 元画像の微細凹凸成分（中〜高周波のみ）を抽出し、極端な白黒模様の暴れをtanhで抑制
        sigma_s = max(2.0, min(w, h) * 0.008)
        sigma_fine = max(0.8, min(w, h) * 0.0012)
        base_luma = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_s)
        fine_luma = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma_fine)
        hp = (fine_luma - base_luma).astype(np.float32)
        hp_soft = np.tanh(hp * np.float32(5.0)).astype(np.float32) * np.float32(0.20)
        # 遠景（深度が極端に低い空など）への誤注入を抑えるため、深度に緩く連動させる
        depth_gate = np.clip(out * np.float32(1.4), np.float32(0.15), np.float32(1.0))
        out = (out + hp_soft * np.float32(strength) * depth_gate).astype(np.float32)

        lo, hi = float(out.min()), float(out.max())
        if hi - lo > 1e-6:
            out = ((out - np.float32(lo)) / np.float32(hi - lo)).astype(np.float32)

    return np.clip(out, np.float32(0.0), np.float32(1.0)).astype(np.float32)


# ==============================================================================
# 2. 深度推定メイン関数（標準単一パス ＆ Relief前提 Fast Tiled Depth）
# ==============================================================================

def predict_depth_f32(
    img_8bit_rgb: np.ndarray,
    out_w: int,
    out_h: int,
    processor: AutoImageProcessor,
    model: AutoModelForDepthEstimation,
    device: str,
    invert: bool = False,
    model_kind: str = "relative",
) -> np.ndarray:
    """
    標準単一パスでデプスマップを推論し、(out_h, out_w) np.float32 [0.0, 1.0] を返す。
    """
    raw = _infer_single_pass_raw(img_8bit_rgb, out_w, out_h, processor, model, device)
    depth_norm = _normalize_raw_depth(raw, model_kind=model_kind, p_low=0.2, p_high=99.8)
    if invert:
        depth_norm = (np.float32(1.0) - depth_norm).astype(np.float32)
    return depth_norm


def predict_depth_tiled_f32(
    img_8bit_rgb: np.ndarray,
    out_w: int,
    out_h: int,
    processor: AutoImageProcessor,
    model: AutoModelForDepthEstimation,
    device: str,
    grid_divisions: int = 2,
    overlap_ratio: float = 0.25,
    detail_gain: float = 1.20,
    edge_snap: bool = True,
    micro_detail_strength: float = 0.0,
    invert: bool = False,
    model_kind: str = "relative",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> np.ndarray:
    """
    Relief Accentuation 前提の高精細・高立体感デプスマップ生成 (Fast Tiled Depth)。
    1) グローバルパスで画面全体の正確な奥行き骨格を取得
    2) grid_divisions x grid_divisions (2x2=4枚 または 3x3=9枚) のオーバーラップタイルを推論
    3) 各タイルをグローバル深度へロバスト整合し、コサイン窓で継ぎ目なくモザイク合成
    4) ラプラシアンピラミッド融合で「大域の正確さ＋細部の彫り」を結合
    5) 任意で Fast Guided Filter エッジ吸着＆マイクロ立体ガイドを適用
    """
    src_h, src_w = img_8bit_rgb.shape[:2]
    grid = max(1, min(int(grid_divisions), 3))
    total_steps = 1 + (grid * grid if grid > 1 else 0)

    if progress_cb:
        progress_cb(0.05, "グローバル深度パスを推論中...")
    raw_global = _infer_single_pass_raw(img_8bit_rgb, out_w, out_h, processor, model, device)
    global_d = _normalize_raw_depth(raw_global, model_kind=model_kind, p_low=0.2, p_high=99.8)

    if grid == 1:
        merged = global_d
    else:
        # 出力座標系とソース座標系の両方に対応したオーバーラップタイル座標を計算
        tile_w_out = int(round(out_w / (grid - (grid - 1) * overlap_ratio)))
        tile_h_out = int(round(out_h / (grid - (grid - 1) * overlap_ratio)))
        tile_w_out = min(out_w, max(64, tile_w_out))
        tile_h_out = min(out_h, max(64, tile_h_out))

        xs = (
            np.linspace(0, max(0, out_w - tile_w_out), grid).round().astype(int).tolist()
            if grid > 1
            else [0]
        )
        ys = (
            np.linspace(0, max(0, out_h - tile_h_out), grid).round().astype(int).tolist()
            if grid > 1
            else [0]
        )

        acc = np.zeros((out_h, out_w), dtype=np.float32)
        w_acc = np.zeros((out_h, out_w), dtype=np.float32)

        step_idx = 1
        for y0 in ys:
            y1 = min(out_h, y0 + tile_h_out)
            sy0 = int(round(y0 * src_h / out_h))
            sy1 = max(sy0 + 16, min(src_h, int(round(y1 * src_h / out_h))))
            for x0 in xs:
                x1 = min(out_w, x0 + tile_w_out)
                sx0 = int(round(x0 * src_w / out_w))
                sx1 = max(sx0 + 16, min(src_w, int(round(x1 * src_w / out_w))))

                if progress_cb:
                    progress_cb(
                        step_idx / total_steps,
                        f"高精細タイル推論中 ({step_idx}/{grid * grid})...",
                    )
                tile_rgb = img_8bit_rgb[sy0:sy1, sx0:sx1]
                th, tw = y1 - y0, x1 - x0
                raw_t = _infer_single_pass_raw(tile_rgb, tw, th, processor, model, device)
                norm_t = _normalize_raw_depth(raw_t, model_kind=model_kind, p_low=0.5, p_high=99.5)

                aligned_t = _align_tile_to_global(norm_t, global_d[y0:y1, x0:x1])
                win = _raised_cosine_weight_2d(th, tw)

                acc[y0:y1, x0:x1] += aligned_t * win
                w_acc[y0:y1, x0:x1] += win
                step_idx += 1

        mosaic_d = (acc / np.maximum(w_acc, np.float32(1e-6))).astype(np.float32)
        if progress_cb:
            progress_cb(0.95, "ラプラシアン周波数融合中...")
        merged = laplacian_frequency_merge(
            global_d,
            mosaic_d,
            high_freq_levels=3,
            detail_gain=detail_gain,
        )

    if edge_snap or micro_detail_strength > 1e-4:
        merged = refine_depth_for_relief(
            merged,
            img_8bit_rgb,
            edge_snap=edge_snap,
            micro_detail_strength=micro_detail_strength,
        )

    if invert:
        merged = (np.float32(1.0) - merged).astype(np.float32)
    return np.clip(merged, np.float32(0.0), np.float32(1.0)).astype(np.float32)


# ==============================================================================
# 3. Relief Accentuation (Vathography 準拠 Fast Local Laplacian Filter)
# ==============================================================================

def _srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    return np.where(
        x <= np.float32(0.04045),
        x / np.float32(12.92),
        np.power((x + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    ).astype(np.float32)


def _linear_to_srgb_np(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    return np.where(
        x <= np.float32(0.0031308),
        x * np.float32(12.92),
        np.float32(1.055) * np.power(np.maximum(x, np.float32(0.0)), np.float32(1.0 / 2.4))
        - np.float32(0.055),
    ).astype(np.float32)


def _pyr_down_torch(x: torch.Tensor, k_h: torch.Tensor, k_v: torch.Tensor) -> torch.Tensor:
    """Burt-Adelson 5-tap separable Gaussian downsample (float32, GPU/MPS対応)。"""
    out = F.pad(x, (2, 2, 0, 0), mode="reflect")
    out = F.conv2d(out, k_h, stride=(1, 2))
    out = F.pad(out, (0, 0, 2, 2), mode="reflect")
    out = F.conv2d(out, k_v, stride=(2, 1))
    return out


def _pyr_up_torch(
    x: torch.Tensor, target_hw: Tuple[int, int], k_h: torch.Tensor, k_v: torch.Tensor
) -> torch.Tensor:
    """滑らかなアップサンプリング (bilinear + 5-tap smoothing でチェッカーボード偽像ゼロ)。"""
    up = F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False)
    out = F.pad(up, (2, 2, 0, 0), mode="reflect")
    out = F.conv2d(out, k_h)
    out = F.pad(out, (0, 0, 2, 2), mode="reflect")
    out = F.conv2d(out, k_v)
    return out


def _apply_relief_torch(
    work_f32: np.ndarray,
    sigma_r: float,
    alpha: float,
    beta: float,
    num_levels: int,
    num_samples: int,
    device: str,
) -> np.ndarray:
    """PyTorch (MPS / CUDA) による高速ストリーミング Local Laplacian Filter。"""
    dev = torch.device(device)
    k1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32, device=dev) / 16.0
    k_h = k1d.view(1, 1, 1, 5)
    k_v = k1d.view(1, 1, 5, 1)

    with torch.no_grad():
        x = torch.from_numpy(work_f32).to(device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        gp_in = [x]
        cur = x
        for _ in range(num_levels - 1):
            cur = _pyr_down_torch(cur, k_h, k_v)
            gp_in.append(cur)

        out_lp = [torch.zeros_like(gp_in[l]) for l in range(num_levels)]
        out_lp[-1] = gp_in[-1].clone()

        g_vals = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)
        step = float(g_vals[1] - g_vals[0])

        sr = float(sigma_r)
        inv_sr = 1.0 / sr
        inv_step = 1.0 / step

        for g in g_vals:
            diff = x - float(g)
            adiff = diff.abs()
            sign = diff.sign()
            detail = sr * torch.clamp(adiff * inv_sr, max=1.0).pow(alpha)
            edge = beta * (adiff - sr) + sr
            remapped = float(g) + sign * torch.where(adiff <= sr, detail, edge)

            # Build Gaussian -> Laplacian pyramid on GPU
            gp_r = [remapped]
            c_r = remapped
            for _ in range(num_levels - 1):
                c_r = _pyr_down_torch(c_r, k_h, k_v)
                gp_r.append(c_r)

            for l in range(num_levels - 1):
                up_r = _pyr_up_torch(gp_r[l + 1], (gp_r[l].shape[2], gp_r[l].shape[3]), k_h, k_v)
                lap_r = gp_r[l] - up_r
                w_k = torch.clamp(1.0 - (gp_in[l] - float(g)).abs() * inv_step, min=0.0)
                out_lp[l].add_(w_k * lap_r)

        # Collapse output Laplacian pyramid
        res = out_lp[-1]
        for l in range(num_levels - 2, -1, -1):
            up = _pyr_up_torch(res, (out_lp[l].shape[2], out_lp[l].shape[3]), k_h, k_v)
            res = up + out_lp[l]

        return res.squeeze().detach().cpu().numpy().astype(np.float32)


def _apply_relief_opencv(
    work_f32: np.ndarray,
    sigma_r: float,
    alpha: float,
    beta: float,
    num_levels: int,
    num_samples: int,
) -> np.ndarray:
    """OpenCV CPU による低メモリ・ストリーミング Local Laplacian Filter。"""
    gp_in = _build_gaussian_pyramid_np(work_f32, num_levels)
    out_lp = [np.zeros_like(gp_in[l], dtype=np.float32) for l in range(num_levels)]
    out_lp[-1] = gp_in[-1].copy()

    g_vals = np.linspace(0.0, 1.0, num_samples, dtype=np.float32)
    step = np.float32(g_vals[1] - g_vals[0])
    sr = np.float32(sigma_r)
    a_f = np.float32(alpha)
    b_f = np.float32(beta)

    for g in g_vals:
        diff = work_f32 - g
        adiff = np.abs(diff)
        sign = np.sign(diff)
        detail = sr * np.power(np.minimum(adiff / sr, np.float32(1.0)), a_f)
        edge = b_f * (adiff - sr) + sr
        remapped = (g + sign * np.where(adiff <= sr, detail, edge)).astype(np.float32)

        lp_r = _build_laplacian_pyramid_np(remapped, num_levels)
        for l in range(num_levels - 1):
            w_k = np.maximum(np.float32(0.0), np.float32(1.0) - np.abs(gp_in[l] - g) / step)
            out_lp[l] += w_k * lp_r[l]

    return _collapse_laplacian_pyramid_np(out_lp)


def apply_relief_accentuation(
    depth_f32: np.ndarray,
    level: int = 2,
    alpha: float = 0.5,
    beta: float = 0.4,
    is_linear_input: bool = False,
    use_gpu: bool = True,
    alpha_mask_f32: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Vathography の Relief Accentuation (Depth Relief Increase) を忠実に再現する
    Fast Local Laplacian Filter (Paris / Aubry 方式)。

    Parameters:
        depth_f32: (H, W) float32 [0.0, 1.0] の深度マップ
        level: 1〜6 (1: 微細・繊細 〜 6: 最強。推奨は 1〜2、3でかなり強い)
        alpha: 微細凹凸の強調度 (公式仕様: 0.5)
        beta: 大きな段差の圧縮度 (公式仕様: 0.4)
        is_linear_input: Linear EXR 空間の入力なら True (sRGB 変換後にフィルタしリニアへ戻す)
        use_gpu: True の場合、利用可能なら PyTorch MPS / CUDA で高速実行
        alpha_mask_f32: レイヤー別デプスへ適用する場合に指定（有効領域外への滲みを抑えマスク再適用）
    """
    lv = max(1, min(6, int(level)))
    sigma_r = RELIEF_LEVEL_THRESHOLDS[lv]

    img = np.clip(np.asarray(depth_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    if float(img.max() - img.min()) < 1e-6:
        return img.copy()

    work = _linear_to_srgb_np(img) if is_linear_input else img.copy()
    h, w = work.shape
    num_levels = min(8, max(2, int(np.floor(np.log2(min(h, w)))) - 2))
    # レベルが低いほどサンプルを密にする（公式仕様の挙動に準拠しつつ実用速度に最適化）
    num_samples = int(np.clip(round(1.5 / sigma_r), 24, 96))

    res: Optional[np.ndarray] = None
    if use_gpu:
        dev = get_depth_device()
        if dev in ("cuda", "mps"):
            try:
                res = _apply_relief_torch(
                    work, sigma_r, alpha, beta, num_levels, num_samples, dev
                )
            except Exception:
                res = None

    if res is None:
        res = _apply_relief_opencv(work, sigma_r, alpha, beta, num_levels, num_samples)

    # 有効領域基準で [0.0, 1.0] へストレッチ
    if alpha_mask_f32 is not None:
        a = np.clip(np.asarray(alpha_mask_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
        valid = a > np.float32(0.05)
        if np.any(valid):
            r_min = float(res[valid].min())
            r_max = float(res[valid].max())
        else:
            return np.zeros_like(img, dtype=np.float32)
    else:
        r_min, r_max = float(res.min()), float(res.max())

    if r_max - r_min > 1e-6:
        res = ((res - np.float32(r_min)) / np.float32(r_max - r_min)).astype(np.float32)
    else:
        res = np.zeros_like(res, dtype=np.float32)

    res = np.clip(res, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    if is_linear_input:
        res = _srgb_to_linear_np(res)

    if alpha_mask_f32 is not None:
        a = np.clip(np.asarray(alpha_mask_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
        res = (res * a).astype(np.float32)

    return res


def load_depth_file_f32(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, bool]:
    """
    既存の深度ファイル (EXR / 16-bit PNG / 16-bit TIFF / 8-bit 画像) を読み込み、
    (depth_f32 [0.0, 1.0], is_linear) を返す（単体 Relief Accentuation モード用）。
    EXR は OpenEXR Python バインディングで読み込み（cv2.imdecode は EXR 非対応のため）。
    """
    ext = os.path.splitext(filename.lower())[1]
    is_exr = ext == ".exr"

    if is_exr:
        # OpenEXR で読み込み
        try:
            import OpenEXR
            import Imath
        except ImportError:
            raise RuntimeError("EXR読み込みには OpenEXR Python バインディングが必要です: pip install OpenEXR Imath")

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".exr", delete=False) as f:
            f.write(file_bytes)
            tmp = f.name
        try:
            infile = OpenEXR.InputFile(tmp)
            dw = infile.header()["dataWindow"]
            w = dw.max.x - dw.min.x + 1
            h = dw.max.y - dw.min.y + 1
            # R チャンネルを深度として読み込み（通常 R=G=B）
            pt = Imath.PixelType(Imath.PixelType.FLOAT)
            r_str = infile.channel("R", pt)
            depth_arr = np.frombuffer(r_str, dtype=np.float32).reshape(h, w)
            infile.close()
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return np.clip(depth_arr, np.float32(0.0), np.float32(1.0)).astype(np.float32), True

    # EXR 以外は cv2.imdecode で読み込み
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"深度ファイルの読み込みに失敗しました: {filename}")

    if img.ndim == 3:
        # BGRA / BGR の輝度（深度画像は通常全チャンネル同値）
        if img.shape[2] >= 3:
            img = np.mean(img[:, :, :3].astype(np.float32), axis=2)
        else:
            img = img[:, :, 0].astype(np.float32)
    else:
        if img.dtype == np.uint16:
            img = img.astype(np.float32) / np.float32(65535.0)
        elif img.dtype == np.uint8:
            img = img.astype(np.float32) / np.float32(255.0)
        else:
            img = img.astype(np.float32)

    if img.max() > 1.5:
        if img.max() > 255.0:
            img = img / np.float32(65535.0)
        else:
            img = img / np.float32(255.0)

    return np.clip(img, np.float32(0.0), np.float32(1.0)).astype(np.float32), is_exr


# ==============================================================================
# 4. 変換・レイヤー別デプスバンドル・EXR書き出し・プレビュー
# ==============================================================================

def depth_f32_to_rgb16(depth_f32: np.ndarray) -> np.ndarray:
    """(H, W) float32 [0.0, 1.0] を 16-bit RGB (H, W, 3) uint16 へ変換。"""
    d = np.clip(np.asarray(depth_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    gray_16 = np.round(d * np.float32(65535.0)).astype(np.uint16)
    return np.repeat(gray_16[:, :, None], 3, axis=2)


def encode_depth_exr_bytes(
    depth_f32: np.ndarray,
    alpha_f32: Optional[np.ndarray] = None,
    bit_depth: int = 32,
) -> Tuple[bytes, str]:
    """
    (H, W) float32 [0.0, 1.0] のデプスマップを Linear EXR バイト列へエンコードする。
    - alpha_f32=None: 3ch RGB (H, W, 3) float32
    - alpha_f32指定時: 4ch RGBA (H, W, 4) float32
    - bit_depth: 32 (float32) または 16 (half-float)
    cv2.imencode が失敗した場合は OpenEXR Python バインディングでフォールバック。
    """
    d = np.clip(np.asarray(depth_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    rgb_f32 = np.repeat(d[:, :, None], 3, axis=2).astype(np.float32)

    if alpha_f32 is not None:
        a = np.clip(np.asarray(alpha_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
        if a.shape != d.shape:
            a = cv2.resize(a, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        img_f32 = np.dstack([rgb_f32, a]).astype(np.float32)
    else:
        img_f32 = rgb_f32

    # まず cv2 で試行
    exr_type = (
        int(cv2.IMWRITE_EXR_TYPE_HALF) if bit_depth == 16 else int(cv2.IMWRITE_EXR_TYPE_FLOAT)
    )
    params = [
        int(cv2.IMWRITE_EXR_TYPE), exr_type,
        int(cv2.IMWRITE_EXR_COMPRESSION), int(cv2.IMWRITE_EXR_COMPRESSION_ZIP),
    ]
    try:
        ok, enc = cv2.imencode(".exr", img_f32, params)
        if ok:
            return enc.tobytes(), ".exr"
    except cv2.error:
        pass  # フォールバックへ

    # フォールバック: OpenEXR Python バインディング
    try:
        import OpenEXR
        import Imath
    except ImportError:
        raise RuntimeError(
            "EXRエンコードに失敗しました。OpenEXR Python バインディングが必要です: "
            "pip install OpenEXR Imath"
        )

    h, w = d.shape
    pixel_type = Imath.PixelType(Imath.PixelType.HALF if bit_depth == 16 else Imath.PixelType.FLOAT)
    ch = Imath.Channel(pixel_type)
    header = OpenEXR.Header(w, h)
    header["compression"] = OpenEXR.Compression.ZIP_COMPRESSION

    if alpha_f32 is not None:
        channels = {
            "R": img_f32[:, :, 0],
            "G": img_f32[:, :, 1],
            "B": img_f32[:, :, 2],
            "A": img_f32[:, :, 3],
        }
        header["channels"] = {name: ch for name in channels}
    else:
        channels = {
            "R": rgb_f32[:, :, 0],
            "G": rgb_f32[:, :, 1],
            "B": rgb_f32[:, :, 2],
        }
        header["channels"] = {name: ch for name in channels}

    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".exr", delete=False) as f:
        tmp = f.name
    try:
        out = OpenEXR.OutputFile(tmp, header)
        if bit_depth == 16:
            out.writePixels({name: arr.astype(np.float16).tobytes() for name, arr in channels.items()})
        else:
            out.writePixels({name: np.ascontiguousarray(arr, dtype=np.float32).tobytes() for name, arr in channels.items()})
        out.close()
        with open(tmp, "rb") as f:
            data = f.read()
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    return data, ".exr"


def compute_local_stretched_depth(
    depth_f32: np.ndarray,
    alpha_f32: np.ndarray,
    alpha_threshold: float = 0.05,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
) -> np.ndarray:
    """特定レイヤー有効領域内の深度幅だけを [0.0, 1.0] フルレンジへ再ストレッチ。"""
    d = np.asarray(depth_f32, dtype=np.float32)
    a = np.clip(np.asarray(alpha_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))

    if d.shape != a.shape:
        d = cv2.resize(d, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)

    valid = a > np.float32(alpha_threshold)
    if not np.any(valid):
        return np.zeros_like(d, dtype=np.float32)

    vals = d[valid]
    lo = float(np.percentile(vals, low_pct))
    hi = float(np.percentile(vals, high_pct))

    if hi - lo > 1e-5:
        local_norm = np.clip(
            (d - np.float32(lo)) / np.float32(hi - lo),
            np.float32(0.0),
            np.float32(1.0),
        ).astype(np.float32)
    else:
        local_norm = np.clip(d, np.float32(0.0), np.float32(1.0)).astype(np.float32)

    return (local_norm * a).astype(np.float32)


def build_layer_depth_bundle(
    depth_f32: np.ndarray,
    exclusive_layers: List[Tuple[str, np.ndarray]],
    relief_level: int = 0,
    relief_is_linear: bool = False,
) -> Dict[str, object]:
    """
    全体デプスマップと排他レイヤー群 [(layer_tag, alpha_f32), ...] から、
    既存エンコーダへ渡せるデータ一式を生成する。
    relief_level (1〜6) が指定された場合、各レイヤーの局所正規化デプスにも
    Relief Accentuation を適用した `local_relief_f32` を同時生成する。
    """
    depth_rgb_16 = depth_f32_to_rgb16(depth_f32)
    out_layers = []
    for layer_tag, alpha_f32 in exclusive_layers:
        a_f32 = np.asarray(alpha_f32, dtype=np.float32)
        local_d = compute_local_stretched_depth(depth_f32, a_f32)
        local_relief = None
        if relief_level > 0:
            local_relief = apply_relief_accentuation(
                local_d,
                level=relief_level,
                is_linear_input=relief_is_linear,
                alpha_mask_f32=a_f32,
            )
        out_layers.append(
            {
                "tag": layer_tag,
                "alpha_f32": a_f32,
                "local_depth_f32": local_d,
                "local_relief_f32": local_relief,
            }
        )
    return {
        "depth_rgb_16": depth_rgb_16,
        "layers": out_layers,
    }


def make_depth_preview_u8(
    depth_f32: np.ndarray,
    max_side: int = 900,
    alpha_f32: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Streamlit プレビュー表示用の軽量 8-bit RGB または RGBA 配列を生成する。"""
    h, w = depth_f32.shape[:2]
    scale = min(1.0, float(max_side) / float(max(w, h)))
    pw, ph = max(16, int(round(w * scale))), max(16, int(round(h * scale)))

    d_small = cv2.resize(
        np.asarray(depth_f32, dtype=np.float32),
        (pw, ph),
        interpolation=cv2.INTER_AREA,
    )
    d_u8 = np.clip(np.round(d_small * 255.0), 0, 255).astype(np.uint8)

    if alpha_f32 is None:
        return np.dstack([d_u8, d_u8, d_u8])

    a_small = cv2.resize(
        np.asarray(alpha_f32, dtype=np.float32),
        (pw, ph),
        interpolation=cv2.INTER_AREA,
    )
    a_u8 = np.clip(np.round(a_small * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([d_u8, d_u8, d_u8, a_u8])
