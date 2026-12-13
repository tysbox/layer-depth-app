import os
# Apple Silicon (MPS) で未対応演算があった際に自動でCPUへフォールバックさせクラッシュを防ぐ
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
# OpenCV の EXR (OpenEXR) サポートを有効化（import cv2 より前に設定必須）
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import io
import inspect
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
import tifffile
from PIL import Image

# RAW読み込み（未インストール環境でも一般画像は動くよう安全にインポート）
try:
    import rawpy
    HAS_RAWPY = True
except ImportError:
    HAS_RAWPY = False

# PSD書き出し（未インストール環境でもPNG/TIFF出力は動くよう安全にインポート）
try:
    from pytoshop import layers as psd_layers_mod
    from pytoshop.enums import BlendMode, ColorMode
    from pytoshop.user import nested_layers
    HAS_PYTOSHOP = True
except ImportError:
    HAS_PYTOSHOP = False

import torch
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

from depth_engine import (
    DEFAULT_DEPTH_MODEL_ID,
    DEPTH_MODEL_OPTIONS,
    apply_relief_accentuation,
    build_layer_depth_bundle,
    encode_depth_exr_bytes,
    load_depth_file_f32,
    load_depth_model,
    make_depth_preview_u8,
    predict_depth_f32,
    predict_depth_tiled_f32,
)

from ui_theme import (
    inject_pro_studio_css,
    render_before_after_viewer,
    render_studio_header,
)

# ==========================================
# 定数・初期設定
# ==========================================
PRESET_FILE = Path(__file__).parent / "presets.json"
RAW_EXTENSIONS = {".arw", ".cr2", ".cr3", ".nef", ".raf", ".dng", ".orf", ".rw2"}

DEFAULT_PRESETS: Dict[str, List[str]] = {
    "枯山水・禅庭（砂紋・景石分離）": ["景石と苔", "白砂の砂紋", "白壁と築地塀", "借景の木々", ""],
    "古刹・建築と紅葉/新緑（アンカー保護）": ["手前の紅葉と枝葉", "寺社建築と瓦屋根", "石段と石灯籠", "奥の樹林と山並み", "空"],
    "池泉庭園・水鏡リフレクション": ["手前の岸辺と景石", "池の水面", "対岸の建物と木々", "空", ""],
    "竹林・参道の陰翳": ["手前の竹幹と石垣", "石畳の参道", "奥の竹林", "", ""],
}

# 京都・日本庭園・寺社建築向けの日本語→英語視覚プロンプト内蔵辞書（APIキー不要で即動作）
JP_TO_EN_DICT: Dict[str, str] = {
    "景石と苔": " rocks . moss ",
    "景石": " large garden stones . rocks ",
    "苔": " green moss ",
    "石庭": " raked gravel garden . stones ",
    "白砂の砂紋": " white raked gravel sand ",
    "白砂": " white gravel sand ",
    "砂紋": " raked gravel pattern ",
    "白壁と築地塀": " white plaster wall . temple wall ",
    "白壁": " white plaster wall ",
    "築地塀": " traditional plaster wall with tiled roof ",
    "借景の木々": " trees . foliage ",
    "手前の紅葉と枝葉": " maple leaves . tree branches ",
    "紅葉": " autumn red maple leaves . foliage ",
    "新緑": " fresh green leaves . foliage ",
    "木々": " trees . foliage ",
    "枝葉": " tree branches and leaves ",
    "寺社建築と瓦屋根": " wooden temple building . traditional tiled roof ",
    "寺社建築": " traditional wooden temple architecture ",
    "瓦屋根": " traditional tiled roof ",
    "屋根": " roof ",
    "縁側": " wooden veranda . corridor ",
    "障子": " shoji paper sliding door ",
    "襖": " fusuma sliding door ",
    "石段と石灯籠": " stone steps . stone lantern ",
    "石段": " stone stairs . stone steps ",
    "石畳の参道": " stone paved pathway ",
    "石畳": " stone pavement ",
    "参道": " pathway . road ",
    "石灯籠": " traditional stone lantern ",
    "灯籠": " lantern ",
    "鳥居": " torii gate ",
    "五重塔": " wooden pagoda ",
    "奥の樹林と山並み": " distant forest . mountain ",
    "山並み": " mountains ",
    "手前の岸辺と景石": " pond shore . rocks ",
    "池の水面": " pond water surface ",
    "池": " pond water ",
    "水面": " water surface ",
    "対岸の建物と木々": " building . trees ",
    "手前の竹幹と石垣": " bamboo stalks . stone wall ",
    "奥の竹林": " bamboo forest . bamboo grove ",
    "竹林": " bamboo forest ",
    "竹": " bamboo stalks ",
    "石垣": " stone wall ",
    "空": " sky ",
    "雲": " clouds ",
    "人物": " person ",
    "着物": " person in kimono ",
}


# ==========================================
# プリセット管理関数
# ==========================================
def load_presets() -> Dict[str, List[str]]:
    if not PRESET_FILE.exists():
        save_presets(DEFAULT_PRESETS)
        return DEFAULT_PRESETS.copy()
    try:
        with open(PRESET_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        # 必ず5枠に揃える
        for k, v in data.items():
            data[k] = (list(v) + ["", "", "", "", ""])[:5]
        return data
    except Exception:
        return DEFAULT_PRESETS.copy()


def save_presets(presets: Dict[str, List[str]]) -> None:
    with open(PRESET_FILE, "w", encoding="utf-8") as f:
        json.dump(presets, f, ensure_ascii=False, indent=2)


# ==========================================
# 日本語プロンプト → 英語プロンプト変換
# ==========================================
def translate_prompt_to_english(
    text: str, openrouter_key: str = "", openrouter_model: str = "google/gemini-3-flash-preview"
) -> str:
    text = text.strip()
    if not text:
        return ""

    # すでに半角英数字のみならそのまま整形
    if re.fullmatch(r"[a-zA-Z0-9\s\.,\-_]+", text):
        clean = text.strip().rstrip(".")
        return f"{clean}."

    # 完全一致が内蔵辞書にあれば即変換
    if text in JP_TO_EN_DICT:
        clean = JP_TO_EN_DICT[text].strip().rstrip(".")
        return f"{clean}."

    # OpenRouter APIキーが入力されている場合はLLMで高精度な視覚名詞句へ変換
    if openrouter_key.strip():
        try:
            from openai import OpenAI
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=openrouter_key.strip())
            resp = client.chat.completions.create(
                model=openrouter_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Convert the Japanese object description for Grounding DINO zero-shot segmentation "
                            "into concise lowercase English visual noun phrases separated by ' . '. "
                            "Output ONLY the English phrases ending with a period. Example: 'white plaster wall . tiled roof.'"
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                max_tokens=60,
                temperature=0.0,
            )
            out = resp.choices[0].message.content.strip().lower()
            if not out.endswith("."):
                out += "."
            return out
        except Exception as e:
            st.warning(f"OpenRouter翻訳エラー（内蔵辞書へフォールバックします）: {e}")

    # 部分一致による辞書置換フォールバック
    matched = []
    remaining = text
    for jp, en in sorted(JP_TO_EN_DICT.items(), key=lambda x: len(x[0]), reverse=True):
        if jp in remaining:
            matched.append(en.strip().strip("."))
            remaining = remaining.replace(jp, "")
    if matched:
        return " . ".join(matched) + "."

    return f"{text}."


# ==========================================
# 画像読み込み（RAW & 16-bit/8-bit 対応）
# ==========================================
def load_input_image(uploaded_file) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    戻り値:
      img_16bit: uint16 RGB配列 (H, W, 3), 値域 0..65535
      img_8bit:  uint8  RGB配列 (H, W, 3), 値域 0..255（プレビュー＆AI推論用）
      stem_name: 拡張子を除いたファイル名
    """
    filename = uploaded_file.name
    ext = Path(filename).suffix.lower()
    stem = Path(filename).stem
    raw_bytes = uploaded_file.getvalue()

    if ext in RAW_EXTENSIONS:
        if not HAS_RAWPY:
            raise RuntimeError("RAWファイルの読み込みには `pip install rawpy` が必要です。")
        with rawpy.imread(io.BytesIO(raw_bytes)) as raw:
            img_16bit = raw.postprocess(
                use_camera_wb=True,
                no_auto_bright=False,
                output_bps=16,
                output_color=rawpy.ColorSpace.sRGB,
            )
        img_8bit = (img_16bit >> 8).astype(np.uint8)
        return img_16bit, img_8bit, stem

    # TIFFの場合はtifffileで高精度読み込み
    if ext in {".tif", ".tiff"}:
        arr = tifffile.imread(io.BytesIO(raw_bytes))
    else:
        file_arr = np.frombuffer(raw_bytes, np.uint8)
        arr = cv2.imdecode(file_arr, cv2.IMREAD_UNCHANGED)
        if arr is not None and arr.ndim == 3:
            if arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            elif arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)

    if arr is None:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        arr = np.array(pil_img)

    # チャンネル数をRGB(3ch)に統一
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] > 3:
        arr = arr[:, :, :3]

    # uint16 と uint8 の両方を生成
    if arr.dtype == np.uint16:
        img_16bit = arr
        img_8bit = (arr >> 8).astype(np.uint8)
    elif arr.dtype in (np.float32, np.float64):
        clipped = np.clip(arr, 0.0, 1.0)
        img_16bit = (clipped * 65535.0).round().astype(np.uint16)
        img_8bit = (clipped * 255.0).round().astype(np.uint8)
    else:
        img_8bit = arr.astype(np.uint8)
        img_16bit = img_8bit.astype(np.uint16) * 257

    return img_16bit, img_8bit, stem


# ==========================================
# AIモデル読み込み＆推論（ローカル MPS / CUDA / CPU）
# ==========================================
def get_compute_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@st.cache_resource(show_spinner="AIセグメンテーションモデルを読み込み中（初回のみダウンロードが発生します）...")
def load_local_models(sam_variant: str):
    device = get_compute_device()
    gd_id = "IDEA-Research/grounding-dino-base"
    gd_processor = AutoProcessor.from_pretrained(gd_id)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device).eval()

    sam_processor = SamProcessor.from_pretrained(sam_variant)
    sam_model = SamModel.from_pretrained(sam_variant).to(device).eval()
    return gd_processor, gd_model, sam_processor, sam_model, device


@st.cache_resource(show_spinner="深度推定モデルを読み込み中（初回のみダウンロード）...")
def get_cached_depth_model(model_id: str = DEFAULT_DEPTH_MODEL_ID):
    return load_depth_model(model_id=model_id)


def resolve_depth_preset(depth_sculpt_preset: str):
    """
    Relief前提の立体感デプスプリセット名から
    (grid_divisions, edge_snap, micro_detail_strength, detail_gain) を返す。
    """
    if depth_sculpt_preset.startswith("高精細タイル彫刻 2x2"):
        return 2, True, 0.04, 1.20
    if depth_sculpt_preset.startswith("超高精細タイル彫刻 3x3"):
        return 3, True, 0.10, 1.30
    return 1, False, 0.00, 1.00


def encode_depth_bytes(depth_f32: np.ndarray, depth_fmt: str, depth_exr_bits: int, alpha_f32=None):
    """デプス出力形式に応じて (bytes, ext) を返す共通ヘルパー。"""
    if depth_fmt == "EXR":
        return encode_depth_exr_bytes(depth_f32, alpha_f32=alpha_f32, bit_depth=depth_exr_bits)
    return encode_mask_bytes(depth_f32, depth_fmt)


def predict_single_mask_local(
    pil_img: Image.Image,
    en_prompt: str,
    box_threshold: float,
    text_threshold: float,
    sam_variant: str,
) -> np.ndarray:
    """1つの英語プロンプトに対して [0.0, 1.0] のfloat32マスク (H, W) を返す"""
    gd_processor, gd_model, sam_processor, sam_model, device = load_local_models(sam_variant)
    w, h = pil_img.size

    inputs = gd_processor(images=pil_img, text=en_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = gd_model(**inputs)

    post_process = gd_processor.post_process_grounded_object_detection
    post_process_params = inspect.signature(post_process).parameters
    box_threshold_param = (
        "box_threshold" if "box_threshold" in post_process_params else "threshold"
    )
    results = post_process(
        outputs,
        input_ids=inputs.input_ids,
        **{
            box_threshold_param: box_threshold,
            "text_threshold": text_threshold,
            "target_sizes": [(h, w)],
        },
    )[0]

    boxes = results["boxes"]
    if len(boxes) == 0:
        return np.zeros((h, w), dtype=np.float32)

    boxes_list = boxes.detach().cpu().numpy().tolist()
    sam_inputs = sam_processor(pil_img, input_boxes=[boxes_list], return_tensors="pt")
    # MPSはfloat64非対応のため、float64テンソルをfloat32へ変換
    for key, value in sam_inputs.items():
        if hasattr(value, "dtype") and value.dtype == torch.float64:
            sam_inputs[key] = value.float()
    sam_inputs = sam_inputs.to(device)

    with torch.no_grad():
        sam_outputs = sam_model(**sam_inputs)

    masks = sam_processor.image_processor.post_process_masks(
        sam_outputs.pred_masks.detach().cpu(),
        sam_inputs["original_sizes"].detach().cpu(),
        sam_inputs["reshaped_input_sizes"].detach().cpu(),
    )[0]
    # masks shape: (num_boxes, 3, H, W), IoUスコア最大のマスクを採用して統合
    iou_scores = sam_outputs.iou_scores.detach().cpu()[0]  # (num_boxes, 3)
    combined = np.zeros((h, w), dtype=np.float32)
    for idx in range(masks.shape[0]):
        best_idx = int(torch.argmax(iou_scores[idx]).item())
        m = masks[idx, best_idx].numpy().astype(np.float32)
        combined = np.maximum(combined, m)

    return combined


def predict_single_mask_replicate(
    pil_img: Image.Image,
    en_prompt: str,
    replicate_token: str,
) -> np.ndarray:
    """Intel Mac単体実行向け：Replicate API (Grounded-SAM) によるクラウド高速推論"""
    import replicate
    import urllib.request

    os.environ["REPLICATE_API_TOKEN"] = replicate_token.strip()
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)

    output = replicate.run(
        "schananas/grounded_sam:ee871c19efb1941f55f66a3d7d960428c8a5afcb77449547fe8e5a3ab9ebc21c",
        input={
            "image": buf,
            "mask_prompt": en_prompt.rstrip("."),
            "adjustment_factor": 0,
        },
    )
    # Grounded-SAMの出力からマスク画像を取得
    mask_url = output[2] if isinstance(output, list) and len(output) >= 3 else output
    with urllib.request.urlopen(str(mask_url)) as resp:
        mask_img = Image.open(io.BytesIO(resp.read())).convert("L")
    mask_img = mask_img.resize(pil_img.size, Image.NEAREST)
    return (np.array(mask_img, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)


# ==========================================
# マスク後処理・優先順排他合成・書き出し
# ==========================================
def refine_binary_mask(mask: np.ndarray, morph_px: int) -> np.ndarray:
    if morph_px == 0:
        return mask
    k = abs(morph_px) * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    u8 = (mask * 255).astype(np.uint8)
    if morph_px > 0:
        u8 = cv2.dilate(u8, kernel, iterations=1)
    else:
        u8 = cv2.erode(u8, kernel, iterations=1)
    return (u8 > 127).astype(np.float32)


def compute_exclusive_layers(
    raw_masks: List[Tuple[str, np.ndarray]],
    out_w: int,
    out_h: int,
    morph_px: int,
    feather_px: int,
    include_background: bool,
) -> List[Tuple[str, np.ndarray]]:
    """
    上から順に優先して重なりを自動引き算し、さらに境界フェザー適用後も
    全レイヤーの不透明度合計が 1.0 になるよう正規化する（境界の隙間・黒ずみ防止）。
    """
    occupied = np.zeros((out_h, out_w), dtype=np.float32)
    exclusive_list: List[Tuple[str, np.ndarray]] = []

    for label, m in raw_masks:
        m_resized = cv2.resize(m, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        m_bin = (m_resized >= 0.5).astype(np.float32)
        m_bin = refine_binary_mask(m_bin, morph_px)

        # 上位レイヤーで既に確定した領域を除外
        excl = np.clip(m_bin - occupied, 0.0, 1.0)
        occupied = np.clip(occupied + excl, 0.0, 1.0)
        exclusive_list.append((label, excl))

    bg_mask = np.clip(1.0 - occupied, 0.0, 1.0)
    if include_background:
        exclusive_list.append(("background", bg_mask))

    # フェザー（境界ぼかし）処理とアルファ合計=1.0の正規化
    if feather_px > 0 and len(exclusive_list) > 0:
        ksize = feather_px * 2 + 1
        blurred = [cv2.GaussianBlur(m, (ksize, ksize), 0) for _, m in exclusive_list]
        if include_background:
            total = np.sum(blurred, axis=0)
            total = np.where(total < 1e-6, 1.0, total)
            exclusive_list = [
                (exclusive_list[i][0], np.clip(blurred[i] / total, 0.0, 1.0))
                for i in range(len(exclusive_list))
            ]
        else:
            exclusive_list = [
                (exclusive_list[i][0], np.clip(blurred[i], 0.0, 1.0))
                for i in range(len(exclusive_list))
            ]

    return exclusive_list


def sanitize_label(text: str) -> str:
    clean = re.sub(r'[\\/:*?"<>|\s]+', "_", text.strip())
    return clean[:30] if clean else "layer"


def encode_rgba_bytes(rgb_16: np.ndarray, alpha_f32: np.ndarray, fmt: str) -> Tuple[bytes, str]:
    """
    fmt: '16-bit PNG' | '16-bit TIFF' | '8-bit PNG'
    戻り値: (ファイルバイト列, 拡張子)
    """
    if fmt == "16-bit TIFF":
        alpha_16 = (np.clip(alpha_f32, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
        rgba_16 = np.dstack([rgb_16, alpha_16])
        buf = io.BytesIO()
        tifffile.imwrite(buf, rgba_16, photometric="rgb", extrasamples=[2])  # 2=UNASSALPHA（非乗算アルファ）
        return buf.getvalue(), ".tif"

    if fmt == "16-bit PNG":
        alpha_16 = (np.clip(alpha_f32, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
        # OpenCVはBGRA順でエンコード
        bgra_16 = np.dstack([rgb_16[:, :, 2], rgb_16[:, :, 1], rgb_16[:, :, 0], alpha_16])
        ok, enc = cv2.imencode(".png", bgra_16)
        if not ok:
            raise RuntimeError("16-bit PNGのエンコードに失敗しました。")
        return enc.tobytes(), ".png"

    # 8-bit PNG
    rgb_8 = (rgb_16 >> 8).astype(np.uint8)
    alpha_8 = (np.clip(alpha_f32, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    bgra_8 = np.dstack([rgb_8[:, :, 2], rgb_8[:, :, 1], rgb_8[:, :, 0], alpha_8])
    ok, enc = cv2.imencode(".png", bgra_8)
    return enc.tobytes(), ".png"


def encode_psd_bytes(rgb_16: np.ndarray, layers: List[Tuple[str, np.ndarray]]) -> bytes:
    """
    rgb_16: (H, W, 3) uint16
    layers: [(layer_name, alpha_f32_0_to_1), ...]
    全ターゲットを16-bitレイヤー＋レイヤーマスク付きで1つのPSDに統合し、バイト列で返す。
    """
    if not HAS_PYTOSHOP:
        raise RuntimeError("PSD出力には pytoshop が必要です。pip install pytoshop を実行してください。")

    h, w = rgb_16.shape[:2]
    psd_layer_objs = []
    mask_by_name = {}
    for name, alpha_f32 in layers:
        m = np.clip(np.asarray(alpha_f32, dtype=np.float32), 0.0, 1.0)
        mask_16 = (m * 65535.0).round().astype(np.uint16)
        mask_by_name[name] = mask_16

        # RGBレイヤーを構築（新版pytoshopではnumpy配列をchannelsに直接指定）
        psd_layer_objs.append(nested_layers.Image(
            name=name,
            visible=True,
            opacity=255,
            blend_mode=BlendMode.normal,
            top=0,
            left=0,
            bottom=h,
            right=w,
            channels={
                0: rgb_16[:, :, 0],
                1: rgb_16[:, :, 1],
                2: rgb_16[:, :, 2],
                -1: np.full((h, w), 65535, dtype=np.uint16),  # 透明度=全面不透明（自動挿入の-1スカラーによるuint16オーバーフロー回避）
            },
        ))

    psd_file = nested_layers.nested_layers_to_psd(
        psd_layer_objs,
        color_mode=ColorMode.rgb,
        depth=16,
        compression=0,  # raw（packbits C拡張不要で確実に動作）
    )

    # レイヤーマスクを後付け（-2=user_layer_maskチャンネル＋LayerMask）
    for rec in psd_file.layer_and_mask_info.layer_info.layer_records:
        if rec.name in mask_by_name:
            rec.channels[-2] = psd_layers_mod.ChannelImageData(
                image=mask_by_name[rec.name], compression=0)
            rec.mask = psd_layers_mod.LayerMask(
                top=0, left=0, bottom=h, right=w, default_color=255)

    buf = io.BytesIO()
    psd_file.write(buf)
    return buf.getvalue()


def encode_mask_bytes(alpha_f32: np.ndarray, fmt: str) -> Tuple[bytes, str]:
    if fmt == "16-bit TIFF":
        m16 = (np.clip(alpha_f32, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
        buf = io.BytesIO()
        tifffile.imwrite(buf, m16, photometric="minisblack")
        return buf.getvalue(), ".tif"
    if fmt == "16-bit PNG":
        m16 = (np.clip(alpha_f32, 0.0, 1.0) * 65535.0).round().astype(np.uint16)
        ok, enc = cv2.imencode(".png", m16)
        return enc.tobytes(), ".png"
    m8 = (np.clip(alpha_f32, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    ok, enc = cv2.imencode(".png", m8)
    return enc.tobytes(), ".png"


# ==========================================
# Streamlit セッション状態＆コールバック
# ==========================================
st.set_page_config(page_title="Kyoto Layer & Depth Studio", layout="wide")
inject_pro_studio_css()

if "presets" not in st.session_state:
    st.session_state.presets = load_presets()

if "slots_initialized" not in st.session_state:
    first_preset = next(iter(st.session_state.presets.values()))
    for i in range(5):
        st.session_state[f"slot_{i}"] = first_preset[i]
    st.session_state.slots_initialized = True


def swap_slots(i: int, j: int):
    st.session_state[f"slot_{i}"], st.session_state[f"slot_{j}"] = (
        st.session_state[f"slot_{j}"],
        st.session_state[f"slot_{i}"],
    )


def apply_selected_preset():
    p_name = st.session_state.selected_preset_name
    vals = st.session_state.presets.get(p_name, ["", "", "", "", ""])
    for i in range(5):
        st.session_state[f"slot_{i}"] = vals[i]


# ==========================================
# サイドバー（エンジン設定・API設定）
# ==========================================
with st.sidebar:
    st.header("⚙️ 推論エンジン設定")
    detected_dev = get_compute_device()
    st.caption(f"検出デバイス: **{detected_dev.upper()}**")

    engine_mode = st.radio(
        "実行モード",
        options=[
            "ローカル推論（M4 Mac / 無料）",
            "クラウドAPI推論（Replicate / Intel Mac単体向け）",
        ],
        index=0,
    )

    if engine_mode.startswith("ローカル"):
        sam_variant = st.selectbox(
            "SAMモデル精度",
            options=["facebook/sam-vit-large", "facebook/sam-vit-base", "facebook/sam-vit-huge"],
            index=0,
            help="M4 MacBook Air (16GB) では精度と速度のバランスに優れた sam-vit-large が推奨です。",
        )
        infer_max_side = st.select_slider(
            "AI推論時の内部解析サイズ（長辺px）",
            options=[1024, 1536, 2048],
            value=1536,
            help="出力解像度とは独立です。推論のみ軽量サイズで行い、最終書き出しは指定した高解像度16-bitデータから切り抜きます。",
        )
        replicate_token = ""
    else:
        sam_variant = "facebook/sam-vit-base"
        infer_max_side = 1536
        replicate_token = st.text_input("Replicate API Token", type="password")

    st.divider()
    st.subheader("🌐 日本語翻訳オプション（任意）")
    st.caption("主要40語以上の京都・庭園語彙は内蔵辞書でオフライン変換されます。自由な長文日本語を使う場合のみOpenRouterキーを入力してください。")
    openrouter_key = st.text_input("OpenRouter API Key（任意）", type="password")
    openrouter_model = st.text_input("翻訳モデルID", value="google/gemini-3-flash-preview")


# ==========================================
# メイン画面（3ペイン構成）
# ==========================================
render_studio_header(
    device_label=detected_dev,
    active_mode="Layer & Depth Studio",
    image_meta=None,
    default_fmt="16-bit PNG",
)

col_left, col_right = st.columns([0.42, 0.58], gap="large")

# ------------------------------------------
# 左ペイン：入力ファイル ＆ 優先順位ターゲット ＆ プリセット管理
# ------------------------------------------
with col_left:
    st.subheader("1. 入力画像 ＆ 自然言語ターゲット")
    uploaded_file = st.file_uploader(
        "写真を選択（RAW / 16-bit TIFF / PNG / JPEG）",
        type=["arw", "cr2", "cr3", "nef", "raf", "dng", "orf", "rw2", "tif", "tiff", "png", "jpg", "jpeg"],
    )

    st.markdown("##### 📚 プリセット呼び出し・編集")
    preset_names = list(st.session_state.presets.keys())
    p_col1, p_col2 = st.columns([2.2, 1.0])
    with p_col1:
        selected_preset = st.selectbox(
            "登録済みプリセット",
            options=preset_names,
            key="selected_preset_name",
            label_visibility="collapsed",
        )
    with p_col2:
        st.button("セットを読込", on_click=apply_selected_preset, use_container_width=True)

    with st.expander("プリセットの新規登録・上書き・削除"):
        new_preset_name = st.text_input("保存するプリセット名", value=selected_preset)
        b1, b2 = st.columns(2)
        with b1:
            if st.button("現在の入力を保存/上書き", use_container_width=True):
                if new_preset_name.strip():
                    current_slots = [st.session_state[f"slot_{i}"].strip() for i in range(5)]
                    st.session_state.presets[new_preset_name.strip()] = current_slots
                    save_presets(st.session_state.presets)
                    st.success(f"「{new_preset_name.strip()}」を保存しました。")
                    st.rerun()
        with b2:
            if st.button("選択中プリセットを削除", use_container_width=True):
                if len(st.session_state.presets) > 1 and selected_preset in st.session_state.presets:
                    del st.session_state.presets[selected_preset]
                    save_presets(st.session_state.presets)
                    st.rerun()

    st.markdown("##### 🔢 分離ターゲット（上から順に優先して領域確保）")
    for i in range(5):
        c_txt, c_up, c_dn = st.columns([4.2, 0.65, 0.65])
        with c_txt:
            st.text_input(
                f"優先度 {i + 1}",
                key=f"slot_{i}",
                placeholder=f"優先度 {i + 1}（例：景石と苔 / 白壁 / 空）※空欄はスキップ",
            )
        with c_up:
            st.write("")
            st.write("")
            st.button("↑", key=f"up_{i}", disabled=(i == 0), on_click=swap_slots, args=(i, i - 1))
        with c_dn:
            st.write("")
            st.write("")
            st.button("↓", key=f"dn_{i}", disabled=(i == 4), on_click=swap_slots, args=(i, i + 1))

    include_bg = st.checkbox("第6層：残りの全領域を「背景（background）」として自動出力", value=True)

    with st.expander("🔍 検出感度・境界フェザー詳細設定"):
        box_thresh = st.slider("物体検出感度（低いほど広く拾う）", 0.10, 0.60, 0.24, 0.02)
        text_thresh = st.slider("テキスト一致閾値", 0.10, 0.60, 0.20, 0.02)
        morph_px = st.slider("マスクの膨張 / 収縮 (px)", -15, 15, 0, 1)
        feather_px = st.slider("境界フェザー / 馴染ませ量 (px)", 0, 30, 2, 1)

# ------------------------------------------
# 右ペイン：出力仕様 ＆ 実行
# ------------------------------------------
img_16bit: Optional[np.ndarray] = None
img_8bit: Optional[np.ndarray] = None
stem_name: str = "output"

if uploaded_file is not None:
    try:
        img_16bit, img_8bit, stem_name = load_input_image(uploaded_file)
    except Exception as e:
        st.error(f"画像読み込みエラー: {e}")

with col_left:
    st.markdown('<p class="sec-caption">Control Panel</p>', unsafe_allow_html=True)
    st.subheader("出力仕様 ＆ 生成実行")

    out_format = st.selectbox(
        "出力フォーマット・ビット深度",
        options=["16-bit PNG", "16-bit TIFF", "16-bit PSD", "8-bit PNG"],
        index=0,
        help="16-bit PNG / TIFF はレイヤー個別ファイル、16-bit PSD は全レイヤー＋マスクを1つのPSDに統合して出力します。Affinity / Photoshop での編集にはPSDが便利です。",
    )

    also_export_masks = st.checkbox(
        "白黒マスク画像も同時出力（DaVinci Resolve 外部マット用）",
        value=True,
    )

    size_mode = st.selectbox(
        "出力サイズ指定",
        options=["元画像と同じ（等倍維持）", "長辺を指定 (px)", "カスタム幅 × 高さ (px)"],
        index=0,
    )

    orig_h, orig_w = (img_16bit.shape[:2]) if img_16bit is not None else (4000, 6000)

    if size_mode == "元画像と同じ（等倍維持）":
        out_w, out_h = orig_w, orig_h
    elif size_mode == "長辺を指定 (px)":
        preset_long = st.selectbox("長辺プリセット", options=[2400, 3500, 4096, "任意入力"], index=1)
        long_px = st.number_input("長辺 (px)", min_value=256, max_value=12000, value=3500) if preset_long == "任意入力" else int(preset_long)
        if orig_w >= orig_h:
            out_w = long_px
            out_h = max(1, int(round(orig_h * (long_px / orig_w))))
        else:
            out_h = long_px
            out_w = max(1, int(round(orig_w * (long_px / orig_h))))
    else:
        keep_aspect = st.checkbox("アスペクト比を維持", value=True)
        out_w = int(st.number_input("出力幅 Width (px)", min_value=64, max_value=12000, value=orig_w))
        if keep_aspect:
            out_h = max(1, int(round(orig_h * (out_w / orig_w))))
            st.caption(f"自動算出された高さ: **{out_h} px**")
        else:
            out_h = int(st.number_input("出力高さ Height (px)", min_value=64, max_value=12000, value=orig_h))

    fmt_desc = "16-bit PSD（全レイヤー＋マスク統合）" if out_format == "16-bit PSD" else f"{out_format} (透過RGBA)"
    st.info(f"出力解像度: **{out_w} × {out_h} px** / 形式: **{fmt_desc}**")

    save_local_dir = st.text_input(
        "ローカル自動保存先フォルダ（空欄ならブラウザZIPダウンロードのみ）",
        value=str(Path.home() / "Pictures" / "AutoLayers_Output"),
    )

    # ------------------------------------------
    # 動作モード切替 ＆ デプス生成オプション
    # ------------------------------------------
    run_mode = st.radio(
        "実行モード",
        options=[
            "レイヤー分離 ＋ レイヤー別デプス＆レリーフ同時生成",
            "デプスマップ＆レリーフ生成のみ（高速単独モード）",
            "既存デプス画像に Relief Accentuation のみ適用（Vathography App 代替）",
            "レイヤー分離のみ（従来モード）",
        ],
        index=0,
        help="モードBではセグメンテーション推論（Grounding DINO / SAM）を完全にスキップし、ターゲット入力が空でもデプスマップだけを高速生成します。"
        "「既存デプス画像に Relief Accentuation のみ適用」では、EXR / PNG / TIFF の深度ファイルを読み込み、Vathography App 同等のレリーフ強調のみを単体適用します。",
    )

    is_relief_only_mode = run_mode.startswith("既存デプス画像に Relief Accentuation のみ適用")
    is_layer_mode = run_mode != "デプスマップ＆レリーフ生成のみ（高速単独モード）"
    is_depth_mode = run_mode != "レイヤー分離のみ（従来モード）"

    invert_depth = False
    export_global_depth = True
    export_layer_depth_rgba = True
    export_layer_depth_local = True

    # Relief Accentuation 関連のデフォルト（単体Reliefモード以外でも参照できるよう初期化）
    depth_model_label = next(iter(DEPTH_MODEL_OPTIONS.keys()))
    depth_sculpt_preset = "高精細タイル彫刻 2x2（Relief前提・標準推奨・数秒）"
    edge_snap = True
    micro_detail_strength = 0.04
    enable_relief = True
    relief_level = 2
    apply_relief_to_layers = True

    if is_relief_only_mode:
        with st.expander("Relief Accentuation 単体適用設定（Vathography App 代替）", expanded=True):
            relief_upload = st.file_uploader(
                "深度ファイルを選択（EXR / 16-bit PNG / TIFF）",
                type=["exr", "png", "tif", "tiff"],
                key="relief_depth_file",
            )
            relief_out_format = st.selectbox(
                "出力形式",
                options=["32-bit EXR (Linear)", "16-bit EXR (Linear)", "16-bit PNG", "16-bit TIFF"],
                index=0,
            )
            enable_relief = st.checkbox(
                "Relief Accentuation（凹凸の浮き彫り強調）を実行する",
                value=True,
            )
            relief_level = st.slider(
                "Relief 強度レベル（Vathography 準拠 1〜6）",
                min_value=1,
                max_value=6,
                value=2,
                disabled=not enable_relief,
                help="1=繊細, 2=標準推奨, 3=強め（4〜6は平滑面に段差が出やすいため注意）",
                key="relief_level_single",
            )

    if is_depth_mode:
        with st.expander("立体デプス ＆ Relief Accentuation 設定", expanded=True):
            # 1. 深度モデル選択（キャッシュキーに model_id を渡すこと）
            depth_model_label = st.selectbox(
                "深度推定モデル",
                options=list(DEPTH_MODEL_OPTIONS.keys()),
                index=0,
            )
            depth_model_cfg = DEPTH_MODEL_OPTIONS[depth_model_label]
            st.caption(depth_model_cfg["note"])

            # 2. Relief 前提の立体感プリセット（最初から立体感のある Depth Map を選択）
            depth_sculpt_preset = st.selectbox(
                "深度マップ立体感プリセット（Relief前提）",
                options=[
                    "高精細タイル彫刻 2x2（Relief前提・標準推奨・数秒）",
                    "超高精細タイル彫刻 3x3 ＋ 微細凹凸ガイド（砂紋・石垣・木組み特化）",
                    "標準高速 1パス（霧マスク・滑らかな遠近向け）",
                ],
                index=0,
            )

            grid_div, default_snap, default_micro, default_gain = resolve_depth_preset(depth_sculpt_preset)

            col_d1, col_d2 = st.columns(2)
            with col_d1:
                edge_snap = st.checkbox("輝度エッジ吸着（Guided Filter）", value=default_snap)
            with col_d2:
                micro_detail_strength = st.slider(
                    "微細凹凸ガイド強度（砂紋・石肌用）",
                    min_value=0.00,
                    max_value=0.20,
                    value=default_micro,
                    step=0.01,
                    help="0.00=純粋AI深度のみ。0.04〜0.12で砂紋や彫刻の微細凹凸をデプスへ薄く刻みます（白壁・水面はレイヤー別適用推奨）。",
                )

            st.divider()

            # 3. Relief Accentuation (Local Laplacian Filter) 設定
            enable_relief = st.checkbox(
                "Relief Accentuation（凹凸の浮き彫り強調）を内蔵実行する",
                value=True,
            )
            relief_level = st.slider(
                "Relief 強度レベル（Vathography 準拠 1〜6）",
                min_value=1,
                max_value=6,
                value=2,
                disabled=not enable_relief,
                help="1=繊細, 2=標準推奨, 3=強め（4〜6は平滑面に段差が出やすいため注意）",
                key="relief_level_multi",
            )
            apply_relief_to_layers = st.checkbox(
                "各レイヤー別・領域内フル階調デプスにも Relief を自動適用",
                value=True,
                disabled=(not enable_relief),
            )

        with st.expander("デプスマップ出力設定（Depth Anything V2 Large）", expanded=True):
            depth_out_format = st.selectbox(
                "デプス出力形式（カラーレイヤーとは独立）",
                options=[
                    "カラー出力形式と同じ",
                    "32-bit EXR (Linear / Blender・Relief向け)",
                    "16-bit EXR (Linear / 軽量)",
                    "16-bit PNG",
                    "16-bit TIFF",
                ],
                index=0,
                help="EXRはBlenderやレリーフ系ツール向けのLinear 32/16-bit Float出力です。「カラー出力形式と同じ」は従来動作（出力フォーマット・ビット深度に連動）です。",
            )
            invert_depth = st.checkbox(
                "深度の極性を反転（手前＝黒 / 奥＝白）",
                value=False,
                help="デフォルトは手前＝白 / 奥＝黒です。",
            )
            export_global_depth = st.checkbox(
                "全体デプスマップを出力 (*_depth)",
                value=True,
            )
            if is_layer_mode:
                export_layer_depth_rgba = st.checkbox(
                    "各レイヤー別・透過デプスRGBAを出力 (depth_layers/*_depth_rgba)",
                    value=True,
                    help="Affinity / PhotoCraft 等でレイヤーごとに色調・スケール・不透明度・ブレンドモードを独立操作する用。",
                )
                export_layer_depth_local = st.checkbox(
                    "各レイヤー別・領域内フル階調デプスを出力 (depth_layers/*_depth_local)",
                    value=True,
                    help="各パーツ内の1%〜99%奥行き幅を0〜1フルレンジへ再ストレッチ（微細凹凸・レリーフ強調用）。",
                )

    run_btn_label = (
        "🚀 Relief Accentuation を適用"
        if is_relief_only_mode
        else "🚀 デプスマップ＆レリーフを生成"
        if run_mode == "デプスマップ＆レリーフ生成のみ（高速単独モード）"
        else "🚀 レイヤー自動分離を実行"
    )
    run_btn = st.button(
        run_btn_label,
        type="primary",
        use_container_width=True,
        disabled=(img_16bit is None and not is_relief_only_mode),
    )

# ------------------------------------------
# 中央ペイン：プレビュー ＆ 実行結果確認
# ------------------------------------------
with col_right:
    st.markdown('<p class="sec-caption">Darkroom Viewport</p>', unsafe_allow_html=True)

    if img_8bit is None:
        st.info("左ペインからRAWまたは画像ファイルを選択してください。")
    else:
        st.image(img_8bit, caption=f"入力元画像: {uploaded_file.name} ({orig_w} × {orig_h} px)", use_container_width=True)

    if run_btn and is_relief_only_mode:
        # ------------------------------------------
        # 単体 Relief Accentuation モード（Vathography App 代替）
        # ------------------------------------------
        if relief_upload is None:
            st.warning("Relief を適用する深度ファイル（EXR / PNG / TIFF）をアップロードしてください。")
        else:
            progress = st.progress(0.0, text="深度ファイルを読み込み中...")
            try:
                depth_in_f32, is_lin = load_depth_file_f32(relief_upload.getvalue(), relief_upload.name)
                progress.progress(0.30, text=f"Relief Accentuation (Lv.{relief_level}) を適用中...")

                relief_f32 = apply_relief_accentuation(
                    depth_in_f32,
                    level=relief_level,
                    is_linear_input=is_lin,
                    use_gpu=True,
                )

                # 出力形式の解決
                if relief_out_format.startswith("32-bit EXR"):
                    r_fmt, r_bits = "EXR", 32
                elif relief_out_format.startswith("16-bit EXR"):
                    r_fmt, r_bits = "EXR", 16
                elif relief_out_format == "16-bit PNG":
                    r_fmt, r_bits = "16-bit PNG", 32
                else:
                    r_fmt, r_bits = "16-bit TIFF", 32

                stem_relief = Path(relief_upload.name).stem
                r_bytes, r_ext = encode_depth_bytes(relief_f32, r_fmt, r_bits)
                r_fname = f"{stem_relief}_relief_lv{relief_level}{r_ext}"

                zip_buf_r = io.BytesIO()
                saved_r = []
                target_r = Path(save_local_dir.strip()) / stem_relief if save_local_dir.strip() else None
                if target_r is not None:
                    target_r.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_buf_r, "w", compression=zipfile.ZIP_STORED) as zf:
                    zf.writestr(r_fname, r_bytes)
                    if target_r is not None:
                        (target_r / r_fname).write_bytes(r_bytes)
                        saved_r.append(str(target_r / r_fname))

                progress.progress(1.0, text="完了！")
                st.session_state.last_zip = zip_buf_r.getvalue()
                st.session_state.last_zip_name = f"{stem_relief}_relief.zip"
                st.session_state.last_previews = [
                    ("before (元デプス)", make_depth_preview_u8(depth_in_f32)),
                    (f"relief_all (レリーフ Lv.{relief_level})", make_depth_preview_u8(relief_f32)),
                ]
                st.session_state.last_logs = [f"入力: `{relief_upload.name}` (linear={is_lin}) → Relief Lv.{relief_level}"]
                st.session_state.last_saved_dir = str(target_r) if target_r else ""
                st.session_state.last_result_message = "Relief Accentuation が完了しました。"
            except Exception as e:
                st.error(f"Relief適用エラー: {e}")

    elif run_btn and img_16bit is not None and img_8bit is not None:
        active_targets = [
            (idx + 1, st.session_state[f"slot_{idx}"].strip())
            for idx in range(5)
            if st.session_state[f"slot_{idx}"].strip()
        ]

        # モードB（デプスのみ）ではターゲット入力の検証を行わず、
        # セグメンテーション推論（Grounding DINO / SAM / Replicate）も一切実行しない
        if not active_targets and is_layer_mode:
            st.warning("少なくとも1つのターゲットを入力してください。")
        elif is_layer_mode and engine_mode.startswith("クラウド") and not replicate_token.strip():
            st.error("サイドバーに Replicate API Token を入力するか、ローカル推論モードを選択してください。")
        else:
            progress = st.progress(0.0, text="推論準備中...")

            raw_masks: List[Tuple[str, np.ndarray]] = []
            translated_log = []

            if is_layer_mode:
                # AI推論用に軽量化した8bit画像を生成
                scale = min(1.0, infer_max_side / max(orig_w, orig_h))
                inf_w, inf_h = max(16, int(round(orig_w * scale))), max(16, int(round(orig_h * scale)))
                pil_infer = Image.fromarray(cv2.resize(img_8bit, (inf_w, inf_h), interpolation=cv2.INTER_AREA))

                for step_i, (prio, jp_text) in enumerate(active_targets):
                    en_prompt = translate_prompt_to_english(jp_text, openrouter_key, openrouter_model)
                    translated_log.append(f"優先度{prio}「{jp_text}」 → `{en_prompt}`")
                    progress.progress(
                        (step_i) / (len(active_targets) + 1),
                        text=f"領域抽出中 ({step_i + 1}/{len(active_targets)}): {jp_text} ({en_prompt})",
                    )

                    if engine_mode.startswith("ローカル"):
                        mask_arr = predict_single_mask_local(
                            pil_infer, en_prompt, box_thresh, text_thresh, sam_variant
                        )
                    else:
                        mask_arr = predict_single_mask_replicate(pil_infer, en_prompt, replicate_token)

                    raw_masks.append((f"{prio:02d}_{sanitize_label(jp_text)}", mask_arr))

            progress.progress(0.85, text="優先順の排他引き算と16-bit透過データ生成中...")

            # 出力解像度の16-bit RGBベース画像を準備
            if (out_w, out_h) == (orig_w, orig_h):
                out_rgb_16 = img_16bit
                out_rgb_8 = img_8bit
            else:
                interp = cv2.INTER_AREA if out_w < orig_w else cv2.INTER_CUBIC
                out_rgb_16 = cv2.resize(img_16bit, (out_w, out_h), interpolation=interp)
                out_rgb_8 = (out_rgb_16 >> 8).astype(np.uint8)

            exclusive_layers = compute_exclusive_layers(
                raw_masks, out_w, out_h, morph_px, feather_px, include_bg
            )

            # ------------------------------------------
            # デプスマップ生成（モードA・B）
            # ------------------------------------------
            # デプス出力形式の解決（カラーレイヤー形式とは独立）
            depth_fmt = out_format  # デフォルト: カラー出力形式と同じ（従来動作）
            depth_exr_bits = 32
            if is_depth_mode:
                if depth_out_format == "32-bit EXR (Linear / Blender・Relief向け)":
                    depth_fmt = "EXR"
                    depth_exr_bits = 32
                elif depth_out_format == "16-bit EXR (Linear / 軽量)":
                    depth_fmt = "EXR"
                    depth_exr_bits = 16
                elif depth_out_format == "16-bit PNG":
                    depth_fmt = "16-bit PNG"
                elif depth_out_format == "16-bit TIFF":
                    depth_fmt = "16-bit TIFF"

            depth_f32: Optional[np.ndarray] = None
            depth_bundle: Optional[Dict] = None
            relief_f32: Optional[np.ndarray] = None
            if is_depth_mode:
                depth_model_cfg = DEPTH_MODEL_OPTIONS[depth_model_label]
                d_proc, d_model, d_dev = get_cached_depth_model(depth_model_cfg["model_id"])
                grid_div, default_snap, default_micro, default_gain = resolve_depth_preset(depth_sculpt_preset)

                if grid_div == 1 and not edge_snap and micro_detail_strength == 0:
                    progress.progress(0.88, text="深度マップ推論中（標準1パス）...")
                    depth_f32 = predict_depth_f32(
                        img_8bit_rgb=img_8bit,
                        out_w=out_w,
                        out_h=out_h,
                        processor=d_proc,
                        model=d_model,
                        device=d_dev,
                        invert=invert_depth,
                        model_kind=depth_model_cfg["kind"],
                    )
                else:
                    progress.progress(0.88, text=f"深度マップ推論中（{depth_sculpt_preset.split('（')[0]}）...")
                    depth_f32 = predict_depth_tiled_f32(
                        img_8bit_rgb=img_8bit,
                        out_w=out_w,
                        out_h=out_h,
                        processor=d_proc,
                        model=d_model,
                        device=d_dev,
                        grid_divisions=grid_div,
                        detail_gain=default_gain,
                        edge_snap=edge_snap,
                        micro_detail_strength=micro_detail_strength,
                        invert=invert_depth,
                        model_kind=depth_model_cfg["kind"],
                        progress_cb=lambda p, msg: progress.progress(0.88 + p * 0.06, text=msg),
                    )

                # 全体 Relief Accentuation（EXR出力ならLinear空間で処理）
                if enable_relief:
                    is_lin = depth_fmt == "EXR"
                    progress.progress(0.95, text=f"全体 Relief Accentuation (Lv.{relief_level}) を適用中...")
                    relief_f32 = apply_relief_accentuation(
                        depth_f32,
                        level=relief_level,
                        is_linear_input=is_lin,
                        use_gpu=True,
                    )

                if is_layer_mode and exclusive_layers and (export_layer_depth_rgba or export_layer_depth_local):
                    progress.progress(0.96, text="レイヤー別デプスマップ（透過RGBA＆領域内フル階調）を生成中...")
                    depth_bundle = build_layer_depth_bundle(
                        depth_f32,
                        exclusive_layers,
                        relief_level=(relief_level if (enable_relief and apply_relief_to_layers) else 0),
                        relief_is_linear=(depth_fmt == "EXR"),
                    )

            # ファイル書き出し＆ZIP梱包
            zip_buf = io.BytesIO()
            saved_paths = []
            target_dir = Path(save_local_dir.strip()) / stem_name if save_local_dir.strip() else None
            if target_dir is not None:
                target_dir.mkdir(parents=True, exist_ok=True)

            preview_items = []

            with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_STORED) as zf:
                # PSD選択時：全レイヤー＋マスクを1つのPSDに統合して出力
                if out_format == "16-bit PSD":
                    progress.progress(0.92, text="16-bit PSD（レイヤー＋マスク統合）を生成中...")
                    psd_bytes = encode_psd_bytes(out_rgb_16, exclusive_layers)
                    psd_name = f"{stem_name}_layers.psd"
                    zf.writestr(psd_name, psd_bytes)
                    if target_dir is not None:
                        psd_path = target_dir / psd_name
                        psd_path.write_bytes(psd_bytes)
                        saved_paths.append(str(psd_path))

                # 全体デプスマップ（モードA・B）
                if is_depth_mode and export_global_depth and depth_f32 is not None:
                    if depth_fmt == "EXR":
                        d_bytes, d_ext = encode_depth_exr_bytes(depth_f32, bit_depth=depth_exr_bits)
                    else:
                        d_bytes, d_ext = encode_mask_bytes(depth_f32, depth_fmt)
                    d_fname = f"{stem_name}_depth{d_ext}"
                    zf.writestr(d_fname, d_bytes)
                    if target_dir is not None:
                        (target_dir / d_fname).write_bytes(d_bytes)
                        saved_paths.append(str(target_dir / d_fname))
                    # 先頭タブに全体深度プレビューを追加
                    preview_items.insert(0, ("depth_all (生デプス)", make_depth_preview_u8(depth_f32)))

                # 全体 Relief Accentuation デプス（モードA・B）
                if is_depth_mode and enable_relief and relief_f32 is not None:
                    r_bytes, r_ext = encode_depth_bytes(relief_f32, depth_fmt, depth_exr_bits)
                    r_fname = f"{stem_name}_depth_relief_lv{relief_level}{r_ext}"
                    zf.writestr(r_fname, r_bytes)
                    if target_dir is not None:
                        (target_dir / r_fname).write_bytes(r_bytes)
                        saved_paths.append(str(target_dir / r_fname))
                    # 生デプスとタブ比較できるよう2番目に挿入
                    preview_items.insert(
                        1,
                        (f"relief_all (レリーフ Lv.{relief_level})", make_depth_preview_u8(relief_f32)),
                    )

                for idx_l, (layer_tag, alpha_f32) in enumerate(exclusive_layers):
                    prefix = f"{stem_name}_layer_{layer_tag}" if layer_tag != "background" else f"{stem_name}_layer_06_background"
                    if out_format != "16-bit PSD":
                        rgba_bytes, ext = encode_rgba_bytes(out_rgb_16, alpha_f32, out_format)
                        fname = f"{prefix}{ext}"
                        zf.writestr(fname, rgba_bytes)

                        if target_dir is not None:
                            out_p = target_dir / fname
                            out_p.write_bytes(rgba_bytes)
                            saved_paths.append(str(out_p))

                    if also_export_masks:
                        # PSD選択時の個別マスク画像は16-bit PNGで出力
                        mask_fmt = "16-bit PNG" if out_format == "16-bit PSD" else out_format
                        m_bytes, m_ext = encode_mask_bytes(alpha_f32, mask_fmt)
                        m_fname = f"masks/{prefix}_mask{m_ext}"
                        zf.writestr(m_fname, m_bytes)
                        if target_dir is not None:
                            mask_dir = target_dir / "masks"
                            mask_dir.mkdir(exist_ok=True)
                            (mask_dir / f"{prefix}_mask{m_ext}").write_bytes(m_bytes)

                    # 画面プレビュー用（チェッカーボード透過確認用の軽量RGBA 8bit）
                    prev_scale = min(1.0, 900 / max(out_w, out_h))
                    pw, ph = max(16, int(out_w * prev_scale)), max(16, int(out_h * prev_scale))
                    p_rgb = cv2.resize(out_rgb_8, (pw, ph), interpolation=cv2.INTER_AREA)
                    p_a = (cv2.resize(alpha_f32, (pw, ph), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8)
                    preview_items.append((layer_tag, np.dstack([p_rgb, p_a])))

                # レイヤー別デプスマップ（モードA）：depth_layers/ サブフォルダへ保存
                if is_layer_mode and depth_bundle is not None:
                    depth_rgb_16 = depth_bundle["depth_rgb_16"]
                    d_layer_dir = None
                    if target_dir is not None:
                        d_layer_dir = target_dir / "depth_layers"
                        d_layer_dir.mkdir(parents=True, exist_ok=True)

                    for item in depth_bundle["layers"]:
                        layer_tag = item["tag"]
                        alpha_f32 = item["alpha_f32"]
                        local_d_f32 = item["local_depth_f32"]
                        prefix = (
                            f"{stem_name}_layer_{layer_tag}"
                            if layer_tag != "background"
                            else f"{stem_name}_layer_06_background"
                        )

                        if export_layer_depth_rgba:
                            if depth_fmt == "EXR":
                                rgba_bytes, rgba_ext = encode_depth_exr_bytes(depth_f32, alpha_f32=alpha_f32, bit_depth=depth_exr_bits)
                            else:
                                rgba_bytes, rgba_ext = encode_rgba_bytes(depth_rgb_16, alpha_f32, depth_fmt)
                            d_rgba_name = f"depth_layers/{prefix}_depth_rgba{rgba_ext}"
                            zf.writestr(d_rgba_name, rgba_bytes)
                            if d_layer_dir is not None:
                                (d_layer_dir / f"{prefix}_depth_rgba{rgba_ext}").write_bytes(rgba_bytes)
                            preview_items.append(
                                (f"depth_{layer_tag}", make_depth_preview_u8(depth_f32, alpha_f32=alpha_f32))
                            )

                        if export_layer_depth_local:
                            if depth_fmt == "EXR":
                                local_bytes, local_ext = encode_depth_exr_bytes(local_d_f32, bit_depth=depth_exr_bits)
                            else:
                                local_bytes, local_ext = encode_mask_bytes(local_d_f32, depth_fmt)
                            d_local_name = f"depth_layers/{prefix}_depth_local{local_ext}"
                            zf.writestr(d_local_name, local_bytes)
                            if d_layer_dir is not None:
                                (d_layer_dir / f"{prefix}_depth_local{local_ext}").write_bytes(local_bytes)

                        # レイヤー別 Relief Accentuation デプス（領域内フル階調＋レリーフ）
                        if export_layer_depth_local and item.get("local_relief_f32") is not None:
                            lr_f32 = item["local_relief_f32"]
                            if depth_fmt == "EXR":
                                lr_bytes, lr_ext = encode_depth_exr_bytes(lr_f32, bit_depth=depth_exr_bits)
                            else:
                                lr_bytes, lr_ext = encode_mask_bytes(lr_f32, depth_fmt)
                            lr_name = f"depth_layers/{prefix}_depth_local_relief_lv{relief_level}{lr_ext}"
                            zf.writestr(lr_name, lr_bytes)
                            if d_layer_dir is not None:
                                (d_layer_dir / f"{prefix}_depth_local_relief_lv{relief_level}{lr_ext}").write_bytes(lr_bytes)
                            preview_items.append(
                                (f"relief_{layer_tag} (Lv.{relief_level})", make_depth_preview_u8(lr_f32, alpha_f32=alpha_f32))
                            )

            progress.progress(1.0, text="完了！")

            st.session_state.last_zip = zip_buf.getvalue()
            st.session_state.last_zip_name = f"{stem_name}_layers.zip"
            st.session_state.last_previews = preview_items
            st.session_state.last_logs = translated_log
            st.session_state.last_saved_dir = str(target_dir) if target_dir else ""
            if is_depth_mode and not is_layer_mode:
                st.session_state.last_result_message = (
                    f"デプスマップ＆レリーフ生成が完了しました。"
                    + (f"（Relief Lv.{relief_level}）" if enable_relief else "")
                )
            elif is_depth_mode:
                st.session_state.last_result_message = "レイヤー分離＋レイヤー別デプス＆レリーフ生成が完了しました。"
            else:
                st.session_state.last_result_message = "レイヤー分離が完了しました。"

    # 結果表示エリア
    if "last_previews" in st.session_state:
        st.success(st.session_state.get("last_result_message", "レイヤー分離が完了しました。"))
        if st.session_state.get("last_saved_dir"):
            st.caption(f"📁 ローカル保存先: `{st.session_state.last_saved_dir}`")

        st.download_button(
            label=f"📦 全レイヤー一括ダウンロード ({st.session_state.last_zip_name})",
            data=st.session_state.last_zip,
            file_name=st.session_state.last_zip_name,
            mime="application/zip",
            use_container_width=True,
        )

        with st.expander("変換された内部プロンプトログ"):
            for line in st.session_state.last_logs:
                st.markdown(f"- {line}")

        # 先頭タブ: カーテン式 Before/After 比較ビューア
        preview_names = [name for name, _ in st.session_state.last_previews]
        tab_labels = ["🔍 カーテン比較 (Before / After)"] + preview_names
        tabs = st.tabs(tab_labels)

        # Before/After カーテンビューア（元画像 vs 先頭のデプス/レリーフ結果）
        with tabs[0]:
            before_img = None
            after_img = None
            if img_8bit is not None:
                before_img = img_8bit
            # After は最初の depth_ または relief_ プレビューを使用
            for name, prev in st.session_state.last_previews:
                if name.startswith("depth_") or name.startswith("relief_"):
                    after_img = prev[:, :, :3] if prev.ndim == 3 and prev.shape[2] >= 3 else prev
                    break
            if before_img is not None and after_img is not None:
                # サイズを合わせる
                bh, bw = before_img.shape[:2]
                ah, aw = after_img.shape[:2]
                if (bh, bw) != (ah, aw):
                    after_img = cv2.resize(after_img, (bw, bh), interpolation=cv2.INTER_AREA)
                render_before_after_viewer(
                    before_u8_rgb=before_img,
                    after_u8_rgb=after_img,
                    before_label="Before / 元画像",
                    after_label="After / 深度＆レリーフ",
                    height=460,
                )
            else:
                st.info("Before/After比較には元画像と深度/レリーフ結果が必要です。")

        for tab, (name, rgba_prev) in zip(tabs[1:], st.session_state.last_previews):
            with tab:
                if name.startswith("depth_") or name.startswith("relief_"):
                    st.image(rgba_prev, caption=f"デプスマップ: {name}", use_container_width=True)
                else:
                    st.image(rgba_prev, caption=f"透過切り抜きレイヤー: {name}", use_container_width=True)