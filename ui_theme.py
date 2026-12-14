"""
ui_theme.py
KyotoLayer & Depth Studio — Pro Darkroom / Color-Grading Workstation UI Theme & Components.
Streamlit がライトテーマ認識のままでも文字が暗色背景に沈まないよう、
全ウィジェット・ラベル・ドロップダウン・アップローダの文字色を明示的に高コントラスト化しています。
"""

from __future__ import annotations

import base64
from typing import Optional

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components


STUDIO_CSS = """
<style>
/* ===== 1. Base Canvas & Color Variables ===== */
:root {
    --studio-bg: #0D0F13;
    --studio-panel: #151820;
    --studio-elevated: #1C202B;
    --studio-input: #101319;
    --studio-viewport: #08090C;
    --studio-border: rgba(237, 234, 226, 0.12);
    --studio-border-strong: rgba(212, 168, 87, 0.48);
    --studio-gold: #D4A857;
    --studio-teal: #6FD1B7;
    --studio-text: #EDEAE2;
    --studio-muted: #A6A197;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: var(--studio-bg) !important;
    color: var(--studio-text) !important;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Hiragino Kaku Gothic ProN", "Yu Gothic", sans-serif;
}

[data-testid="stHeader"] {
    background: rgba(13, 15, 19, 0.88) !important;
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--studio-border);
}
[data-testid="stHeader"] * {
    color: var(--studio-text) !important;
}

.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 1640px !important;
}

/* ===== 2. Global High-Contrast Text Protection (Light-Theme Fallback Guard) ===== */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] h5,
[data-testid="stAppViewContainer"] h6,
[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] span,
[data-testid="stWidgetLabel"] label {
    color: var(--studio-text) !important;
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span,
[data-testid="stAppViewContainer"] small {
    color: var(--studio-muted) !important;
}

[data-testid="stMarkdownContainer"] code {
    background-color: #1E2330 !important;
    color: #F0C975 !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
}

/* ===== 3. Sidebar Darkroom Panel ===== */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: #111319 !important;
    border-right: 1px solid var(--studio-border) !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] li {
    color: var(--studio-text) !important;
}
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: var(--studio-muted) !important;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem !important;
    padding-left: 1.1rem !important;
    padding-right: 1.1rem !important;
}

/* ===== 4. Studio Top Bar ===== */
.studio-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: linear-gradient(135deg, #161A23 0%, #11141B 100%);
    border: 1px solid var(--studio-border);
    border-left: 3px solid var(--studio-gold);
    border-radius: 8px;
    padding: 0.78rem 1.2rem;
    margin-bottom: 1.1rem;
}
.studio-brand {
    display: flex;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
}
.studio-brand-title {
    font-size: 1.12rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    color: var(--studio-text) !important;
}
.studio-brand-sub {
    font-size: 0.76rem;
    color: var(--studio-muted) !important;
    letter-spacing: 0.03em;
}
.studio-badges {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
}
.studio-badge {
    font-family: "SF Mono", Menlo, Monaco, Consolas, monospace;
    font-size: 0.72rem;
    padding: 3px 9px;
    border-radius: 4px;
    background: var(--studio-elevated);
    border: 1px solid var(--studio-border);
    color: var(--studio-text) !important;
}
.studio-badge.gold {
    border-color: rgba(212, 168, 87, 0.45);
    color: var(--studio-gold) !important;
    background: rgba(212, 168, 87, 0.11);
}
.studio-badge.teal {
    border-color: rgba(75, 163, 139, 0.45);
    color: var(--studio-teal) !important;
    background: rgba(75, 163, 139, 0.12);
}

/* ===== 5. Containers, Expanders & Alerts ===== */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--studio-panel) !important;
    border: 1px solid var(--studio-border) !important;
    border-radius: 8px !important;
}

div[data-testid="stExpander"] {
    background-color: var(--studio-panel) !important;
    border: 1px solid var(--studio-border) !important;
    border-radius: 7px !important;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary * {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: var(--studio-text) !important;
}
div[data-testid="stExpander"] summary svg {
    fill: var(--studio-gold) !important;
}

[data-testid="stAlert"] {
    background-color: #171B26 !important;
    border: 1px solid var(--studio-border) !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: var(--studio-text) !important;
}

/* ===== 6. Segmented Horizontal Radio & Checkboxes & Sliders ===== */
div[data-testid="stRadio"] > div[role="radiogroup"] {
    gap: 6px !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] {
    background: var(--studio-panel);
    padding: 5px;
    border-radius: 8px;
    border: 1px solid var(--studio-border);
    display: flex;
    flex-wrap: wrap;
}
div[data-testid="stRadio"] label,
div[data-testid="stRadio"] label p,
div[data-testid="stRadio"] label span,
div[data-testid="stCheckbox"] label,
div[data-testid="stCheckbox"] label p,
div[data-testid="stCheckbox"] label span {
    color: var(--studio-text) !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 6px 12px !important;
    margin: 0 !important;
    transition: all 0.15s ease;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label:hover {
    background: var(--studio-elevated);
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) {
    background: rgba(212, 168, 87, 0.16) !important;
    border-color: var(--studio-border-strong) !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"][aria-orientation="horizontal"] label:has(input:checked) p {
    color: var(--studio-gold) !important;
    font-weight: 600 !important;
}

[data-testid="stTickBarMin"],
[data-testid="stTickBarMax"],
[data-testid="stThumbValue"] {
    color: var(--studio-muted) !important;
}

/* ===== 7. Form Inputs, Selectboxes, Dropdown Menus & Dropzone ===== */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: var(--studio-input) !important;
    color: var(--studio-text) !important;
    -webkit-text-fill-color: var(--studio-text) !important;
    caret-color: var(--studio-gold) !important;
    border: 1px solid var(--studio-border) !important;
    border-radius: 6px !important;
    font-size: 0.84rem !important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: var(--studio-muted) !important;
    -webkit-text-fill-color: var(--studio-muted) !important;
    opacity: 0.75 !important;
}
.stNumberInput button {
    background-color: var(--studio-elevated) !important;
    color: var(--studio-text) !important;
    border-color: var(--studio-border) !important;
}

[data-baseweb="select"] > div {
    background-color: var(--studio-input) !important;
    border-color: var(--studio-border) !important;
    border-radius: 6px !important;
    font-size: 0.84rem !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="select"] input {
    color: var(--studio-text) !important;
    -webkit-text-fill-color: var(--studio-text) !important;
}
[data-baseweb="select"] svg {
    fill: var(--studio-muted) !important;
}

/* Dropdown Popover List */
[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: #181C26 !important;
    border: 1px solid var(--studio-border) !important;
}
ul[role="listbox"] li,
ul[role="listbox"] li span,
ul[role="listbox"] li div {
    background-color: #181C26 !important;
    color: var(--studio-text) !important;
}
ul[role="listbox"] li:hover,
ul[role="listbox"] li[aria-selected="true"] {
    background-color: #252B3A !important;
    color: var(--studio-gold) !important;
}

.stTextInput input:focus,
[data-baseweb="select"] > div:focus-within {
    border-color: var(--studio-gold) !important;
    box-shadow: 0 0 0 1px rgba(212, 168, 87, 0.35) !important;
}

/* File Uploader Dropzone */
[data-testid="stFileUploaderDropzone"] {
    background-color: #10131A !important;
    border: 1px dashed rgba(212, 168, 87, 0.42) !important;
    border-radius: 8px !important;
    padding: 0.85rem !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] div,
[data-testid="stFileUploaderDropzone"] p {
    color: var(--studio-text) !important;
}
[data-testid="stFileUploaderDropzone"] small {
    color: var(--studio-muted) !important;
}
[data-testid="stFileUploaderDropzone"] button {
    background-color: var(--studio-elevated) !important;
    color: var(--studio-text) !important;
    border: 1px solid var(--studio-border) !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--studio-gold) !important;
    background-color: #141822 !important;
}
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFile"] * {
    color: var(--studio-text) !important;
}

/* ===== 8. Buttons (Primary Gold Action vs Secondary Tool) ===== */
.stButton > button[kind="primary"],
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span {
    background: linear-gradient(180deg, #DFB566 0%, #C3933E 100%) !important;
    color: #111215 !important;
    -webkit-text-fill-color: #111215 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 6px !important;
    letter-spacing: 0.04em;
    box-shadow: 0 4px 14px rgba(212, 168, 87, 0.22);
}
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span {
    background: transparent !important;
    box-shadow: none !important;
}
.stButton > button[kind="primary"]:hover {
    filter: brightness(1.06);
}

.stButton > button[kind="secondary"],
.stDownloadButton > button {
    background-color: var(--studio-elevated) !important;
    color: var(--studio-text) !important;
    border: 1px solid var(--studio-border) !important;
    border-radius: 6px !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}
.stButton > button[kind="secondary"] p,
.stDownloadButton > button p {
    color: var(--studio-text) !important;
}
.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button:hover {
    border-color: var(--studio-gold) !important;
}
.stButton > button[kind="secondary"]:hover p,
.stDownloadButton > button:hover p {
    color: var(--studio-gold) !important;
}

/* ===== 9. Tabs & Viewport Preview ===== */
button[data-baseweb="tab"] {
    font-size: 0.81rem !important;
    font-weight: 600 !important;
    padding: 0.42rem 0.78rem !important;
    background: transparent !important;
}
button[data-baseweb="tab"] p,
button[data-baseweb="tab"] span {
    color: var(--studio-muted) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    border-bottom-color: var(--studio-gold) !important;
}
button[data-baseweb="tab"][aria-selected="true"] p,
button[data-baseweb="tab"][aria-selected="true"] span {
    color: var(--studio-gold) !important;
}

[data-testid="stImage"] img {
    border-radius: 6px;
    border: 1px solid var(--studio-border);
    background-color: #090A0D;
    background-image:
        linear-gradient(45deg, #14171F 25%, transparent 25%),
        linear-gradient(-45deg, #14171F 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #14171F 75%),
        linear-gradient(-45deg, transparent 75%, #14171F 75%);
    background-size: 16px 16px;
    background-position: 0 0, 0 8px, 8px -8px, -8px 0;
}

.sec-caption {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--studio-gold) !important;
    margin-bottom: 0.35rem;
}
</style>
"""


def inject_pro_studio_css() -> None:
    """ページ全体にプロフェッショナル・ダークルームCSSを適用する。"""
    st.markdown(STUDIO_CSS, unsafe_allow_html=True)


def render_studio_header(
    device_label: str,
    active_mode: str,
    image_meta: Optional[str] = None,
    default_fmt: str = "16-bit PNG",
) -> None:
    """画面最上部に DaVinci Resolve / Capture One 風のステータスバーを描画する。"""
    meta_badge = (
        f'<span class="studio-badge">{image_meta}</span>'
        if image_meta
        else '<span class="studio-badge">NO INPUT LOADED</span>'
    )
    html = f"""
    <div class="studio-topbar">
      <div class="studio-brand">
        <span class="studio-brand-title">KYOTO LAYER &amp; DEPTH STUDIO</span>
        <span class="studio-brand-sub">Semantic Layering · Z-Depth · Relief Accentuation Workstation</span>
      </div>
      <div class="studio-badges">
        <span class="studio-badge teal">COMPUTE: {device_label.upper()} (FP32)</span>
        <span class="studio-badge gold">{active_mode}</span>
        {meta_badge}
        <span class="studio-badge">REC: {default_fmt}</span>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def _encode_preview_jpg_b64(img_u8_rgb: np.ndarray, max_side: int = 1100, quality: int = 88) -> str:
    h, w = img_u8_rgb.shape[:2]
    scale = min(1.0, float(max_side) / float(max(w, h)))
    if scale < 1.0:
        nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        resized = cv2.resize(img_u8_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        resized = img_u8_rgb
    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def render_before_after_viewer(
    before_u8_rgb: np.ndarray,
    after_u8_rgb: np.ndarray,
    before_label: str = "Before / Original",
    after_label: str = "After / Depth & Relief",
    height: int = 460,
) -> None:
    """
    プレビュー領域内にカーテン式 Before / After 比較スライダーを描画する。
    外部ライブラリ不要・ポインター操作＆左右矢印キー対応。
    """
    b64_before = _encode_preview_jpg_b64(before_u8_rgb)
    b64_after = _encode_preview_jpg_b64(after_u8_rgb)
    if not b64_before or not b64_after:
        return

    h, w = before_u8_rgb.shape[:2]
    aspect = f"{w} / {h}"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{
        background: #08090C;
        display: flex;
        justify-content: center;
        align-items: center;
        height: 100vh;
        overflow: hidden;
        font-family: -apple-system, BlinkMacSystemFont, sans-serif;
      }}
      .ba-wrap {{
        position: relative;
        height: 100%;
        max-width: 100%;
        aspect-ratio: {aspect};
        overflow: hidden;
        border-radius: 6px;
        border: 1px solid rgba(237, 234, 226, 0.14);
        user-select: none;
        cursor: ew-resize;
      }}
      .ba-wrap img {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: contain;
        pointer-events: none;
      }}
      .ba-before {{
        position: absolute;
        inset: 0;
        clip-path: inset(0 50% 0 0);
      }}
      .ba-line {{
        position: absolute;
        top: 0; bottom: 0; left: 50%;
        width: 2px;
        background: #D4A857;
        box-shadow: 0 0 8px rgba(0,0,0,0.85);
        transform: translateX(-50%);
        pointer-events: none;
      }}
      .ba-knob {{
        position: absolute;
        top: 50%; left: 50%;
        transform: translate(-50%, -50%);
        background: rgba(14, 16, 20, 0.92);
        color: #D4A857;
        border: 1.5px solid #D4A857;
        border-radius: 999px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 700;
        white-space: nowrap;
      }}
      .tag {{
        position: absolute;
        bottom: 10px;
        font-size: 11px;
        padding: 3px 8px;
        border-radius: 4px;
        background: rgba(10, 12, 16, 0.78);
        color: #EDEAE2;
        border: 1px solid rgba(255,255,255,0.16);
        pointer-events: none;
      }}
      .tag-l {{ left: 10px; }}
      .tag-r {{ right: 10px; }}
    </style>
    </head>
    <body>
      <div class="ba-wrap" id="slider" tabindex="0">
        <img src="data:image/jpeg;base64,{b64_after}" alt="after">
        <span class="tag tag-r">{after_label}</span>
        <div class="ba-before" id="beforeBox">
          <img src="data:image/jpeg;base64,{b64_before}" alt="before">
          <span class="tag tag-l">{before_label}</span>
        </div>
        <div class="ba-line" id="line"><span class="ba-knob">◀ ▶</span></div>
      </div>
      <script>
        const slider = document.getElementById('slider');
        const beforeBox = document.getElementById('beforeBox');
        const line = document.getElementById('line');
        let dragging = false, pct = 50;
        function setPct(p) {{
          pct = Math.max(0, Math.min(100, p));
          beforeBox.style.clipPath = `inset(0 ${{100 - pct}}% 0 0)`;
          line.style.left = pct + '%';
        }}
        function move(clientX) {{
          const r = slider.getBoundingClientRect();
          setPct(((clientX - r.left) / r.width) * 100);
        }}
        slider.addEventListener('pointerdown', e => {{ dragging = true; slider.setPointerCapture(e.pointerId); move(e.clientX); }});
        slider.addEventListener('pointermove', e => {{ if (dragging) move(e.clientX); }});
        slider.addEventListener('pointerup', () => {{ dragging = false; }});
        slider.addEventListener('keydown', e => {{
          if (e.key === 'ArrowLeft') setPct(pct - 2);
          if (e.key === 'ArrowRight') setPct(pct + 2);
        }});
      </script>
    </body>
    </html>
    """
    components.html(html, height=height)
