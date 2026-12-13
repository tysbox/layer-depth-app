# `app.py` への Relief Accentuation ＆ 立体感特化 Depth Map 統合ガイド（v2）

本ドキュメントは、VS Code 内の AI エージェントが既存の `app.py` を拡張し、
1. **Relief Accentuation 前提で最初から立体感のある Depth Map プリセット選択（Fast Tiled Depth＋エッジ吸着＋マイクロ立体ガイド＋モデル選択）**
2. **Vathography App 準拠の Relief Accentuation（Fast Local Laplacian Filter Lv.1〜6）の完全内蔵（全体・レイヤー別・単体深度ファイル対応）**
を最小差分で組み込むための参照仕様書です。

同梱の最新 **`depth_engine.py`** でプロジェクト内の既存 `depth_engine.py` を上書きしてから作業してください（旧関数の後方互換はすべて維持されています）。

---

## 0. 絶対厳守事項（既存機能の保護）

- `app.py` および `depth_engine.py` の最上部（`import cv2` より前）で `os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")` と `os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")` を維持すること。
- Apple Silicon (MPS) 対策の `float32` 統一、`tifffile.EXTRASAMPLE.UNASSALPHA`（`2`）指定、PSD 出力、Linear EXR 出力、`presets.json`、RAW 読み込みを壊さないこと。

---

## 1. 新しい `depth_engine.py` の追加機能一覧

- `DEPTH_MODEL_OPTIONS`: 3種類の深度モデル辞書（Depth Anything V2 Large [標準・商用可] / Metric Outdoor [中遠景の立体配分重視] / Apple Depth Pro [※非商用・研究限定]）
- `predict_depth_tiled_f32(...)`: **Fast Tiled Depth**（グローバル＋2×2または3×3オーバーラップタイル＋ラプラシアン周波数融合＋Fast Guided Filterエッジ吸着＋任意マイクロ立体ガイド）
- `apply_relief_accentuation(depth_f32, level=2, alpha=0.5, beta=0.4, is_linear_input=False, use_gpu=True, alpha_mask_f32=None)`: Vathography App 準拠の Paris/Aubry Local Laplacian Filter（PyTorch MPS/CUDA 高速化＋OpenCV CPU フォールバック）
- `load_depth_file_f32(file_bytes, filename)`: 既存の EXR / 16-bit PNG / TIFF 深度ファイルを読み込み `(depth_f32, is_linear)` を返す（単体 Relief モード用）
- `build_layer_depth_bundle(depth_f32, exclusive_layers, relief_level=0, relief_is_linear=False)`: `relief_level > 0` を渡すと各レイヤーの局所正規化デプスへ Relief Accentuation を適用した `local_relief_f32` も同時に生成

---

## 2. `app.py` に追加する UI と接続ロジック（参照コード）

### Step A: 実行モードに「単体 Relief Accentuation モード」を追加（計4モード）

```python
run_mode = st.radio(
    "実行モード",
    options=[
        "レイヤー分離 ＋ レイヤー別デプス＆レリーフ同時生成",
        "デプスマップ＆レリーフ生成のみ（高速単独モード）",
        "既存デプス画像に Relief Accentuation のみ適用（Vathography App 代替）",
        "レイヤー分離のみ（従来モード）",
    ],
    index=0,
)
```

※「既存デプス画像に Relief Accentuation のみ適用」を選択した場合は、アップローダで `.exr` / `.png` / `.tif` / `.tiff` を受け付け、`load_depth_file_f32` → `apply_relief_accentuation` → 選択形式で保存＆Before/Afterプレビュー表示を行う。

### Step B: 「Relief前提・立体感デプスプリセット」＆「Relief Accentuation設定」UI

```python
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

    if depth_sculpt_preset.startswith("高精細タイル彫刻 2x2"):
        grid_div, default_snap, default_micro, default_gain = 2, True, 0.04, 1.20
    elif depth_sculpt_preset.startswith("超高精細タイル彫刻 3x3"):
        grid_div, default_snap, default_micro, default_gain = 3, True, 0.10, 1.30
    else:
        grid_div, default_snap, default_micro, default_gain = 1, False, 0.00, 1.00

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
    )
    apply_relief_to_layers = st.checkbox(
        "各レイヤー別・領域内フル階調デプスにも Relief を自動適用",
        value=True,
        disabled=(not enable_relief),
    )
```

### Step C: 推論と Relief Accentuation の実行接続

```python
@st.cache_resource(show_spinner="深度推定モデルを読み込み中...")
def get_cached_depth_model(model_id: str = DEFAULT_DEPTH_MODEL_ID):
    return load_depth_model(model_id=model_id)
```

1. **デプス生成部**：
   - `grid_div == 1` かつ `not edge_snap` かつ `micro_detail_strength == 0` のときは `predict_depth_f32(...)`
   - それ以外は `predict_depth_tiled_f32(..., grid_divisions=grid_div, detail_gain=default_gain, edge_snap=edge_snap, micro_detail_strength=micro_detail_strength, model_kind=depth_model_cfg["kind"], invert=invert_depth)` を呼び出す。
2. **全体 Relief Accentuation 生成部（`enable_relief=True`）**：
   - 選択されたデプス出力形式が EXR なら `is_lin = True`、PNG/TIFF なら `is_lin = False` とし、
     `relief_f32 = apply_relief_accentuation(depth_f32, level=relief_level, is_linear_input=is_lin, use_gpu=True)` を実行。
   - ファイル名 `f"{stem_name}_depth_relief_lv{relief_level}{ext}"` として ZIP およびローカル保存先へ書き出し、プレビュー先頭タブへ `relief_all (レリーフ Lv.{relief_level})` を追加して `depth_all (生デプス)` とタブ比較できるようにする。
3. **レイヤー別 Relief 出力（連結モード＋`apply_relief_to_layers=True`）**：
   - `build_layer_depth_bundle(depth_f32, exclusive_layers, relief_level=(relief_level if apply_relief_to_layers else 0), relief_is_linear=is_lin)` を呼び出す。
   - 各レイヤーの `item["local_relief_f32"]` を `depth_layers/{prefix}_depth_local_relief_lv{relief_level}{ext}` として保存し、必要に応じて透過デプスRGBA版（`depth_f32_to_rgb16(relief_f32)`＋`alpha_f32`）も書き出す。

---

## 3. 完了前検証チェックリスト

1. 仮想環境で `python -m py_compile depth_engine.py app.py` を実行し構文エラーゼロを確認。
2. 以下のワンライナーで `apply_relief_accentuation` と `encode_depth_exr_bytes` がエラーなく通ることを確認：
   ```bash
   python -c "import numpy as np, depth_engine as de; d=np.linspace(0,1,64*64,dtype=np.float32).reshape(64,64); r=de.apply_relief_accentuation(d, level=2); b,e=de.encode_depth_exr_bytes(r, bit_depth=32); print('RELIEF+EXR OK:', r.shape, r.dtype, e, len(b))"
   ```
3. 変更箇所と新しい4モードの使い方を日本語で簡潔に報告。
