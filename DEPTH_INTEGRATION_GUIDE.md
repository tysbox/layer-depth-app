# `app.py` への Depth Anything V2 Large 統合・参照実装ガイド

本ドキュメントは、VS Code 内の AI エージェントが既存の自然言語レイヤー分離アプリ（`app.py`）を最小差分・無破壊で拡張するための**参照資料および実装仕様書**です。
同梱の **`depth_engine.py`** をプロジェクトルート（`app.py` と同じ階層）に配置した状態で作業してください。

---

## 0. 絶対厳守事項（既存修正の保護）

既存の `app.py` にはユーザー環境固有の重要な修正がすでに入っています。以下を**絶対に巻き戻したり上書き削除したりしないでください**：
1. **Apple Silicon (MPS) の `float32` 統一**：SAM / Grounding DINO / 排他処理の `float32` 変換ロジックを維持すること。
2. **`tifffile` 新版仕様の維持**：16-bit TIFF のアルファ指定は `tifffile.EXTRASAMPLE.UNASSALPHA`（または整数 `2`）を維持し、廃止済みの文字列 `"unassoc"` へ戻さないこと。
3. **既存の出力機能・プリセット機能の保護**：PSD 出力（導入済みの場合）、16-bit PNG / 16-bit TIFF / 8-bit PNG 出力、`presets.json` 管理、RAW 読み込み（`rawpy`）、ローカル自動保存、ZIP 一括ダウンロードをそのまま維持すること。

---

## 1. 同梱モジュール `depth_engine.py` の公開関数

デプス推定およびレイヤー別デプス生成のコアロジックは **`depth_engine.py`** に実装済みです。`app.py` 側ではこれらをインポートして呼び出すだけで完結します。

- `DEFAULT_DEPTH_MODEL_ID`: `"depth-anything/Depth-Anything-V2-Large-hf"`
- `load_depth_model(model_id=DEFAULT_DEPTH_MODEL_ID)` -> `(processor, model, device)`
- `predict_depth_f32(img_8bit_rgb, out_w, out_h, processor, model, device, invert=False)` -> `(out_h, out_w) np.float32 [0.0, 1.0]`
- `build_layer_depth_bundle(depth_f32, exclusive_layers)` -> `{"depth_rgb_16": (H,W,3) uint16, "layers": [{"tag", "alpha_f32", "local_depth_f32"}, ...]}`
- `make_depth_preview_u8(depth_f32, max_side=900, alpha_f32=None)` -> 8-bit RGB または RGBA プレビュー配列

---

## 2. `app.py` への具体的な組み込みスニペット（参照コード）

※関数名や変数名（`encode_rgba_bytes`, `encode_mask_bytes`, `out_format`, `target_dir`, `stem_name`, `preview_items` 等）は、必ず実際の `app.py` の実装に合わせて接続してください。

### Step A: インポートとモデルキャッシュの追加

```python
from depth_engine import (
    DEFAULT_DEPTH_MODEL_ID,
    build_layer_depth_bundle,
    load_depth_model,
    make_depth_preview_u8,
    predict_depth_f32,
)

@st.cache_resource(show_spinner="Depth Anything V2 Large を読み込み中（初回のみダウンロード）...")
def get_cached_depth_model(model_id: str = DEFAULT_DEPTH_MODEL_ID):
    return load_depth_model(model_id=model_id)
```

### Step B: 3つの動作モード切替とデプス設定UI（右ペイン／実行ボタン上）

```python
run_mode = st.radio(
    "実行モード",
    options=[
        "レイヤー分離 ＋ レイヤー別デプス同時生成",
        "デプスマップ生成のみ（高速単独モード）",
        "レイヤー分離のみ（従来モード）",
    ],
    index=0,
)

is_layer_mode = run_mode != "デプスマップ生成のみ（高速単独モード）"
is_depth_mode = run_mode != "レイヤー分離のみ（従来モード）"

invert_depth = False
export_global_depth = True
export_layer_depth_rgba = True
export_layer_depth_local = True

if is_depth_mode:
    with st.expander("デプスマップ出力設定（Depth Anything V2 Large）", expanded=True):
        invert_depth = st.checkbox("深度の極性を反転（手前＝黒 / 奥＝白）", value=False)
        export_global_depth = st.checkbox("全体デプスマップを出力 (*_depth)", value=True)
        if is_layer_mode:
            export_layer_depth_rgba = st.checkbox(
                "各レイヤー別・透過デプスRGBAを出力 (depth_layers/*_depth_rgba)",
                value=True,
                help="Affinity / PhotoCraft でレイヤーごとに色・スケール・不透明度を独立操作する用",
            )
            export_layer_depth_local = st.checkbox(
                "各レイヤー別・領域内フル階調デプスを出力 (depth_layers/*_depth_local)",
                value=True,
                help="各パーツ内の1%〜99%奥行き幅を0〜1フルレンジへ再ストレッチ（微細凹凸・レリーフ強調用）",
            )
```

### Step C: 実行分岐と書き出し・プレビュー統合

1. **バリデーション分岐**：
   - `is_layer_mode` が `False`（＝デプスマップ生成のみ）のときは、ターゲット入力が空であってもエラー・警告にせずそのままデプス生成へ進むこと。
   - また、デプス単独モード時は Grounding DINO / SAM / Replicate の推論を一切実行しないこと。

2. **デプス生成・保存・ZIP格納・プレビュー追加の参照コード**：

```python
if is_depth_mode:
    progress.progress(0.88, text="深度マップ推論中 (Depth Anything V2 Large)...")
    d_proc, d_model, d_dev = get_cached_depth_model()
    depth_f32 = predict_depth_f32(
        img_8bit_rgb=img_8bit,
        out_w=out_w,
        out_h=out_h,
        processor=d_proc,
        model=d_model,
        device=d_dev,
        invert=invert_depth,
    )

    # 1) 全体デプスマップ保存
    if export_global_depth:
        d_bytes, d_ext = encode_mask_bytes(depth_f32, out_format)
        d_fname = f"{stem_name}_depth{d_ext}"
        zf.writestr(d_fname, d_bytes)
        if target_dir is not None:
            (target_dir / d_fname).write_bytes(d_bytes)
        preview_items.insert(0, ("depth_all (全体深度)", make_depth_preview_u8(depth_f32)))

    # 2) レイヤー別デプスマップ同時出力（連結モード時）
    if is_layer_mode and exclusive_layers and (export_layer_depth_rgba or export_layer_depth_local):
        progress.progress(0.94, text="レイヤー別デプスマップ（透過RGBA＆領域内フル階調）を生成中...")
        bundle = build_layer_depth_bundle(depth_f32, exclusive_layers)
        depth_rgb_16 = bundle["depth_rgb_16"]

        d_layer_dir = None
        if target_dir is not None:
            d_layer_dir = target_dir / "depth_layers"
            d_layer_dir.mkdir(parents=True, exist_ok=True)

        for item in bundle["layers"]:
            layer_tag = item["tag"]
            alpha_f32 = item["alpha_f32"]
            local_d_f32 = item["local_depth_f32"]
            prefix = (
                f"{stem_name}_layer_{layer_tag}"
                if layer_tag != "background"
                else f"{stem_name}_layer_06_background"
            )

            if export_layer_depth_rgba:
                rgba_bytes, rgba_ext = encode_rgba_bytes(depth_rgb_16, alpha_f32, out_format)
                zf.writestr(f"depth_layers/{prefix}_depth_rgba{rgba_ext}", rgba_bytes)
                if d_layer_dir is not None:
                    (d_layer_dir / f"{prefix}_depth_rgba{rgba_ext}").write_bytes(rgba_bytes)
                preview_items.append(
                    (f"depth_{layer_tag}", make_depth_preview_u8(depth_f32, alpha_f32=alpha_f32))
                )

            if export_layer_depth_local:
                local_bytes, local_ext = encode_mask_bytes(local_d_f32, out_format)
                zf.writestr(f"depth_layers/{prefix}_depth_local{local_ext}", local_bytes)
                if d_layer_dir is not None:
                    (d_layer_dir / f"{prefix}_depth_local{local_ext}").write_bytes(local_bytes)
```

---

## 3. PSD 出力との連携（任意・既存に PSD 出力がある場合）

既存の `app.py` に `save_16bit_psd_with_masks` 等の PSD 書き出し機能がある場合は、ユーザー設定で「PSD内にも全体デプスおよびレイヤー別デプスを含める」オプションを任意で追加可能です（`depth_rgb_16` と各 `alpha_f32` を同じ形式でレイヤー追加するだけ）。既存のカラーレイヤー PSD 出力が壊れないよう、既存の挙動は維持してください。

---

## 4. 完了前検証チェックリスト

1. プロジェクト仮想環境（`.venv`）にて `python -m py_compile depth_engine.py app.py` を実行し構文エラーゼロを確認。
2. 既存 `app.py` の `tifffile` 書き出し・`float32` 処理・プリセット・PSD 出力が変更前後で維持されていることを `git diff` または差分確認で検証。
3. 変更箇所と起動コマンドを日本語で簡潔に報告。
