# Kyoto Layer & Depth Studio

**自然言語による非破壊レイヤー自動分離・高精細 Z-Depth 推定・Relief Accentuation（立体凹凸彫刻）を統合した、ローカル完結型フォトアート・ワークステーション**

RAW（`.ARW`, `.CR3`, `.NEF`, `.RAF`, `.DNG` 等）や 16-bit TIFF / PNG / WebP から、自然言語の指示だけで重なりや隙間のない **16-bit 透過切り抜きレイヤー** と **高階調デプスマップ・レリーフ彫刻パス** を一括生成します。  
Affinity / PhotoCraft、DaVinci Resolve Studio、Blender などの後続仕上げ工程へ、階調劣化やガンマ往復なしで直結できる素材を一画面で構築できます。

---

## 主な特徴

### 1. 4つの実行モード（用途に応じた高速切替）
1. **統合ワークフロー（レイヤー ＋ 深度＆レリーフ同時生成）**  
   自然言語によるパーツ別レイヤー分離と、全体・レイヤー別の Z-Depth／Relief Accentuation を一括実行します。
2. **深度 ＆ レリーフ単体（高速単独モード）**  
   物体検出をスキップし、写真1枚から数秒で高立体感デプスマップと Relief Accentuation を生成します。
3. **既存デプス → Relief 強調のみ（Vathography App 代替モード）**  
   既存の EXR / 16-bit PNG / 16-bit TIFF 深度マップを読み込み、Local Laplacian Filter による凹凸強調（Lv.1〜6）のみを高速適用します。
4. **レイヤー分離のみ**  
   自然言語ターゲット指定による 16-bit 透過レイヤーと白黒マスクのみを抽出します。

### 2. 自然言語による排他レイヤー分離（最大5対象 ＋ 自動背景）
- **Grounding DINO + SAM** によるゼロショット領域抽出と、京都・日本庭園・寺社建築語彙を内蔵した日英視覚プロンプト変換（任意で OpenRouter LLM 翻訳にも対応）。
- **優先度順・排他引き算＋正規化フェザー**：リストの上から順に領域を確定させ、境界フェザー適用後も全レイヤー（最大5層＋自動背景）の不透明度合計が全ピクセルで `1.0` になるよう正規化。重ねた際の隙間や黒ずみを防ぎます。
- **カスタムプリセット管理（`presets.json`）**：枯山水・古刹と紅葉・池泉庭園・竹林の初期プリセットに加え、画面上から新規登録・上書き・削除が可能です。

### 3. Relief Accentuation 前提の高立体感 Z-Depth 推定（`depth_engine.py`）
- **複数モデル対応**：
  - `Depth Anything V2 Large`（推奨・高速・Apache 2.0 商用利用可）
  - `Depth Anything V2 Metric Outdoor Large`（中景〜遠景の立体配分重視・対数逆深度変換）
  - `Apple Depth Pro`（枝葉・建築輪郭の高精細抽出 ※非商用・研究目的限定）
- **立体感プリセット**：
  - **高精細タイル彫刻 2×2**：グローバルパス＋オーバーラップタイル推論＋ラプラシアン周波数融合＋Fast Guided Filter エッジ吸着により、数秒のまま細部の彫りを引き出します。
  - **超高精細タイル彫刻 3×3 ＋ 微細凹凸ガイド**：枯山水の砂紋・石垣・古木の樹皮など、微細な凹凸を強調したいカットに特化。
  - **標準高速 1パス**：霧化マスクや滑らかな空気遠近向け。

### 4. Vathography 準拠の Built-in Relief Accentuation
- **Paris / Aubry 方式 Local Laplacian Filter**（`alpha = 0.5`, `beta = 0.4`, レベル 1〜6）をネイティブ実装。
- PyTorch GPU（Apple Silicon MPS / NVIDIA CUDA）によるストリーミング演算と OpenCV CPU フォールバックにより、高画素画像でもタイル分割による継ぎ目や過大なメモリ消費を起こさず一括処理します。
- Linear EXR 入力時は自動で sRGB カーブ変換後にフィルタを適用し、リニア空間へ戻して出力します。

### 5. レイヤー別デプスバンドル（パーツ単位の非破壊彫刻）
各切り抜きレイヤーごとに、以下の専用デプス素材を `depth_layers/` へ同時出力できます。
- **透過デプスレイヤー（`*_depth_rgba`）**：全画面基準の深度＋各レイヤーの透過アルファ。Affinity / PhotoCraft でパーツ別に色調（グラデーションマップ）・スケール・位置・不透明度を独立操作できます。
- **領域内フル階調デプス（`*_depth_local` / `*_depth_local_relief_lvX`）**：各パーツ有効領域内の `1%〜99%` 深度幅だけを `0.0〜1.0` フルレンジへ再ストレッチし、微細な凹凸階調を最大化します。

### 6. プロフェッショナル・ダークルーム UI（`ui_theme.py`）
- ダークルーム・カラーグレーディング環境に合わせた低反射ダークテーマ（`.streamlit/config.toml`）。
- 透過エッジの抜けを一目で確認できる市松模様ビューポートと、ドラッグ／左右矢印キー対応の **カーテン式 Before / After 比較スライダー** を内蔵。

---

## ディレクトリ構成

```text
KyotoLayerApp/
├── .streamlit/
│   └── config.toml          # ダークルームテーマ・アップロード上限設定
├── app.py                   # Streamlit メインアプリケーション
├── depth_engine.py          # 深度推定・Fast Tiled Depth・Relief Accentuation・EXR出力エンジン
├── ui_theme.py              # ダークルームCSS・ステータスバー・カーテン比較ビューア
├── presets.json             # 自然言語ターゲットのプリセット定義（自動生成・編集可）
├── requirements.txt         # Python 依存パッケージ一覧
└── README.md                # 本ドキュメント
```

---

## 動作環境

- **OS**: macOS (Apple Silicon M1 / M2 / M3 / M4 推奨) / Linux / Windows
- **Python**: 3.10 〜 3.12 推奨
- **メモリ**: 16GB 以上（32GB 以上推奨）
- **アクセラレーション**: Apple Silicon MPS / NVIDIA CUDA 自動検出（未搭載環境では CPU 自動フォールバック）

---

## セットアップと起動方法

### 1. 仮想環境の作成と依存ライブラリのインストール

```bash
git clone <your-repository-url> KyotoLayerApp
cd KyotoLayerApp

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

※ RAW ファイル（`.ARW`, `.CR3`, `.NEF`, `.RAF`, `.DNG` 等）を直接読み込む場合は `rawpy` が使用されます。

### 2. アプリの起動（ローカル単体）

```bash
source .venv/bin/activate
streamlit run app.py
```

初回実行時のみ、選択した AI モデルの重みが Hugging Face Hub から `~/.cache/huggingface/hub/` へ自動ダウンロードされます。2回目以降はオフライン環境でも高速に動作します。

macOS の `GenLayer.app` から起動する場合は、アプリバンドル内の `Contents/Resources` に同梱されたプロジェクトファイルを使用します。実行時の Python 環境と編集可能なプリセットは `~/Library/Application Support/GenLayer` に保存され、iCloud 上のプロジェクトフォルダには依存しません。

### 3. LAN 経由での2台分業起動（例：M4 / M2 Max Mac で推論 ＋ 別PCブラウザから操作）

```bash
streamlit run app.py --server.address 0.0.0.0 --server.maxUploadSize 1000
```

表示される `Network URL`（例：`http://192.168.x.x:8501`）へ同一ネットワーク内の別端末ブラウザからアクセスし、一括 ZIP で素材を受け取ることができます。

---

## 出力ファイル構成とワークフロー連携

実行完了後、指定したローカルフォルダ（および一括ダウンロード ZIP）に以下の構成で書き出されます。

```text
<画像ファイル名>/
├── <stem>_layer_01_<ターゲット名>.png       # 16-bit 透過切り抜きレイヤー (RGBA)
├── ...
├── <stem>_layer_06_background.png        # 自動生成された背景レイヤー (RGBA)
├── <stem>_depth.png / .exr               # 全体 Z-Depth マップ
├── <stem>_depth_relief_lv2.png / .exr    # Relief Accentuation 適用済み全体デプス
├── masks/
│   └── <stem>_layer_01_<ターゲット名>_mask.png  # 白黒マスク（DaVinci Resolve 外部マット用）
└── depth_layers/
    ├── <stem>_layer_01_<ターゲット名>_depth_rgba.png / .exr
    ├── <stem>_layer_01_<ターゲット名>_depth_local.png / .exr
    └── <stem>_layer_01_<ターゲット名>_depth_local_relief_lv2.png / .exr
```

### 後続アプリケーションとの推奨連携
- **Affinity / PhotoCraft**：
  - カラーレイヤー（16-bit PNG / TIFF）の直上に `*_depth_rgba` や `*_depth_local_relief` をクリッピング配置し、`Soft Light` や `Luminosity`（不透明度 10〜30%）でパーツ単位の立体彫刻・グラデーションマップ配色を行います。
- **DaVinci Resolve Studio**：
  - `masks/*_mask` を外部マット（External Matte）へ接続してノード単位の独立グレーディングを行い、`*_depth.exr` で霧化・空気遠近・光芒を制御します。
- **Blender（Vathography アドオン等）**：
  - デプス出力形式に `32-bit EXR (Linear)` または `16-bit EXR (Linear)` を選択し、ハイトフィールドメッシュの押し出し・立体造形へそのまま入力します。

---

## 実装上の技術ポイント

- **Apple Silicon (MPS) 安定化**：PyTorch MPS バックエンドにおける `float64` 演算エラーを回避するため、モデル重み・入力テンソル・リサイズ・正規化・ピラミッド演算のすべてを `float32` で統一しています。
- **OpenEXR 初期化順序**：`import cv2` より前に `os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")` を設定し、32-bit Float / 16-bit Half-Float Linear EXR（ZIP可逆圧縮）の入出力を有効化しています。
- **TIFF アルファ仕様準拠**：`tifffile` 書き出し時は `EXTRASAMPLE.UNASSALPHA`（`2`）を使用し、新版ライブラリとの互換性を確保しています。

---

## モデルライセンスに関する注意事項

本アプリは複数のオープンモデルを組み合わせて利用します。生成物の商用利用を行う場合は、選択したモデルのライセンス条件をご確認ください。

| コンポーネント / モデル | ライセンス目安 | 商用利用 |
| :--- | :--- | :--- |
| Grounding DINO (`IDEA-Research/grounding-dino-base`) | Apache License 2.0 | 可 |
| Segment Anything (`facebook/sam-vit-*`) | Apache License 2.0 | 可 |
| Depth Anything V2 Large (`depth-anything/Depth-Anything-V2-Large-hf`) | Apache License 2.0 | 可 |
| Depth Anything V2 Metric Outdoor Large | CC-BY-NC-4.0 | 不可（非商用限定） |
| Apple Depth Pro (`apple/DepthPro-hf`) | Apple Sample Code License | 不可（研究・非商用限定） |
