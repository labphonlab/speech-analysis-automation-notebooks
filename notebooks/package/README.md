# Notebookパッケージ - 音声分析自動化マニュアル

**対応章**: 第1〜19章（本書全体）

## 📦 パッケージ内容

本書全体に対応する9個のNotebookを、単一のパッケージとして提供する。CoreとResearchのようなパッケージの分割はない。

### Notebook一覧

| Notebook | 対応章 | 内容 |
|----------|--------|------|
| `00_setup.ipynb` | 第1章 | 環境構築・Parselmouth導入 |
| `01_basic_analysis.ipynb` | 第2〜7章 | 基本的な音声分析（ピッチ・フォルマント・スペクトル・TextGrid） |
| `02_textgrid_analysis.ipynb` | 第7章 | TextGrid処理と区間分析 |
| `03_batch_processing.ipynb` | 第8章 | バッチ処理・例外処理・シャーディング |
| `04_visualization_qc.ipynb` | 第9〜10章 | 可視化・品質管理 |
| `05_resynthesis.ipynb` | 第11〜13章 | 音声編集・正規化・ピッチ操作・持続時間操作・再合成 |
| `06_stimulus_generator.ipynb` | 第14章 | 実験刺激の系統的生成 |
| `07_psychopy_template/` | 第15〜17章 | PsychoPy統合・動的実験のテンプレート集 |
| `08_research_pipeline.ipynb` | 第18〜19章 | 研究パイプライン構築 |

### その他の同梱ファイル

| ファイル | 内容 |
|----------|------|
| `requirements.txt` | 動作確認済みの依存パッケージとバージョン |
| `generate_sample_audio.py` | 動作確認用の合成音声（プレースホルダー）を生成するスクリプト。本物の録音がなくてもコードを試せる。実際の研究には本物の録音を使用すること |
| `validate_notebooks.py` | 全Notebookの構文検証スクリプト（CIパイプラインへの組み込みを想定） |

## 🚀 使い方

### 1. Google Driveにアップロード

1. このフォルダ（`package/`の中身）をGoogle Driveにアップロード
2. 推奨フォルダ構成：
   ```
   /MyDrive/
   └── project/
       ├── notebooks/     ← ここにNotebookを配置
       ├── data/          ← 音声ファイル
       ├── results/       ← 分析結果
       ├── stimuli/       ← 実験刺激
       └── experiments/   ← PsychoPy実験ファイル（第15章以降）
   ```

### 2. Google Colabで開く

1. Google DriveでNotebookファイルをダブルクリック
2. 「アプリで開く」→「Google Colaboratory」を選択

### 3. 順番に実行

まず`00_setup.ipynb`を実行して環境構築を行う。以降は本文の章立てに沿って、`01`から`08`まで順番に開いて実行すればよい。第1〜10章は同じ`01_basic_analysis.ipynb`にセルを追記しながら進む構成であり、Notebookの区切りは章の区切りと必ずしも一致しない（詳細は各Notebook冒頭の「対応章」を参照）。

## 📖 本文との関係

これらのNotebookは、**本書のコードから直接抽出**されている。

- 本文のコードブロックがそのまま含まれる
- 各セクションの説明も簡潔に含まれる
- コードの実行順序は本文と同じ

**学習方法**:

1. **初回**: まず本文を読んで理解する
2. **実践**: Notebookで実際にコードを実行する
3. **応用**: 自分の研究データで試す

## ⚙️ 必要な環境

### 第1〜14章（Google Colab）

- Googleアカウント
- Google Colab（無料）
- インターネット接続

Parselmouthは自動的にインストールされる（`00_setup.ipynb`で実行）。

### 第15章以降（PsychoPy、ローカル環境）

PsychoPyはGoogle Colabでは動作しない（GUIが必要）。ローカル環境を用意する。

```bash
# 仮想環境を作成
python -m venv psychopy_env
source psychopy_env/bin/activate  # macOS/Linux
# psychopy_env\Scripts\activate  # Windows

# 必要なパッケージをインストール
pip install praat-parselmouth
pip install psychopy
pip install pandas numpy matplotlib
```

## 📊 データの準備

音声ファイル（.wav）を`data/`フォルダに配置する。

推奨フォーマット：
- サンプリング周波数: 16000 Hz以上
- ビット深度: 16 bit
- チャンネル数: モノラル推奨

### 研究データの管理（発展的な運用）

```
project/
├── data/
│   ├── raw/           ← 元データ
│   ├── processed/     ← 処理済み
│   └── textgrids/     ← TextGrid
├── stimuli/
│   ├── pilot/         ← パイロット刺激
│   ├── experiment1/   ← 実験1の刺激
│   └── manifest.csv   ← 刺激リスト
├── experiments/
│   └── exp1/          ← PsychoPy実験
├── results/
│   ├── analysis/      ← 分析結果
│   └── figures/       ← 図表
└── notebooks/         ← Notebook
```

再現性の確保のため、すべてのパラメータをconfig.yamlに記録し、ログファイルを自動生成し、seed値を固定し、バージョン管理（Git推奨）を行うことを推奨する。

## 🔧 トラブルシューティング

### Notebookが動かない

1. `00_setup.ipynb`を最初に実行したか
2. Google Driveはマウントされているか
3. パス設定は正しいか

### 音声合成がうまくいかない（第11〜13章）

- パラメータ範囲を確認
- 元音声の品質を確認
- ピッチ範囲の設定を見直す

### PsychoPyが動かない（第15章以降）

- ローカル環境で実行しているか
- PsychoPyは正しくインストールされているか
- 画面解像度の設定を確認

### エラーが出る

- 本文の該当章を確認する
- エラーメッセージをよく読む
- 必要なファイルが正しい場所にあるか確認する

## 📞 サポート

質問やフィードバックは、本書のサポートページからお問い合わせください。

サポートページ: https://speech-notebook.carrd.co

## 🎓 学術利用について

このパッケージを使った研究成果を発表する際は、以下のように引用されたい。

```
石原健 (2026). 音声分析自動化マニュアル
― Praat・Parselmouth・Google Colabによる実装 ―
```

Notebookファイルを論文のSupplementary Materialとして公開することを推奨する。

---

## ⚖️ ライセンス

このNotebookパッケージは、「音声分析自動化マニュアル」の補助教材である。

- 研究・教育目的での使用を許可する
- 再配布は禁止
- 改変は自由だが、再配布はしないこと
- 論文への掲載・共有は許可する（出典を明記のこと）

---

**音声分析自動化マニュアル**
― Praat・Parselmouth・Google Colabによる実装 ―

著者: 石原 健
サポート: https://speech-notebook.carrd.co
