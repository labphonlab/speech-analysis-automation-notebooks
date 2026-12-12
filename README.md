# 音声分析自動化マニュアル — 公開Notebook

**第2版『音声研究の自動化』**の教材は [edition2/code/](edition2/code/)・[作図教材](edition2/figures/) と
[第2版の固定版 v2.0.0](https://github.com/labphonlab/speech-analysis-automation-notebooks/releases/tag/v2.0.0) にあります。
[第17章のブラウザ教材デモ](https://labphonlab.github.io/phonetics-library/support/automation/ch17/adapt_experiment.html) では合成刺激を使います。
初版の教材は [v1.0.0](https://github.com/labphonlab/speech-analysis-automation-notebooks/releases/tag/v1.0.0) に残しています。

[![Validate public package](https://github.com/labphonlab/speech-analysis-automation-notebooks/actions/workflows/validate.yml/badge.svg)](https://github.com/labphonlab/speech-analysis-automation-notebooks/actions/workflows/validate.yml)
[![Release](https://img.shields.io/github/v/release/labphonlab/speech-analysis-automation-notebooks)](https://github.com/labphonlab/speech-analysis-automation-notebooks/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

『音声分析自動化マニュアル—PythonとParselmouthではじめる音声研究』（音声学ライブラリ 第2巻）に対応するGoogle Colab Notebookです。

## 正本と刊行時固定版

この公開リポジトリの **main** ブランチをNotebookの正本とします。刊行時点の固定版は [v1.0.0 Release](https://github.com/labphonlab/speech-analysis-automation-notebooks/releases/tag/v1.0.0) から取得できます。ReleaseにはZIPとSHA-256チェックサムを添付します。

## Notebookを開く

| 内容 | Colab |
|---|---|
| 環境構築と初期設定 | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/00_setup.ipynb) |
| 基本的な音声分析 | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/01_basic_analysis.ipynb) |
| TextGrid処理と区間分析 | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/02_textgrid_analysis.ipynb) |
| バッチ処理 | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/03_batch_processing.ipynb) |
| 可視化と品質管理 | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/04_visualization_qc.ipynb) |
| 音声編集と再合成 | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/05_resynthesis.ipynb) |
| 実験刺激の生成 | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/06_stimulus_generator.ipynb) |
| PsychoPy統合 | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/07_psychopy_template/psychopy_integration.ipynb) |
| 研究パイプライン | [Open in Colab](https://colab.research.google.com/github/labphonlab/speech-analysis-automation-notebooks/blob/main/notebooks/package/08_research_pipeline.ipynb) |

書き換えを保存するときは、Colabの「ファイル」→「ドライブにコピーを保存」を選んでください。

## コードとデータの分離

この公開リポジトリにはNotebookと合成音生成コードだけを収録し、音声、TextGrid、参加者データ、第三者コーパスは含みません。実習用の data フォルダは、書籍に記載された購入者向けZIPから取得してください。

Notebookは、Google Driveの MyDrive/project 以下に data、notebooks、output、textgrids が並ぶ構成を想定しています。ReleaseのNotebookと購入者向けデータを同じ project フォルダへ配置してください。

tools/make_sample_data.praat をPraatで実行すると、書籍実習用と同じ設計の合成音を再生成できます。生成音は実話者の録音ではありません。

## 動作環境

Parselmouth 0.4.7で検証しています。Colabのパッケージ更新により結果が変わる可能性があるため、研究利用では実行環境とパッケージ版を記録してください。

## 検証

    python tools/validate_repository.py

この検証はNotebook構造とコードファイルの構文を確認します。音響分析の再実行には購入者向けデータまたは自分で生成したテスト音が必要です。

## ライセンス

本リポジトリのコードと文書はMIT Licenseで公開しています。購入者向けZIPに含まれる素材には、そのZIP内の利用条件が別途適用されます。

## 正誤・要望

Notebookの不具合や書籍との不一致は、GitHub Issuesでお知らせください。
