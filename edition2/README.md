# 『音声研究の自動化』第2版の付属教材

書籍の gh: はこの edition2/ からの相対パスです。測定用Pythonの依存パッケージは
[code/requirements.txt](code/requirements.txt) に記載しています。PsychoPyは書籍第16章の専用環境で実行します。

| 用途 | 入口 |
| --- | --- |
| 刺激の生成と検査 | [第15章の生成コード](code/experiments/stim_build.py) |
| 知覚実験の提示・応答記録 | [第16章のPsychoPyコード](code/experiments/psychopy_task.py) |
| ブラウザ実習 | [第17章のコード](code/experiments/adapt_experiment.html)・[合成音の教材デモ](https://labphonlab.github.io/phonetics-library/support/automation/ch17/adapt_experiment.html) |

作図を試す場合は [figures/README.md](figures/README.md) を参照してください。固定版から取得するときは、
コードと作図の二つのZIPを同じ場所に展開します。

固定版は [Release v2.0.0](https://github.com/labphonlab/speech-analysis-automation-notebooks/releases/tag/v2.0.0) にあります。
