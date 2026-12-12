# 『音声研究の自動化』第2版の作図教材

図を生成するPythonスクリプト9本と、同じ図のPNG・SVGを収録しています。
ZIPで取得した場合は、コードZIPとこの作図ZIPを同じフォルダに展開し、二つの
`edition2/` を統合してください。

```sh
cd edition2
python3 -m pip install -r code/requirements.txt
MPLBACKEND=Agg SERIES="$PWD" PYTHONPATH="$PWD/assets/figstyle" python3 figures/fig15_01.py
```

図15.1のPNGとSVGが `figures/` に出力されます。日本語のラベルを描くには
Hiragino Sans、Noto Sans CJK JP、IPAexGothic、Yu Gothicなどが必要です。
図16.1は `code/results/timing/` に収録した計時資料を読み込みます。
