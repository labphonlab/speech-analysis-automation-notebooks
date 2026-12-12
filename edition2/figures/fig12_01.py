"""図12.1 相関行列: |r| を濃淡、符号は数値で示す（第12章）。合成音（experiments/qc_table.py）。

(a) 全例をまとめて計算した相関  (b) 話者と母音の組の平均を引いてから計算した相関
使い方: edition2/figures/ で python3 fig12_01.py
"""
import os
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
sys.path.insert(0, str(HERE.parent / "code" / "experiments"))
SERIES = Path(os.environ.get("SERIES", "~/Projects/books/_shared/series/onseigaku-library")).expanduser()
sys.path.insert(0, str(SERIES / "assets" / "figstyle"))
import seriesfig as sf                                  # noqa: E402
from qc_table import make_audio, measure_table          # noqa: E402

sf.setup()
with tempfile.TemporaryDirectory() as d:
    df = measure_table(Path(d), make_audio(Path(d), seed=12))

# ここから本文の抜粋
cols = ["f0_hz", "f1_hz", "f2_hz", "duration_ms"]
within = df[cols] - df.groupby(["speaker", "vowel"])[cols].transform("mean")
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.9), layout="constrained")
for ax, data in zip(axes, (df[cols], within)):
    r = data.corr()
    im = ax.imshow(r.abs(), cmap="cividis", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(r.to_numpy()):
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                color="black" if abs(v) > 0.55 else "white")
fig.colorbar(im, ax=axes, shrink=0.8, label="|r|")
# ここまで

names = ["F0", "F1", "F2", "持続時間"]
panels = [("(a) 全例をまとめる", df[cols]), ("(b) 話者・母音の中", within)]
for ax, (title, _) in zip(axes, panels):
    ax.set_xticks(range(4), names, fontsize=8)
    ax.set_yticks(range(4), names, fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
sf.save(fig, str(HERE / "fig12_01"))
for title, data in panels:
    print(title)
    print(data.corr().round(2).to_string())
print(df[cols].notna().sum().to_string())
