"""図15.1 切り貼りで作る VOT の連続体と、母音を切る位置の違い（第15章）。

合成音（speechpipe.synth.stop_vowel、VOT 80 ms と 0 ms）を speechpipe.stimuli.splice_vot で切り貼りした。
(b) の測定値は第8章の find_release と find_voicing_onset による。
使い方: edition2/figures/ で python3 fig15_01.py
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import parselmouth

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
SERIES = Path(os.environ.get("SERIES", "~/Projects/books/_shared/series/onseigaku-library")).expanduser()
sys.path.insert(0, str(SERIES / "assets" / "figstyle"))
import seriesfig as sf                                                  # noqa: E402
from speechpipe.stimuli import splice_vot                               # noqa: E402
from speechpipe.synth import stop_vowel                                 # noqa: E402
from speechpipe.vot import find_release, find_voicing_onset, vot_ms     # noqa: E402


def token(vot):
    sig, truth = stop_vowel(vot)
    return {"x": sig.samples, "fs": sig.fs,
            "release": truth["release"], "voicing": truth["voicing"]}


long, short = token(80), token(0)
fs, release = short["fs"], short["release"]
sf.setup()
fig = plt.figure(figsize=(sf.TEXTWIDTH_IN, 5.4))
grid = fig.add_gridspec(5, 1, height_ratios=[1, 1, 1, 0.35, 2.8], hspace=0.75)   # 4段目は余白
for i, v in enumerate((10, 30, 60)):
    ax = fig.add_subplot(grid[i])
    y, _ = splice_vot(long, short, v)
    t = ((np.arange(y.size) + 0.5) / fs - release) * 1000
    keep = (t >= -15) & (t <= 95)
    ax.plot(t[keep], y[keep], color="0.0", linewidth=0.75)
    ax.axvline(0, color="0.0", linewidth=1.2)
    ax.axvline(v, color="0.0", linewidth=1.2, linestyle="--")
    ax.set_title(f"({'abc'[i]}) VOT {v} ms", fontsize=9, loc="left")
    ax.set_xlim(-15, 95)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    if i < 2:
        ax.set_xticklabels([])
    else:
        ax.set_xlabel("破裂からの時間 (ms)", fontsize=8)

ax = fig.add_subplot(grid[4])
asked = np.arange(10, 61, 5)
measured = {}
for align in ("none", "period"):
    out = []
    for v in asked:
        y, _ = splice_vot(long, short, float(v), align=align)
        out.append(vot_ms(find_release(y, fs), find_voicing_onset(parselmouth.Sound(y, fs))))
    measured[align] = out
ax.plot([10, 60], [10, 60], color="0.5", linewidth=0.75, linestyle=":", label="指定と同じ")
ax.plot(asked, measured["none"], **sf.line(0), markersize=4, label="母音を元の時間のまま切る")
ax.plot(asked, measured["period"], **sf.line(1), markersize=4, label="周期の切れ目から取る")
ax.set_xlabel("指定した VOT (ms)")
ax.set_ylabel("測定した VOT (ms)")
ax.set_title("(d) 指定した値と、出力を測った値", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=8)
sf.save(fig, str(HERE / "fig15_01"))
