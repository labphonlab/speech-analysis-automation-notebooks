"""図14.1 持続時間を伸ばすと破裂が複製される（第14章）。

合成音（speechpipe.synth.stop_vowel、VOT 60 ms）の全体を overlap-add で伸ばした。乱数の種は 1。
使い方: edition2/figures/ で python3 fig14_01.py
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
SERIES = Path(os.environ.get("SERIES", "~/Projects/books/_shared/series/onseigaku-library")).expanduser()
sys.path.insert(0, str(SERIES / "assets" / "figstyle"))
import seriesfig as sf                                                  # noqa: E402
from speechpipe.manipulate import DurationChange, resynthesize          # noqa: E402
from speechpipe.synth import stop_vowel                                 # noqa: E402

sf.setup()
sig, truth = stop_vowel(60)
factors = (1.0, 1.5, 2.0, 3.0)
fig, axes = plt.subplots(4, 1, figsize=(sf.TEXTWIDTH_IN, 4.2), sharex=True, sharey=True)
for ax, k, tag in zip(axes, factors, "abcd"):
    y = resynthesize(sig.samples, sig.fs, duration=DurationChange(k), seed=1).samples
    t = ((np.arange(y.size) + 0.5) / sig.fs - truth["release"] * k) * 1000
    keep = (t >= -20) & (t <= 35)
    ax.plot(t[keep], y[keep], color="0.0", linewidth=0.75)
    ax.set_title(f"({tag}) " + ("元の長さ" if k == 1.0 else f"全体を {k:g} 倍"), fontsize=9, loc="left")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
axes[0].set_xlim(-20, 35)
axes[-1].set_xlabel("指示どおりなら破裂がある時刻を 0 とした時間 (ms)")
fig.tight_layout()
sf.save(fig, str(HERE / "fig14_01"))
