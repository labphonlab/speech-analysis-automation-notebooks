"""図8.1 破裂と声帯振動開始の2つの点（第8章）。合成音（speechpipe.synth.stop_vowel）。

(a) VOT = −90 ms（先行有声）  (b) VOT = +60 ms
使い方: edition2/figures/ で python3 fig08_01.py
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
import seriesfig as sf                                  # noqa: E402
from speechpipe.synth import stop_vowel                 # noqa: E402

sf.setup()
fig, axes = plt.subplots(2, 1, figsize=(sf.TEXTWIDTH_IN, 3.2), sharex=True)
for ax, vot, tag in zip(axes, (-90, 60), ("(a)", "(b)")):
    sig, truth = stop_vowel(vot)
    t = (np.arange(sig.samples.size) / sig.fs - truth["release"]) * 1000
    ax.plot(t, sig.samples, color="0.35", linewidth=0.75)
    ax.axvline(0, color="0.0", linestyle="-", linewidth=1.4)
    ax.axvline(vot, color="0.0", linestyle=(0, (4, 2)), linewidth=1.4)
    left = vot < 0
    ax.text(3, 0.50, "破裂", fontsize=8, va="bottom")
    ax.text(vot - 3 if left else vot + 3, 0.50, "声帯振動開始", fontsize=8, va="bottom",
            ha="right" if left else "left")
    ax.set_title(f"{tag} VOT = {vot:+d} ms".replace("-", "−"), fontsize=9, loc="left")
    ax.set_ylim(-0.55, 0.72)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
axes[0].set_xlim(-140, 140)
axes[1].set_xlabel("破裂を 0 とした時間 (ms)")
fig.tight_layout()
sf.save(fig, str(HERE / "fig08_01"))
