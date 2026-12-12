"""図12.2 分布の確認（第12章）。合成音（experiments/qc_table.py）。

(a) 話者と句内の位置ごとの F0。数字は欠測の数、短い線は正解の平均（合成音なので分かる）
(b) 話者ごとの /i/ の F2。短い線は性別の代表値（Yazawa & Kondo 2019）
使い方: edition2/figures/ で python3 fig12_02.py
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
from speechpipe.reference import YAZAWA2019             # noqa: E402

sf.setup()
with tempfile.TemporaryDirectory() as d:
    truth = make_audio(Path(d), seed=12)
    df = measure_table(Path(d), truth)

rng = np.random.default_rng(0)
fig, (ax, bx) = plt.subplots(2, 1, figsize=(sf.TEXTWIDTH_IN, 4.6),
                             gridspec_kw={"height_ratios": [1.35, 1]})
x, ticks = 0.0, []
for spk in ("s1", "s2", "s3", "s4"):
    for pos, label in (("mid", "途中"), ("final", "句末")):
        cell = (df.speaker == spk) & (df.position == pos)
        v = df.f0_hz[cell]
        ax.plot(x + rng.uniform(-0.18, 0.18, len(v)), v, linestyle="none", color="0.45",
                marker="o" if pos == "mid" else "s", markersize=3)
        true = truth.f0_true[cell.to_numpy()].mean()
        ax.plot([x - 0.3, x + 0.3], [true, true], color="0.0", linewidth=1.6)
        ax.text(x, 292, str(int(v.isna().sum())), ha="center", fontsize=8)
        ticks.append((x, f"{spk}\n{label}"))
        x += 1.0
    x += 0.4
ax.axhline(75, color="0.0", linestyle=(0, (4, 2)), linewidth=1.0)
ax.text(x - 0.9, 80, "下限 75 Hz", fontsize=8, ha="right")
ax.set_xticks(*zip(*ticks), fontsize=8)
ax.set_ylim(55, 310)
ax.set_ylabel("F0 (Hz)")
ax.set_title("(a) F0（上の数字は欠測の数、短い線は正解の平均）", fontsize=9, loc="left")

for k, spk in enumerate(("s1", "s2", "s3", "s4")):
    cell = (df.speaker == spk) & (df.vowel == "i")
    sex = df.sex[cell].iloc[0]
    v = df.f2_hz[cell]
    bx.plot(k + rng.uniform(-0.15, 0.15, len(v)), v, linestyle="none", color="0.45",
            marker="o", markersize=3.5)
    ref = YAZAWA2019[sex]["i"][1]
    bx.plot([k - 0.3, k + 0.3], [ref, ref], color="0.0", linewidth=1.6)
bx.set_xticks(range(4), ["s1（男）", "s2（男）", "s3（女）", "s4（女）"], fontsize=8)
bx.set_xlim(-0.6, 3.6)
bx.set_ylim(1200, 2900)
bx.set_ylabel("F2 (Hz)")
bx.set_title("(b) /i/ の F2（短い線は性別の代表値）", fontsize=9, loc="left")
fig.tight_layout()
sf.save(fig, str(HERE / "fig12_02"))
print(df.groupby(["speaker", "position"]).f0_hz.agg(["size", "count", "mean"]).round(2).to_string())
print(df[df.vowel == "i"].groupby("speaker").f2_hz.agg(["mean", "std"]).round(0).to_string())
