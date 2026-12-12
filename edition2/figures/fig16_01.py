"""図16.1 音の提示の時刻の実測（第16章）。

`experiments/psychopy_timing.py` が折り返し（BlackHole 2ch）で録った1試行ごとの記録
`code/results/timing/{scheduled,immediate}_run[1-4].csv` から作る。測定の条件は
PsychoPy 2026.2.5 / psychtoolbox 後端 / latency class 1 / 44,100 Hz / 1,000 Hz・100 ms の
純音を 400 ms 間隔で 40 回。この計算機（Darwin 27.2.0 arm64）の値である。
使い方: edition2/figures/ で python3 fig16_01.py
"""
import csv
import io
import os
import statistics as stat
import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "code" / "results" / "timing"
SERIES = Path(os.environ.get("SERIES", "~/Projects/books/_shared/series/onseigaku-library")).expanduser()
sys.path.insert(0, str(SERIES / "assets" / "figstyle"))
import seriesfig as sf                                                  # noqa: E402

SAMPLE_MS = 1000 / 44100        # 1標本 = 0.0227 ms


def load(mode, run):
    path = RESULTS / f"{mode}_run{run}.csv"
    with io.open(path, encoding="utf-8") as fh:
        return [float(r["latency_ms"]) for r in csv.DictReader(fh)]


runs = {m: [load(m, r) for r in (1, 2, 3, 4)] for m in ("scheduled", "immediate")}
labels = {"scheduled": "指示した時刻に鳴らす", "immediate": "すぐ鳴らす"}

sf.setup()
fig = plt.figure(figsize=(sf.TEXTWIDTH_IN, 4.6))
grid = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.55)

# (a) 1試行ごとの遅れ（各方式の第1回）
ax = fig.add_subplot(grid[0])
for i, mode in enumerate(("immediate", "scheduled")):
    v = runs[mode][0]
    ax.plot(range(1, len(v) + 1), v, **sf.line(i, marker=False), label=labels[mode])
ax.axhline(0, color=sf.RULE, linewidth=0.75, linestyle=":")
ax.set_xlabel("試行")
ax.set_ylabel("指示した時刻からの遅れ (ms)")
ax.set_xlim(0, 41)
ax.set_title("(a) 1試行ごとの遅れ（各方式の第1回、40試行）", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=8, loc="center right")

# (b) 実行ごとの最小〜最大と平均
ax = fig.add_subplot(grid[1])
rows = [(m, r) for m in ("scheduled", "immediate") for r in range(4)]
for y, (mode, r) in enumerate(rows):
    v = runs[mode][r]
    i = 0 if mode == "immediate" else 1
    ax.plot([min(v), max(v)], [y, y], **sf.line(i, marker=False), linewidth=2.2)
    m = sf.line(i); m.pop("linestyle", None)
    ax.plot([stat.mean(v)], [y], **m, linestyle="none", markersize=5)
ax.axvspan(-SAMPLE_MS, SAMPLE_MS, color=sf.GRID, zorder=0)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([f"{labels[m]} 第{r + 1}回" for m, r in rows], fontsize=7.5)
ax.set_xlabel("指示した時刻からの遅れ (ms)　帯は±1標本（0.023 ms）")
ax.set_xlim(-2, 28)
ax.invert_yaxis()
ax.set_title("(b) 実行ごとの最小〜最大（線）と平均（印）", fontsize=9, loc="left")

sf.save(fig, str(HERE / "fig16_01"))
