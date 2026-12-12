"""第16章 §16.3 の「試行の間隔」の表を、保存したログから数える。

使い方: python3 experiments/timing_intervals.py [results/timing]

数える単位を2つに分ける。
  間隔 … 連続する2試行の音の始まり（onset_s）の差。40 試行なら 39 個。
  試行 … 最初の試行を基準にした格子（isi の整数倍）から外れて鳴った試行。
本文の表・まとめ・図の数は、すべてこの出力から取る。
"""
import csv
import sys
from collections import Counter
from pathlib import Path

ISI_MS = 400.0
STEP_MS = 10.0          # 外れの単位（441 標本）。1 ms 未満の丸めは同じ値として数える


def load_onsets(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return [float(r["onset_s"]) * 1000.0 for r in csv.DictReader(fh)]


def count_jumps(onsets_ms, isi_ms=ISI_MS):
    """間隔の分布、外れた間隔の位置（1 始まり）、格子から遅れた試行の番号（1 始まり）を返す。"""
    gaps = [b - a for a, b in zip(onsets_ms, onsets_ms[1:])]
    dist = Counter(round(g) for g in gaps)
    off_gaps = [i + 1 for i, g in enumerate(gaps) if abs(g - isi_ms) >= 1.0]
    late = [k + 1 for k, t in enumerate(onsets_ms)
            if abs(t - onsets_ms[0] - isi_ms * k) >= 1.0]
    return {"n_trials": len(onsets_ms), "n_gaps": len(gaps), "dist": dict(sorted(dist.items())),
            "off_gaps": off_gaps, "late_trials": late}


def main(root):
    for mode in ("immediate", "scheduled"):
        for run in (1, 2, 3, 4):
            r = count_jumps(load_onsets(Path(root) / f"{mode}_run{run}.csv"))
            print(f"{mode:9s} run{run}: 試行 {r['n_trials']} 間隔 {r['n_gaps']}  "
                  f"分布 {r['dist']}  外れた間隔 {len(r['off_gaps'])} 個 {r['off_gaps']}  "
                  f"遅れた試行 {len(r['late_trials'])} {r['late_trials']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results" / "timing")
