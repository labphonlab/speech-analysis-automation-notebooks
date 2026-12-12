"""第16章 §16.3 の間隔の集計（査読 17）。保存したログから数えた値と本文が一致するか。"""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "experiments"))
import timing_intervals as ti   # noqa: E402

LOGS = HERE / "results" / "timing"


def test_saved_immediate_run1_counts():
    r = ti.count_jumps(ti.load_onsets(LOGS / "immediate_run1.csv"))
    assert (r["n_trials"], r["n_gaps"]) == (40, 39)
    assert r["dist"] == {390: 6, 400: 27, 410: 6}
    assert len(r["off_gaps"]) == 12                       # 本文: 39 個の間隔のうち 12 個
    assert r["off_gaps"] == [4, 6, 10, 11, 13, 14, 17, 18, 21, 22, 26, 27]
    assert r["late_trials"] == [5, 6, 11, 14, 18, 22, 27]  # 本文: 遅れた試行は 7


@pytest.mark.parametrize("run", [2, 3, 4])
def test_other_immediate_runs_have_no_jumps(run):
    r = ti.count_jumps(ti.load_onsets(LOGS / f"immediate_run{run}.csv"))
    assert r["dist"] == {400: 39} and r["off_gaps"] == [] and r["late_trials"] == []


def test_one_late_trial_makes_two_off_gaps():
    onsets = [400.0 * k for k in range(10)]
    onsets[5] += 10
    r = ti.count_jumps(onsets)
    assert r["off_gaps"] == [5, 6] and r["late_trials"] == [6]      # 間隔の数 ≠ 試行の数
    assert r["dist"] == {390: 1, 400: 7, 410: 1}
