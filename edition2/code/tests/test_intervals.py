"""区間の検査・要約・比較（intervals.py）の検証。欠損は NaN（必須修正 M11）。"""
import numpy as np
import pytest

from speechpipe.intervals import (TierSpec, check_alignment, check_textgrid, compare_boundaries,
                                  compare_points, interval_table, summarize_interval)
from speechpipe.textgrid import Interval, Point, TextGrid, Tier

nan = float("nan")


def _itier(name, rows, xmin=0.0, xmax=1.0):
    return Tier(name, "IntervalTier", xmin, xmax, [Interval(*r) for r in rows])


def _ptier(name, rows):
    return Tier(name, "TextTier", 0.0, 1.0, [Point(*r) for r in rows])


def _codes(issues):
    return [i.code for i in issues]


def test_clean_textgrid_has_no_issues():
    tg = TextGrid(0, 1, [_itier("p", [(0, 0.5, "a"), (0.5, 1, "")]), _ptier("m", [(0.2, "rel")])])
    spec = [TierSpec("p", labels={"a"}), TierSpec("m", "TextTier", {"rel"})]
    assert check_textgrid(tg, spec, duration=1.0, min_duration=0.01) == []


@pytest.mark.parametrize("rows, expected", [
    ([(0, 0.4, "a"), (0.5, 1, "b")], ["gap"]),
    ([(0, 0.6, "a"), (0.5, 1, "b")], ["overlap"]),
    ([(0, 0.5, "a"), (0.5, 0.9, "b")], ["gap"]),               # 末尾が埋まっていない
    ([(0.1, 0.5, "a"), (0.5, 1, "b")], ["gap"]),               # 先頭が埋まっていない
    ([(0, 0.5, "a"), (0.5, 1.1, "b")], ["overlap"]),           # 末尾が範囲を超える
    ([(0, 0.5, "a"), (0.5, 0.5, "x"), (0.5, 1, "b")], ["bad_interval"]),
    ([(0, 0.5, "a"), (0.5, 0.502, "x"), (0.502, 1, "b")], ["short"]),
    ([(0, 0.5, "a "), (0.5, 1, "b")], ["padded"]),
])
def test_interval_defects(rows, expected):
    tg = TextGrid(0, 1, [_itier("p", rows)])
    assert _codes(check_textgrid(tg, min_duration=0.005)) == expected


def test_point_and_tier_defects():
    tg = TextGrid(0, 1, [_ptier("m", [(0.7, "b"), (0.3, "a"), (0.3, "c"), (1.5, "d")]),
                         _ptier("m", []), _itier("q", [(0, 0.8, "a")], xmax=0.8)])
    assert _codes(check_textgrid(tg, duration=1.2)) == [
        "audio_mismatch", "duplicate_tier", "unsorted", "duplicate_point", "outside", "tier_range"]


def test_spec_defects():
    tg = TextGrid(0, 1, [_itier("p", [(0, 0.5, "aa"), (0.5, 1, "")]), _ptier("w", [])])
    spec = [TierSpec("p", labels={"a"}, allow_empty=False), TierSpec("w"), TierSpec("none")]
    assert _codes(check_textgrid(tg, spec)) == [
        "unknown_label", "empty_label", "wrong_kind", "missing_tier"]


def test_alignment():
    tg = TextGrid(0, 1, [_itier("words", [(0, 0.51, "as"), (0.51, 1, "a")]),
                         _itier("phones", [(0, 0.5, "a"), (0.5, 1, "s")])])
    got = check_alignment(tg, "words", "phones")
    assert _codes(got) == ["misaligned"] and got[0].time == 0.51


# ---------------------------------------------------------------- 要約

T = np.array([0.05, 0.15, 0.25, 0.35, 0.45])
V = np.array([nan, 100.0, 120.0, nan, 200.0])


def test_summary_reports_valid_fraction():
    s = summarize_interval(T, V, 0.0, 0.4)
    assert (s.value, s.n_frames, s.n_valid, s.valid_fraction) == (110.0, 4, 2, 0.5)


def test_frame_on_boundary_belongs_to_the_later_interval():
    assert summarize_interval(T, V, 0.15, 0.25).value == 100.0
    assert summarize_interval(T, V, 0.25, 0.35).value == 120.0


def test_missing_stays_nan():
    for s in (summarize_interval(T, V, 0.30, 0.40),        # 欠損だけ
              summarize_interval(T, V, 0.50, 0.60),        # フレームが無い
              summarize_interval(T, V, 0.0, 0.4, min_valid=0.6),
              summarize_interval(T, V, 0.0, 0.1, how="mid")):
        assert np.isnan(s.value)
    assert np.isnan(summarize_interval(T, V, 0.5, 0.6).valid_fraction)


def test_mid_does_not_borrow_from_neighbours():
    assert np.isnan(summarize_interval(T, V, 0.3, 0.4, how="mid").value)
    assert summarize_interval(T, V, 0.2, 0.3, how="mid").value == 120.0


def test_interval_table():
    tg = TextGrid(0, 0.5, [_itier("p", [(0, 0.3, "a"), (0.3, 0.4, "s"), (0.4, 0.5, "")], xmax=0.5),
                           _ptier("m", [])])
    rows = interval_table(tg, "p", {"f0": (T, V)})
    assert [r["label"] for r in rows] == ["a", "s"] and [r["index"] for r in rows] == [1, 2]
    assert rows[0]["f0"] == 110.0 and np.isnan(rows[1]["f0"]) and rows[1]["f0_n"] == 1
    assert [r["label"] for r in interval_table(tg, "p", {}, labels={"s"})] == ["s"]
    with pytest.raises(ValueError, match="point tier"):
        interval_table(tg, "m", {})


# ---------------------------------------------------------------- 2人の注記


def test_compare_identical_labels():
    a = _itier("p", [(0, 0.2, ""), (0.2, 0.7, "a"), (0.7, 1, "")])
    b = _itier("p", [(0, 0.205, ""), (0.205, 0.67, "a"), (0.67, 1, "")])
    got = compare_boundaries(a, b)
    assert got.diffs_ms == pytest.approx([5, -30])
    s = got.summary(within=(10,))
    assert (s["n_a"], s["n_b"], s["n_matched"]) == (2, 2, 2)
    assert s["mean_ms"] == pytest.approx(-12.5) and s["within_10ms"] == 0.5


def test_compare_with_extra_interval():
    a = _itier("p", [(0, 0.2, "a"), (0.2, 0.6, "s"), (0.6, 1, "i")])
    b = _itier("p", [(0, 0.2, "a"), (0.2, 0.5, "s"), (0.5, 0.6, "h"), (0.6, 1, "i")])
    got = compare_boundaries(a, b)
    assert [p[0] for p in got.pairs] == ["a|s"] and (got.n_a, got.n_b) == (2, 3)


def test_compare_points_one_to_one():
    a = _ptier("m", [(0.2, "rel"), (0.5, "rel"), (0.8, "von")])
    b = _ptier("m", [(0.21, "rel"), (0.9, "rel"), (0.78, "von")])
    got = compare_points(a, b)
    assert got.diffs_ms == pytest.approx([10, -20]) and got.summary()["n_matched"] == 2
    empty = compare_points(_ptier("m", []), b).summary()
    assert empty["n_matched"] == 0 and np.isnan(empty["median_abs_ms"])
