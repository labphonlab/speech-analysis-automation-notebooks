"""第12章の品質管理の関数（speechpipe/qc.py）のテスト。"""
import numpy as np
import pandas as pd
import pytest

from speechpipe.qc import (agreement, apply_decisions, f0_jumps, flag_outliers, measure_status,
                           missing_summary, robust_z, sample_for_review, smooth_runs,
                           voiced_runs, weighted_rate)

nan = np.nan


def table():
    return pd.DataFrame({
        "token": [f"t{i}" for i in range(12)],
        "file": [f"t{i}.wav" for i in range(12)],
        "speaker": ["a"] * 9 + ["b"] * 3,
        "vowel": ["i"] * 12,
        "f2_hz": [2000, 2010, 1990, 2020, 1980, 2005, 1995, 1100, nan, 2200, 2210, 2190],
        "status": ["ok"] * 8 + ["no_value"] + ["ok"] * 3,
    })


def test_measure_status():
    assert measure_status(0, 0) == "no_frames"
    assert measure_status(10, 0) == "no_value"
    assert measure_status(10, 4, 0.5) == "low_valid"
    assert measure_status(10, 5, 0.5) == "ok"


def test_missing_summary_counts_nan_and_reasons():
    s = missing_summary(table(), "f2_hz", "speaker", status="status")
    assert s.loc["a", "n"] == 9 and s.loc["a", "n_missing"] == 1
    assert s.loc["a", "no_value"] == 1
    assert s.loc["b", "n_missing"] == 0 and s.loc["b", "no_value"] == 0


def test_runs_and_smoothing_do_not_cross_nan():
    v = [100.0, 100, 100, nan, nan, 200, 200, 200]
    assert voiced_runs(v) == [slice(0, 3), slice(5, 8)]
    s = smooth_runs(v, 5)
    assert np.isnan(s[[3, 4]]).all()                  # 欠測は埋めない
    assert np.allclose(s[:3], 100) and np.allclose(s[5:], 200)   # 隣の区間の値が混ざらない
    with pytest.raises(ValueError):
        smooth_runs(v, 4)


def test_jumps_are_only_within_a_run():
    assert f0_jumps([100.0, 100, nan, 200, 200]).size == 0
    assert list(f0_jumps([100.0, 100, 200, 200])) == [2]


def test_robust_z_keeps_nan_and_refuses_small_cells():
    z = robust_z([1.0, 2, 3, 4, 100, nan])
    assert np.isnan(z[-1]) and z[4] > 3.5 and z[2] == 0
    assert np.isnan(robust_z([1.0, 2, 100])).all()    # 値が少ない
    assert np.isnan(robust_z([5.0] * 6)).all()        # MAD が 0


def test_flag_outliers_flags_without_changing_values():
    df = table()
    out = flag_outliers(df, "f2_hz")
    assert out.f2_hz.equals(df.f2_hz) and len(out) == len(df)
    assert out.f2_hz_check[7] == "flag"
    assert out.f2_hz_check[8] == "missing"
    assert (out.f2_hz_check[9:] == "not_checked").all()   # b は3例しかない
    assert (out.f2_hz_check[:7] == "pass").all()


def test_decisions_keep_the_original_and_need_a_reason():
    df = table()
    d = pd.DataFrame([
        {"token": "t7", "action": "correct", "column": "f2_hz", "new_value": 2000,
         "reason": "画面で読んだ", "reviewer": "A"},
        {"token": "t8", "action": "exclude", "reason": "切り出しの誤り", "reviewer": "A"}])
    out = apply_decisions(df, d, "f2_hz")
    assert out.f2_hz[7] == 1100 and out.f2_hz_final[7] == 2000
    assert not out.use[8] and out.use.sum() == 11 and len(out) == 12
    for bad in ({"reason": ""}, {"reviewer": nan}, {"token": "zz"}, {"action": "delete"}):
        row = {"token": "t0", "action": "keep", "reason": "r", "reviewer": "A"} | bad
        with pytest.raises(ValueError):
            apply_decisions(df, pd.DataFrame([row]), "f2_hz")


def test_sample_hides_values_and_takes_all_of_small_cells():
    df = table()
    sheet = sample_for_review(df, n=5, seed=0)
    assert "f2_hz" not in sheet.columns
    assert (sheet.speaker == "a").sum() == 5 and (sheet.speaker == "b").sum() == 3
    assert sheet.equals(sample_for_review(df, n=5, seed=0))


def test_weighted_rate_uses_cell_sizes():
    df = table()
    sheet = sample_for_review(df, n=3, seed=0)
    err = sheet.speaker == "b"                        # b は全部誤り、a は誤りなし
    assert weighted_rate(df, sheet, err) == pytest.approx(3 / 12)
    with pytest.raises(ValueError):
        weighted_rate(df, sheet[sheet.speaker == "a"], err[sheet.speaker == "a"])


def test_agreement_separates_presence_and_difference():
    a = [100.0, 100, nan, 100, nan]
    b = [100.0, 200, 100, nan, nan]
    r = agreement(a, b, unit="semitone", gross=1.0)
    assert (r["both"], r["only_a"], r["only_b"], r["neither"]) == (2, 1, 1, 1)
    assert r["max_abs"] == pytest.approx(12.0) and r["n_gross"] == 1
    assert r["mean_diff"] == pytest.approx(6.0)


# ---- 査読 13: 行キーでの照合と、層化標本の分母・上限 ----

from speechpipe.qc import paired, review_cells, zero_error_upper_bound   # noqa: E402


def test_paired_matches_by_key_not_by_position():
    a = pd.DataFrame({"token": ["x", "y", "z"], "f0": [100.0, 120, 140]})
    b = pd.DataFrame({"token": ["z", "x", "y"], "f0": [141.0, 101, 121]})     # 行順が違う
    l, r = paired(a, b, "token")
    assert list(r.index) == ["x", "y", "z"]
    assert agreement(l.f0, r.f0)["max_abs"] == pytest.approx(1.0)
    # 位置で比べると別のトークンを対応づけ、差が大きく見える
    assert agreement(a.f0, b.f0)["max_abs"] > 20


def test_agreement_refuses_series_with_different_keys():
    a = pd.Series([1.0, 2, 3], index=["x", "y", "z"])
    b = pd.Series([1.0, 2, 3], index=["z", "x", "y"])
    with pytest.raises(ValueError):
        agreement(a, b)


def test_paired_detects_duplicates_and_missing_rows():
    a = pd.DataFrame({"token": ["x", "y", "z"], "v": [1, 2, 3]})
    with pytest.raises(ValueError, match="duplicated"):
        paired(a, pd.DataFrame({"token": ["x", "x", "y"], "v": [1, 2, 3]}))
    with pytest.raises(ValueError, match="keys differ"):
        paired(a, pd.DataFrame({"token": ["x", "y"], "v": [1, 2]}))
    with pytest.raises(ValueError, match="keys differ"):
        paired(a, pd.DataFrame({"token": ["x", "y", "w"], "v": [1, 2, 3]}))


def test_agreement_does_not_change_when_rows_are_shuffled():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"token": [f"t{i}" for i in range(30)], "f0": rng.uniform(80, 200, 30)})
    b = a.assign(f0=a.f0 * rng.uniform(0.98, 1.02, 30))
    base = agreement(*[t.f0 for t in paired(a, b)], unit="semitone")
    shuffled = agreement(*[t.f0 for t in paired(a, b.sample(frac=1, random_state=3))], unit="semitone")
    assert base == shuffled


def test_paired_with_composite_key():
    a = pd.DataFrame({"file": ["a", "a", "b"], "item": [1, 2, 1], "v": [1.0, 2, 3]})
    b = a.iloc[::-1].reset_index(drop=True)
    l, r = paired(a, b, ["file", "item"])
    assert (l.v.to_numpy() == r.v.to_numpy()).all()


def test_review_cells_reports_denominators_and_weights():
    df = table()
    sheet = sample_for_review(df, n=3, seed=0)
    cells = review_cells(df, sheet, sheet.speaker == "b")
    assert cells.set_index("speaker").N.to_dict() == {"a": 9, "b": 3}
    assert cells.set_index("speaker").n.to_dict() == {"a": 3, "b": 3}
    assert cells.weight.sum() == pytest.approx(1.0)
    assert (cells.weight * cells.rate).sum() == pytest.approx(weighted_rate(df, sheet, sheet.speaker == "b"))


def test_zero_error_bound_equals_srs_only_when_allocation_is_proportional():
    srs = 1 - 0.05 ** (1 / 60)
    assert zero_error_upper_bound([16] * 20, 3) == pytest.approx(srs)       # 同じ大きさ・同じ数
    # 層の大きさが違うのに同じ数ずつ抜くと、大きな層の誤りが見つかりにくい。上限は SRS より大きい
    assert zero_error_upper_bound([100, 10, 10, 10, 10], 3) > 2 * (1 - 0.05 ** (1 / 15))
    with pytest.raises(ValueError):
        zero_error_upper_bound([10, 0], 3)
