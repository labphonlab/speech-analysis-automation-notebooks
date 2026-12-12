"""第16章の知覚実験の関数（speechpipe/perception.py）のテスト。PsychoPy は使わない。"""
import csv
import json

import numpy as np
import pandas as pd
import pytest

from speechpipe.perception import (Assignment, build_trials, check_responses, crossover,
                                   identification, read_responses, read_stimulus_list,
                                   shift_rt, write_trial_list)

N_STEPS = 7


def make_list(tmp_path, n_steps=N_STEPS, missing_file=False):
    rows = []
    for step in range(1, n_steps + 1):
        name = f"vot_{step:02d}.wav"
        if not (missing_file and step == 2):
            (tmp_path / name).write_bytes(b"RIFF")
        rows.append({"stimulus_id": f"vot_{step:02d}", "sound_file": name,
                     "continuum": "vot", "step": step, "n_steps": n_steps,
                     "level_value": -10 + 10 * (step - 1), "level_unit": "ms",
                     "measured_value": -10.2 + 10 * (step - 1), "duration_s": 0.4,
                     "onset_s": 0.05, "fs": 44100})
    path = tmp_path / "stimulus_list.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def test_read_stimulus_list(tmp_path):
    rows = read_stimulus_list(make_list(tmp_path))
    assert len(rows) == N_STEPS
    assert rows[0]["step"] == 1 and isinstance(rows[0]["step"], int)
    assert rows[0]["duration_s"] == pytest.approx(0.4)


def test_read_stimulus_list_stops_on_missing_sound(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_stimulus_list(make_list(tmp_path, missing_file=True))


def test_read_stimulus_list_stops_on_missing_column(tmp_path):
    path = tmp_path / "short.csv"
    path.write_text("stimulus_id,sound_file\na,a.wav\n", encoding="utf-8")
    with pytest.raises(ValueError, match="列が足りない"):
        read_stimulus_list(path)


def test_build_trials_is_reproducible(tmp_path):
    rows = read_stimulus_list(make_list(tmp_path))
    a = build_trials(rows, reps=4, seed=7)
    b = build_trials(rows, reps=4, seed=7)
    c = build_trials(rows, reps=4, seed=8)
    order = [r["stimulus_id"] for r in a.rows]
    assert order == [r["stimulus_id"] for r in b.rows]
    assert order != [r["stimulus_id"] for r in c.rows]
    assert len(order) == N_STEPS * 4
    assert sorted(order) == sorted([r["stimulus_id"] for r in rows] * 4)
    assert [r["trial_index"] for r in a.rows] == list(range(1, N_STEPS * 4 + 1))


def test_build_trials_limits_runs(tmp_path):
    rows = read_stimulus_list(make_list(tmp_path))
    plan = build_trials(rows, reps=6, seed=3, max_run=1)
    order = [r["stimulus_id"] for r in plan.rows]
    assert all(a != b for a, b in zip(order, order[1:]))


def test_build_trials_blocks_and_errors(tmp_path):
    rows = read_stimulus_list(make_list(tmp_path))
    plan = build_trials(rows, reps=6, seed=1, n_blocks=3)
    counts = pd.Series([r["block"] for r in plan.rows]).value_counts()
    assert sorted(counts.index) == [1, 2, 3]
    assert set(counts) == {N_STEPS * 2}
    with pytest.raises(ValueError, match="割り切れない"):
        build_trials(rows, reps=5, seed=1, n_blocks=2)
    with pytest.raises(RuntimeError):            # 刺激1種に繰り返し2回は並べられない
        build_trials(rows[:1], reps=2, seed=1, max_run=1)


def test_assignment_swap(tmp_path):
    rows = read_stimulus_list(make_list(tmp_path))
    plain = build_trials(rows, reps=1, seed=1, assignment=Assignment())
    swapped = build_trials(rows, reps=1, seed=1, assignment=Assignment(swap=True))
    assert plain.rows[0]["key_left"] == "f" and plain.rows[0]["label_left"] == "1"
    assert swapped.rows[0]["key_left"] == "j" and swapped.rows[0]["label_left"] == "2"


def test_write_trial_list_has_no_comment_rows(tmp_path):
    rows = read_stimulus_list(make_list(tmp_path))
    plan = build_trials(rows, reps=2, seed=5)
    out = tmp_path / "trial_list.csv"
    n = write_trial_list(out, plan)
    text = out.read_text(encoding="utf-8")
    assert n == N_STEPS * 2
    assert not text.startswith("#")
    assert text.splitlines()[0].startswith("trial_index,")
    meta = json.loads((tmp_path / "trial_list.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 5 and meta["n_trials"] == n and meta["max_run"] == 1


def responses(tmp_path, with_none=True):
    recs = []
    for step in range(1, N_STEPS + 1):
        for rep in range(4):
            key = "j" if step > 4 else "f"
            rt = 0.5 + 0.01 * step
            if with_none and step == 3 and rep == 0:
                key, rt = "None", ""
            recs.append({"stimulus_id": f"vot_{step:02d}", "step": step,
                         "resp.keys": key, "resp.rt": rt})
    path = tmp_path / "p01.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    return path


def test_read_responses_keeps_rows_and_marks_missing(tmp_path):
    df = read_responses(responses(tmp_path))
    assert len(df) == N_STEPS * 4
    assert int(df["key"].isna().sum()) == 1
    assert bool(np.isnan(df.loc[df["key"].isna(), "rt_s"].iloc[0]))


def test_read_responses_needs_the_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="resp.keys"):
        read_responses(path)


def test_shift_rt(tmp_path):
    df = read_responses(responses(tmp_path))
    out = shift_rt(df, onset_offset_ms=16.7, basis="measured_loopback")
    ok = out["rt_s"].notna()
    assert np.allclose(out.loc[ok, "rt_from_onset_s"], out.loc[ok, "rt_s"] - 0.0167)
    assert set(out["rt_basis"]) == {"measured_loopback"}
    with pytest.raises(ValueError):
        shift_rt(df, onset_offset_ms=16.7, basis="unknown")


def test_check_responses(tmp_path):
    rows = read_stimulus_list(make_list(tmp_path))
    plan = build_trials(rows, reps=4, seed=2)
    df = shift_rt(read_responses(responses(tmp_path)), onset_offset_ms=0.0, basis="unknown")
    codes = {i["code"] for i in check_responses(df, plan)}
    assert "no_response" in codes and "rt_basis" in codes
    assert "n_trials" not in codes and "key" not in codes
    # 数が合わない表と、許していないキーは error になる
    issues = check_responses(df.iloc[:5], plan)
    assert [i["level"] for i in issues if i["code"] == "n_trials"] == ["error"]
    bad = df.copy()
    bad.loc[0, "key"] = "k"
    assert any(i["code"] == "key" and i["level"] == "error"
               for i in check_responses(bad, plan))


def test_identification_and_crossover(tmp_path):
    df = read_responses(responses(tmp_path))
    table = identification(df)
    assert list(table["step"]) == list(range(1, N_STEPS + 1))
    assert table.loc[table["step"] == 3, "n_missing"].iloc[0] == 1
    assert table.loc[table["step"] == 3, "n_response"].iloc[0] == 3
    assert table["target"].iloc[0] == "j"
    assert table.loc[table["step"] <= 4, "p_target"].max() == 0.0
    assert table.loc[table["step"] > 4, "p_target"].min() == 1.0
    assert crossover(table) == pytest.approx(4.5)


def test_crossover_returns_nan_when_it_never_crosses():
    flat = pd.DataFrame({"step": [1, 2, 3], "p_target": [0.1, 0.2, 0.3]})
    assert np.isnan(crossover(flat))


def test_identification_needs_two_answers(tmp_path):
    df = read_responses(responses(tmp_path, with_none=False))
    df.loc[:, "key"] = "f"
    with pytest.raises(ValueError, match="2種類ではない"):
        identification(df)


def test_build_trials_handles_many_repetitions(tmp_path):
    """刺激の種類が少なく繰り返しが多い設計でも並びが作れる（7種×60回）。"""
    rows = read_stimulus_list(make_list(tmp_path))
    plan = build_trials(rows, reps=60, seed=4, max_run=1)
    order = [r["stimulus_id"] for r in plan.rows]
    assert len(order) == N_STEPS * 60
    assert all(a != b for a, b in zip(order, order[1:]))
    counts = pd.Series(order).value_counts()
    assert set(counts) == {60}


def test_build_trials_allows_runs_up_to_max_run(tmp_path):
    rows = read_stimulus_list(make_list(tmp_path))
    order = [r["stimulus_id"] for r in build_trials(rows, reps=10, seed=6, max_run=2).rows]
    run, longest = 1, 1
    for a, b in zip(order, order[1:]):
        run = run + 1 if a == b else 1
        longest = max(longest, run)
    assert longest <= 2
