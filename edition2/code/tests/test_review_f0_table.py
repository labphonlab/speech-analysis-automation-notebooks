"""第18章の受け入れテストと性質のテスト（対象は experiments/review_f0_table.py）。

期待値は、合成音を作った条件と仕様から決める。対象のコードの出力は使わない。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import review_f0_table as rt  # noqa: E402

from speechpipe.synth import FS, Signal, f0_test_signal, vowel_like, write_wav  # noqa: E402
from speechpipe.textgrid import Interval, TextGrid, Tier, write_textgrid  # noqa: E402

# f0_test_signal の有声区間は 0.20–0.70 s と 0.85–1.35 s
INTERVALS = {
    "a_steady": [(0.12, 0.24, "edge"), (0.30, 0.40, "v"), (0.72, 0.83, "fric")],
    "c_glide": [(0.30, 0.40, "g1"), (0.90, 1.30, "g2")],
}
KIND = {"a_steady": "steady150", "c_glide": "glide"}


def put(folder, stem, sig, intervals, lead=0.0):
    """WAV と TextGrid を1組書く。lead 秒の無音を前に足すと、区間も同じだけ後ろにずらす。"""
    pad = np.zeros(int(round(lead * sig.fs)))
    x = np.concatenate([pad, sig.samples])
    write_wav(folder / f"{stem}.wav", Signal(x, sig.fs, np.full(x.size, np.nan)))
    items, t, end = [], 0.0, x.size / sig.fs
    for a, b, label in intervals:
        a, b = round(a + lead, 6), round(b + lead, 6)
        if a > t:
            items.append(Interval(t, a, ""))
        items.append(Interval(a, b, label))
        t = b
    items.append(Interval(t, end, ""))
    write_textgrid(folder / f"{stem}.TextGrid",
                   TextGrid(0, end, [Tier("vowel", "IntervalTier", 0, end, items)]))


def make_folder(folder, lead=0.0, gain=1.0):
    for stem, intervals in INTERVALS.items():
        sig = f0_test_signal(KIND[stem])
        sig.samples = sig.samples * gain
        put(folder, stem, sig, intervals, lead)
    return folder


def by_label(rows):
    return {r["label"]: r for r in rows if r["label"]}


def values(rows):
    return {(r["file"], r["label"]): (r["status"], r["n_voiced"],
            None if np.isnan(r["f0_median_hz"]) else round(r["f0_median_hz"], 2)) for r in rows}


# ---------------------------------------------------------------- 受け入れテスト

def test_steady_value(tmp_path):
    row = by_label(rt.f0_table(make_folder(tmp_path))[0])["v"]
    assert row["status"] == "ok"
    assert abs(row["f0_median_hz"] - 150.0) < 1.0


def test_glide_follows_truth(tmp_path):
    """F0 が動く区間では、時刻がずれると値がずれる。"""
    got = by_label(rt.f0_table(make_folder(tmp_path))[0])
    sig = f0_test_signal("glide")
    for a, b, label in INTERVALS["c_glide"]:
        truth = np.median(sig.true_f0_at(np.arange(a, b, 0.001)))
        assert abs(got[label]["f0_median_hz"] - truth) < 1.0, label


def test_unvoiced_interval_has_no_value(tmp_path):
    row = by_label(rt.f0_table(make_folder(tmp_path))[0])["fric"]
    assert np.isnan(row["f0_median_hz"])
    assert row["n_voiced"] == 0 and row["status"] == "有声フレームが無い"


def test_mostly_unvoiced_interval_is_not_reported(tmp_path):
    """0.12–0.24 s のうち有声は 0.20 s からの 1/3。下限 0.5 に届かない。"""
    row = by_label(rt.f0_table(make_folder(tmp_path))[0])["edge"]
    assert np.isnan(row["f0_median_hz"]) and row["status"] == "有声の割合が下限未満"


def test_ceiling_is_applied(tmp_path):
    """上限より高い 400 Hz の音で、指定した上限が実際に使われたかを見る。"""
    x = np.concatenate([np.zeros(1600), 0.5 * vowel_like(np.full(8000, 400.0)), np.zeros(1600)])
    put(tmp_path, "high", Signal(x, FS, np.full(x.size, np.nan)), [(0.2, 0.5, "h")])
    row = by_label(rt.f0_table(tmp_path, pitch_ceiling=300.0)[0])["h"]
    assert not row["f0_median_hz"] > 300.0


def test_missing_textgrid_keeps_a_row(tmp_path):
    make_folder(tmp_path)
    write_wav(tmp_path / "b_extra.wav", f0_test_signal("steady220"))
    rows = rt.f0_table(tmp_path)[0]
    extra = [r for r in rows if r["file"] == "b_extra"]
    assert len(extra) == 1 and extra[0]["status"] == "TextGrid が無い"


def test_unreadable_wav_keeps_a_row(tmp_path):
    make_folder(tmp_path)
    (tmp_path / "a_steady.wav").write_text("not audio", encoding="utf-8")
    rows = rt.f0_table(tmp_path)[0]
    assert [r["status"] for r in rows if r["file"] == "a_steady"] == ["読めない: PraatError"]
    assert by_label(rows)["g2"]["status"] == "ok"


def test_unknown_setting_is_rejected(tmp_path):
    with pytest.raises(TypeError):
        rt.f0_table(make_folder(tmp_path), pitch_celing=300.0)


# ---------------------------------------------------------------- 性質のテスト（正解を使わない）

def test_half_amplitude_gives_same_table(tmp_path):
    for name in ("full", "half"):
        (tmp_path / name).mkdir()
    a = rt.f0_table(make_folder(tmp_path / "full"))[0]
    b = rt.f0_table(make_folder(tmp_path / "half", gain=0.5))[0]
    assert values(a) == values(b)


def test_extra_file_does_not_change_other_rows(tmp_path):
    before = values(rt.f0_table(make_folder(tmp_path))[0])
    write_wav(tmp_path / "b_extra.wav", f0_test_signal("steady220"))
    after = values(rt.f0_table(tmp_path)[0])
    assert {k: after.get(k) for k in before} == before


def test_leading_silence_keeps_values(tmp_path):
    """前に無音を足しても値は保たれる。ただし完全には一致しない。

    Praat はフレームの列を音の長さの中央に置くので、長さが変わるとフレームの位置が
    最大で刻みの半分（5 ms）ずれる。上昇調の傾きは約 180 Hz/s なので、1 Hz まで許す。
    """
    for name in ("plain", "padded"):
        (tmp_path / name).mkdir()
    a = values(rt.f0_table(make_folder(tmp_path / "plain"))[0])
    b = values(rt.f0_table(make_folder(tmp_path / "padded", lead=0.5))[0])
    assert a.keys() == b.keys()
    for key, (status, n_voiced, f0) in a.items():
        assert b[key][:2] == (status, n_voiced), key
        assert b[key][2] == (None if f0 is None else pytest.approx(f0, abs=1.0)), key
