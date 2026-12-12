"""第14章の操作と確認のテスト。正解の分かる合成音だけを使う。"""
import numpy as np
import pytest

from speechpipe import edit
from speechpipe.manipulate import (DurationChange, F0Change, apply_gain_curve, continuum,
                                   expected_duration, manipulate_file, output_time, reference_at,
                                   resynthesize, scale_formants, shift_formant, source_time,
                                   verify)
from speechpipe.measure import find_praat
from speechpipe.synth import f0_test_signal, static_vowel, stop_vowel

MALE_A = ((687, 80), (1283, 90), (2600, 120), (3600, 150), (4500, 200))


@pytest.fixture(scope="module")
def steady():
    return f0_test_signal("steady150")


def truth(sig):
    t = np.arange(0.0005, sig.duration, 0.001)
    return t, sig.true_f0_at(t)


def test_f0change_apply_keeps_nan():
    f0 = np.array([100.0, np.nan])
    assert F0Change("multiply", 1.5).apply(f0)[0] == pytest.approx(150)
    assert F0Change("shift_st", 12).apply(f0)[0] == pytest.approx(200)
    assert F0Change("shift_hz", -20).apply(f0)[0] == pytest.approx(80)
    for kind, value in (("multiply", 2), ("flat", 120)):
        assert np.isnan(F0Change(kind, value).apply(f0)[1])
    with pytest.raises(ValueError):
        F0Change("double", 2)


def test_duration_map_round_trip():
    op = DurationChange(2.0, 0.2, 0.7)
    assert expected_duration(1.0, op) == pytest.approx(1.5)
    assert source_time([0.1, 0.7, 1.3], 1.0, op) == pytest.approx([0.1, 0.45, 0.8])
    assert output_time([0.1, 0.45, 0.8], 1.0, op) == pytest.approx([0.1, 0.7, 1.3])
    values = [v for _, v in op.points(1.0)]
    assert values == [1.0, 2.0, 2.0, 1.0]
    with pytest.raises(ValueError):
        DurationChange(2.0, 0.7, 0.2).points(1.0)


def test_reference_does_not_bridge_unvoiced():
    t = np.array([0.00, 0.01, 0.02, 0.03])
    f = np.array([100.0, 110.0, np.nan, 130.0])
    got = reference_at(t, f, [0.005, 0.0125, 0.019, 0.5])
    assert got[0] == pytest.approx(105)
    assert got[1] == pytest.approx(110)          # 近いほうの有声フレーム
    assert np.isnan(got[2]) and np.isnan(got[3])


@pytest.mark.parametrize("op", [{"f0": F0Change("multiply", 1.25)},
                                {"f0": F0Change("flat", 180)},
                                {"duration": DurationChange(1.5, 0.2, 0.7)}])
def test_operation_reaches_target(steady, op):
    res = resynthesize(steady.samples, steady.fs, **op)
    chk = verify(res.samples, res.fs, steady.duration, truth(steady), **op)
    assert chk.status == "pass", chk.reasons
    assert abs(chk.duration_error_ms) < 1


def test_guard_refuses_silent_failures(steady):
    x, fs = steady.samples, steady.fs
    with pytest.raises(ValueError, match="F0 の点が無い"):
        resynthesize(x, fs, f0=F0Change("multiply", 1.2), pitch_floor=160)
    with pytest.raises(ValueError, match="下回る"):
        resynthesize(x, fs, f0=F0Change("multiply", 0.3))
    with pytest.raises(ValueError, match="3倍"):
        resynthesize(x, fs, duration=DurationChange(3.5))


def test_check_against_truth_catches_wrong_ceiling(steady):
    """上限が低いと半分の高さが取り出され、1.2 倍は 90 Hz になる。"""
    op = F0Change("multiply", 1.2)
    res = resynthesize(steady.samples, steady.fs, f0=op, pitch_ceiling=130)
    chk = verify(res.samples, res.fs, steady.duration, truth(steady), op)
    assert chk.status == "fail"
    assert chk.measured_hz == pytest.approx(90, abs=1)


def test_seed_makes_duration_change_reproducible(steady):
    op = DurationChange(1.5)
    a, b = (resynthesize(steady.samples, steady.fs, duration=op, seed=1).samples
            for _ in range(2))
    assert np.array_equal(a, b)
    c, d = (resynthesize(steady.samples, steady.fs, duration=op, seed=None).samples
            for _ in range(2))
    assert not np.array_equal(c, d)


def test_stretching_a_burst_copies_it():
    sig, t = stop_vowel(60)
    i = int(t["release"] * sig.fs)
    burst = sig.samples[i:i + 48]

    def copies(y):
        c = np.correlate(y, burst, "valid")
        e = np.convolve(y ** 2, np.ones(48), "valid") * np.sum(burst ** 2)
        hits = np.flatnonzero((c / np.sqrt(np.maximum(e, 1e-12)) > 0.8)
                              & (c > 0.15 * np.sum(burst ** 2)))
        return int(np.sum(np.diff(hits, prepend=-1000) > 24))

    whole = resynthesize(sig.samples, sig.fs, duration=DurationChange(3.0)).samples
    vowel = DurationChange(2.0, t["voicing"] + 0.02, t["voicing"] + 0.22)
    part = resynthesize(sig.samples, sig.fs, duration=vowel).samples
    assert copies(sig.samples) == 1
    assert copies(whole) >= 3
    assert copies(part) == 1


def test_manipulate_file_writes_ledger_row(tmp_path):
    f0 = np.linspace(140, 120, 9600)
    from speechpipe.synth import vowel_like
    edit.write_wav16(tmp_path / "orig.wav", 0.5 * vowel_like(f0, 16000), 16000)
    prior = edit.process_file(tmp_path / "orig.wav", tmp_path / "base.wav", level=("rms", -23.0))
    before = edit.sha256_of(tmp_path / "base.wav")
    ref = ((np.arange(f0.size) + 0.5) / 16000, f0)
    row = manipulate_file(tmp_path / "base.wav", tmp_path / "up.wav",
                          f0=F0Change("shift_st", 2.0), reference=ref, prior=prior)
    assert row["status"] == "pass", row["reasons"]
    assert row["source_sha256"] == prior["output_sha256"] == before
    assert edit.sha256_of(tmp_path / "base.wav") == before
    assert '"level"' in row["steps"] and '"psola"' in row["steps"]
    levelled = manipulate_file(tmp_path / "base.wav", tmp_path / "down.wav",
                               f0=F0Change("shift_st", -4.0), reference=ref, level=("rms", -23.0))
    assert levelled["rms_dbfs"] == pytest.approx(-23.0, abs=0.01)
    refused = manipulate_file(tmp_path / "base.wav", tmp_path / "low.wav",
                              f0=F0Change("multiply", 0.2))
    assert refused["status"] == "error" and "下回る" in refused["reasons"]
    assert not (tmp_path / "low.wav").exists()
    with pytest.raises(FileExistsError):
        manipulate_file(tmp_path / "base.wav", tmp_path / "up.wav",
                        f0=F0Change("shift_st", 2.0))
    with pytest.raises(ValueError, match="中身が違う"):
        manipulate_file(tmp_path / "orig.wav", tmp_path / "x.wav", prior=prior)


def test_formant_operations():
    v = static_vowel(MALE_A, f0=120, dur=0.6).samples
    same = scale_formants(v, 16000, 1.0)                 # 比 1 でも両端は変わる
    assert np.allclose(same[800:-800], v[800:-800], atol=1e-3)
    assert not np.allclose(same[:800], v[:800], atol=1e-3)
    assert scale_formants(v, 16000, 1.2).size == v.size
    y, fs = shift_formant(v, 16000, 2, 200)
    assert fs == 10000 and y.size == pytest.approx(v.size * 10 / 16, abs=1)


def test_gain_curve_and_continuum():
    x = np.full(100, 0.1)
    y = apply_gain_curve(x, 100, [(0.0, -6.0), (1.0, -6.0)])
    assert y == pytest.approx(0.1 * 10 ** (-6 / 20))
    assert continuum(-2, 2, 5) == pytest.approx([-2, -1, 0, 1, 2])
    assert continuum(100, 400, 3, "log") == pytest.approx([100, 200, 400])
    with pytest.raises(ValueError):
        continuum(0, 1, 1)


@pytest.mark.skipif(find_praat() is None, reason="Praat 本体が無い")
def test_praat_cli_gives_the_same_samples(steady):
    op = F0Change("flat", 180)
    a = resynthesize(steady.samples, steady.fs, f0=op)
    b = resynthesize(steady.samples, steady.fs, f0=op, backend="praat_cli")
    assert a.samples.size == b.samples.size
    assert np.abs(a.samples - b.samples).max() < 1e-9
