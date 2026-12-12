"""強度・CPP・HNR・jitter・shimmer の検証。正解の分かる合成音で確かめる。"""
import numpy as np
import pytest

from speechpipe.measure import available_backends, measure_cpp, measure_intensity
from speechpipe.synth import Signal, write_wav
from speechpipe.voice import MEASURES, connect, local_perturbation, measure_voice, perturbed_vowel

BACKENDS = available_backends()
pytestmark = pytest.mark.skipif("parselmouth" not in BACKENDS, reason="parselmouth not available")


def wav(tmp_path, name, sig):
    p = tmp_path / f"{name}.wav"
    write_wav(p, sig)
    return p


def silence(dur=0.5, fs=16000):
    n = int(dur * fs)
    return Signal(np.zeros(n), fs, np.full(n, np.nan))


# ---------------------------------------------------------------- 合成音の正解

def test_truth_is_computed_from_the_realized_periods():
    sig = perturbed_vowel(jitter=0.01, shimmer=0.05, seed=3)
    times = sig.meta["pulse_times"]
    assert sig.meta["jitter_local"] == pytest.approx(local_perturbation(np.diff(times)))
    assert sig.meta["shimmer_local"] == pytest.approx(local_perturbation(sig.meta["amplitudes"]))
    assert 0.008 < sig.meta["jitter_local"] < 0.015
    flat = perturbed_vowel()
    assert flat.meta["jitter_local"] < 1e-9 and flat.meta["shimmer_local"] == 0


# ---------------------------------------------------------------- 声質

def test_clean_vowel_has_almost_no_perturbation(tmp_path):
    v = measure_voice(wav(tmp_path, "clean", perturbed_vowel(seed=1)))
    assert v.jitter_local < 0.0005 and v.shimmer_local < 0.001
    assert v.hnr_db > 40
    assert v.n_periods > 100


@pytest.mark.parametrize("key,truth,kw", [
    ("jitter_local", "jitter_local", {"jitter": 0.01}),
    ("shimmer_local", "shimmer_local", {"shimmer": 0.05}),
])
def test_perturbation_is_recovered(tmp_path, key, truth, kw):
    sig = perturbed_vowel(seed=1, **kw)
    v = measure_voice(wav(tmp_path, key, sig))
    assert 0.6 * sig.meta[truth] < getattr(v, key) < 1.3 * sig.meta[truth]


def test_hnr_follows_added_noise(tmp_path):
    got = [measure_voice(wav(tmp_path, f"n{h}", perturbed_vowel(hnr_db=h, seed=1))).hnr_db
           for h in (30, 20, 10)]
    assert got == pytest.approx([30, 20, 10], abs=1.5)


def test_hnr_and_shimmer_also_react_to_jitter(tmp_path):
    """指標は原因を言い当てない。周期の揺れだけでも HNR が下がり shimmer が出る。"""
    clean = measure_voice(wav(tmp_path, "c", perturbed_vowel(seed=1)))
    jit = measure_voice(wav(tmp_path, "j", perturbed_vowel(jitter=0.01, seed=1)))
    assert jit.hnr_db < clean.hnr_db - 20
    assert jit.shimmer_local > 0.01


def test_unmeasurable_is_nan_not_zero(tmp_path):
    v = measure_voice(wav(tmp_path, "silence", silence()))
    assert v.n_periods == 0
    for key in MEASURES:
        assert np.isnan(getattr(v, key)), key


def test_row_is_one_flat_record(tmp_path):
    row = measure_voice(wav(tmp_path, "r", perturbed_vowel(seed=1)), 0.2, 0.8).row()
    assert row["tmin"] == 0.2 and row["tmax"] == 0.8
    assert row["param.pitch_floor"] == 75.0 and row["param.max_period_factor"] == 1.3
    assert "Praat" in row["engine"] and set(MEASURES) <= set(row)


@pytest.mark.skipif("praat_cli" not in BACKENDS, reason="Praat not available")
def test_voice_backends_agree(tmp_path):
    p = wav(tmp_path, "b", perturbed_vowel(jitter=0.005, shimmer=0.03, hnr_db=25, seed=1))
    a, b = measure_voice(p, 0.1, 0.9), measure_voice(p, 0.1, 0.9, backend="praat_cli")
    for key in MEASURES:
        assert getattr(a, key) == pytest.approx(getattr(b, key), rel=0.01), key
    assert a.n_periods == b.n_periods


# ---------------------------------------------------------------- 強度

def test_gain_shifts_intensity_only(tmp_path):
    a = measure_intensity(wav(tmp_path, "a", perturbed_vowel(rms=0.05, seed=1))).mean(0.2, 0.8)
    b = measure_intensity(wav(tmp_path, "b", perturbed_vowel(rms=0.005, seed=1))).mean(0.2, 0.8)
    assert a - b == pytest.approx(20.0, abs=0.05)


def test_db_offset_is_added_and_recorded(tmp_path):
    p = wav(tmp_path, "o", perturbed_vowel(seed=1))
    plain, cal = measure_intensity(p), measure_intensity(p, db_offset=12.5)
    assert cal.mean() == pytest.approx(plain.mean() + 12.5)
    assert cal.provenance["param.db_offset"] == 12.5


def test_zero_energy_frames_are_nan_and_count_as_zero_power(tmp_path):
    sig, spans = connect([perturbed_vowel(dur=0.3, seed=1)], gap_s=0.3)
    tr = measure_intensity(wav(tmp_path, "z", sig))
    assert np.isnan(tr.db).any() and np.nanmin(tr.db) > -250
    assert tr.mean() < tr.mean(*spans[0]) - 3        # 無音はパワー 0 として平均を下げる
    quiet = measure_intensity(wav(tmp_path, "s", silence()))
    assert np.isnan(quiet.mean()) and np.isnan(quiet.mean(average="dB"))


def test_db_average_is_pulled_down_by_weak_stretches(tmp_path):
    sig, _ = connect([perturbed_vowel(dur=0.3, seed=1)], gap_s=0.3)
    noise = 0.0002 * np.random.default_rng(0).standard_normal(sig.samples.size)
    sig = Signal(sig.samples + noise, sig.fs, sig.f0_true)
    tr = measure_intensity(wav(tmp_path, "n", sig))
    assert tr.mean(average="dB") < tr.mean(average="energy") - 5


# ---------------------------------------------------------------- CPP

def test_smoothing_lowers_cpp_and_is_recorded(tmp_path):
    p = wav(tmp_path, "c", perturbed_vowel(hnr_db=25, seed=1))
    smooth = measure_cpp(p)
    raw = measure_cpp(p, time_window=0.0, quefrency_window=0.0)
    assert smooth.value < raw.value
    assert smooth.provenance["param.time_window"] == 0.01
    assert raw.provenance["param.time_window"] == 0.0


def test_cpp_follows_added_noise(tmp_path):
    got = [measure_cpp(wav(tmp_path, f"n{h}", perturbed_vowel(hnr_db=h, seed=1))).value
           for h in (30, 20, 10)]
    assert got[0] > got[1] > got[2]


def test_cpp_is_nan_for_intervals_shorter_than_the_window(tmp_path):
    p = wav(tmp_path, "s", perturbed_vowel(seed=1))
    short = measure_cpp(p, 0.2, 0.27)
    assert np.isnan(short.value) and short.provenance["duration_s"] == pytest.approx(0.07)
    assert np.isfinite(measure_cpp(p, 0.2, 0.35).value)
    with pytest.raises(ValueError):
        measure_cpp(p, tmin=0.2)


@pytest.mark.skipif("praat_cli" not in BACKENDS, reason="Praat not available")
def test_cpp_praat_cli(tmp_path):
    """版が違うと CPPS は同じにならない。値の近さではなく、両方が測れることを見る。"""
    p = wav(tmp_path, "v", perturbed_vowel(hnr_db=25, seed=1))
    a, b = measure_cpp(p), measure_cpp(p, backend="praat_cli")
    assert np.isfinite(a.value) and np.isfinite(b.value)
    assert abs(a.value - b.value) < 5
    assert np.isnan(measure_cpp(p, 0.2, 0.27, backend="praat_cli").value)
    assert a.provenance["engine"] != b.provenance["engine"]
