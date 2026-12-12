"""measure_f0 の検証。既知 F0 の合成音で、使えるエンジンごとに確かめる。"""
import numpy as np
import pytest

from speechpipe.measure import BackendUnavailable, available_backends, measure_f0
from speechpipe.synth import f0_test_signal, write_wav

BACKENDS = available_backends()


@pytest.fixture(scope="module")
def steady(tmp_path_factory):
    sig = f0_test_signal("steady150")
    p = tmp_path_factory.mktemp("f0") / "steady150.wav"
    write_wav(p, sig)
    return p, sig


CASES = [("parselmouth", "raw_ac"), ("parselmouth", "raw_cc"),
         ("praat_cli", "raw_ac"), ("praat_cli", "raw_cc"), ("praat_cli", "filtered_ac")]


@pytest.mark.parametrize("backend,method", CASES)
def test_steady_150(steady, backend, method):
    if backend not in BACKENDS:
        pytest.skip(f"{backend} not available")
    path, sig = steady
    tr = measure_f0(path, backend=backend, method=method, time_step=0.01)
    assert np.all(np.isnan(tr.f0) | (tr.f0 > 0)), "無声は NaN で表し、0 を F0 として返さない"
    truth = sig.true_f0_at(tr.times)
    both = tr.voiced & ~np.isnan(truth)
    assert both.sum() > 50
    assert np.nanmedian(np.abs(tr.f0[both] - truth[both])) < 1.0
    # 無音の先頭 0.15 s は無声と判定される
    assert not tr.voiced[tr.times < 0.15].any()
    assert tr.provenance["backend"] == backend and tr.provenance["method"] == method
    assert "Praat" in tr.provenance["engine"]


def test_filtered_ac_unavailable_in_parselmouth_047(steady):
    if "parselmouth" not in BACKENDS:
        pytest.skip()
    import parselmouth
    if not parselmouth.PRAAT_VERSION.startswith("6.1"):
        pytest.skip("newer embedded Praat")
    with pytest.raises(BackendUnavailable):
        measure_f0(steady[0], backend="parselmouth", method="filtered_ac")


def test_frame_times_are_praat_coordinates(steady):
    """M2: 時刻は Praat の時間座標（フレーム中心）を使い、linspace で作り直さない。"""
    if "parselmouth" not in BACKENDS:
        pytest.skip()
    import parselmouth
    snd = parselmouth.Sound(str(steady[0]))
    xs = snd.xs()
    assert xs[0] == pytest.approx(0.5 / snd.sampling_frequency)       # 最初のサンプルの中心
    lin = np.linspace(0, snd.duration, snd.n_samples)
    assert np.max(np.abs(lin - xs)) > 0.4 / snd.sampling_frequency   # linspace とはずれる
    tr = measure_f0(steady[0], backend="parselmouth", time_step=0.01)
    assert np.allclose(np.diff(tr.times), 0.01)


def test_cli_and_parselmouth_frames_align(steady):
    """同じ time_step なら、2つのエンジンのフレーム時刻は一致する（比較の前提）。"""
    if not {"parselmouth", "praat_cli"} <= set(BACKENDS):
        pytest.skip()
    a = measure_f0(steady[0], backend="parselmouth", method="raw_ac", time_step=0.01)
    b = measure_f0(steady[0], backend="praat_cli", method="raw_ac", time_step=0.01)
    assert a.times.size == b.times.size
    assert np.allclose(a.times, b.times, atol=1e-6)


@pytest.mark.parametrize("method, name", [("raw_ac", "f0_max"), ("raw_ac", "attenuation_at_top")])
def test_unknown_parameter_is_rejected(steady, method, name):
    """その方法が使わない引数名は TypeError（黙って受け取ると、来歴に使っていない値が残る）。"""
    with pytest.raises(TypeError, match=name):
        measure_f0(steady[0], method=method, **{name: 100})


def test_known_override_is_used(steady):
    tr = measure_f0(steady[0], max_candidates=4)
    assert tr.provenance["param.max_candidates"] == 4
