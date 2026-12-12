"""スペクトルモーメントと傾斜の検証（正解の分かる信号で）。"""
import numpy as np
import pytest

from speechpipe.measure import find_praat
from speechpipe.spectral import (measure_spectrum_shape, s_like_psd, shaped_noise,
                                 spectral_moments, spectral_tilt, true_moments, two_tones)
from speechpipe.synth import write_wav

FS = 44100
# 3000 Hz と 7000 Hz、振幅の比 2:1（パワーの比 4:1）。手計算の値
TWO_TONE = (3800.0, 1600.0, 1.5, 0.25)
BACKENDS = ["numpy", "parselmouth"] + (["praat_cli"] if find_praat() else [])


def values(r):
    return r.cog_hz, r.sd_hz, r.skew, r.kurtosis


@pytest.fixture(scope="module")
def two_tone_wav(tmp_path_factory):
    path = tmp_path_factory.mktemp("spectral") / "two.wav"
    write_wav(path, two_tones(dur=0.04, fs=FS))
    return path


@pytest.fixture(scope="module")
def s_wav(tmp_path_factory):
    path = tmp_path_factory.mktemp("spectral") / "s.wav"
    write_wav(path, shaped_noise(s_like_psd, dur=0.1, fs=FS, seed=0))
    return path


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_tones_match_hand_calculation(two_tone_wav, backend):
    r = measure_spectrum_shape(two_tone_wav, 0.0, 0.04, backend=backend, window="rectangular",
                               band=(0, None), zero_pad=False)
    assert values(r) == pytest.approx(TWO_TONE, rel=1e-3)   # 16 ビットの量子化ぶん


def test_zero_padding_changes_moments_of_tones(two_tone_wav):
    r = measure_spectrum_shape(two_tone_wav, 0.0, 0.04, window="rectangular", band=(0, None),
                               power=1.0, zero_pad=True)
    assert r.sd_hz > 3000        # 詰めない場合は約 1890


def test_power_changes_centre_of_gravity():
    f = np.array([3000.0, 7000.0])
    spec = np.array([4.0, 1.0])
    assert spectral_moments(f, spec, 2)[0] == pytest.approx(3800)
    assert spectral_moments(f, spec, 1)[0] == pytest.approx(13000 / 3)


def test_scale_does_not_change_moments():
    f = np.linspace(0, 10000, 101)
    spec = np.exp(-((f - 3000) / 800) ** 2)
    assert spectral_moments(f, spec) == pytest.approx(spectral_moments(f, 100 * spec))


def test_flat_spectrum_is_uniform_distribution():
    f = np.linspace(0, FS / 2, 100001)
    cog, sd, skew, kurt = spectral_moments(f, np.ones_like(f))
    assert cog == pytest.approx(FS / 4)
    assert sd == pytest.approx(FS / 2 / 12 ** 0.5, rel=1e-4)
    assert skew == pytest.approx(0, abs=1e-9)
    assert kurt == pytest.approx(-1.2, abs=1e-3)


def test_tilt_recovers_known_slope(tmp_path):
    """傾き -2 dB/kHz の雑音。1枚では ±0.3 ほど散るので、10例の平均で確かめる。"""
    psd = lambda f: 10 ** (-2.0 * f / 1000 / 10)        # noqa: E731
    tilts = []
    for seed in range(10):
        path = tmp_path / f"slope{seed}.wav"
        write_wav(path, shaped_noise(psd, dur=0.1, fs=FS, seed=seed))
        r = measure_spectrum_shape(path, 0.03, 0.07, backend="numpy", band=(500, 12000))
        tilts.append(r.tilt_db_per_khz)
    assert np.mean(tilts) == pytest.approx(-2.0, abs=0.1)


def test_tilt_ignores_zero_bins():
    f = np.arange(0, 5000.0, 100)
    spec = 10 ** (f / 1000 / 10)
    spec[3] = 0
    assert spectral_tilt(f, spec, 0, 5000) == pytest.approx(1.0)


def test_numpy_matches_known_shape(s_wav):
    r = measure_spectrum_shape(s_wav, 0.02, 0.08, backend="numpy")
    truth = true_moments(s_like_psd)
    assert r.cog_hz == pytest.approx(truth[0], rel=0.03)
    assert r.sd_hz == pytest.approx(truth[1], rel=0.05)


@pytest.mark.parametrize("backend", BACKENDS)
def test_backends_agree_with_rectangular_window(s_wav, backend):
    kw = dict(window="rectangular")
    ref = measure_spectrum_shape(s_wav, 0.04, 0.06, backend="numpy", **kw)
    r = measure_spectrum_shape(s_wav, 0.04, 0.06, backend=backend, **kw)
    assert values(r) == pytest.approx(values(ref), rel=1e-9)
    assert r.tilt_db_per_khz == pytest.approx(ref.tilt_db_per_khz, rel=1e-9)


def test_provenance_records_settings(s_wav):
    r = measure_spectrum_shape(s_wav, 0.04, 0.06)
    for key in ("engine", "sampling_rate", "n_samples", "tilt_low", "tilt_high", "kurtosis_definition",
                "param.window", "param.band_low", "param.band_high", "param.pre_emphasis_from",
                "param.power", "param.zero_pad", "param.start", "param.end"):
        assert key in r.provenance
    m = measure_spectrum_shape(s_wav, 0.04, 0.06, backend="numpy", window="multitaper")
    assert m.provenance["param.tapers"] == 7


def test_bad_arguments(s_wav):
    with pytest.raises(ValueError):
        measure_spectrum_shape(s_wav, 0.04, 0.06, window="multitaper")      # numpy だけ
    with pytest.raises(ValueError):
        measure_spectrum_shape(s_wav, 0.04, 0.06, band=(500, 30000))
    with pytest.raises(ValueError):
        measure_spectrum_shape(s_wav, 0.06, 0.04)
