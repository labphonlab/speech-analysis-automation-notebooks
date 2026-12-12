"""measure_formants の検証。正解のフォルマントを持つ合成母音を使う。"""
import numpy as np
import pytest

from speechpipe import available_backends, measure_formants
from speechpipe.synth import static_vowel, write_wav

MALE_A = ((687, 80), (1283, 90), (2500, 120), (3500, 150), (4500, 200))


@pytest.fixture(scope="module")
def wav_a(tmp_path_factory):
    path = tmp_path_factory.mktemp("formant") / "a.wav"
    write_wav(path, static_vowel(MALE_A, f0=100))
    return path


def test_recovers_known_formants(wav_a):
    tr = measure_formants(wav_a, max_formant=5000)
    for n, (true, _) in enumerate(MALE_A[:3], start=1):
        assert abs(tr.median(n, 0.1, 0.4) - true) / true < 0.05


def test_ceiling_changes_the_result(wav_a):
    low = measure_formants(wav_a, max_formant=4000)
    ok = measure_formants(wav_a, max_formant=5000)
    assert abs(low.median(2, 0.1, 0.4) - ok.median(2, 0.1, 0.4)) > 50


def test_provenance_keeps_all_settings(wav_a):
    prov = measure_formants(wav_a, max_formant=5000).provenance
    for key in ("engine", "param.max_formant", "param.n_formants",
                "param.window_length", "param.pre_emphasis_from", "param.time_step"):
        assert key in prov


@pytest.mark.skipif("praat_cli" not in available_backends(), reason="Praat 本体が無い")
def test_praat_cli_runs(wav_a):
    tr = measure_formants(wav_a, backend="praat_cli", max_formant=5000)
    assert abs(tr.median(1, 0.1, 0.4) - 687) / 687 < 0.05
