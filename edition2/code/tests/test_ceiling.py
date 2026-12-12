"""choose_ceiling と代表値の点検の検証。"""
import numpy as np
import pytest

from speechpipe import ceiling_score, choose_ceiling, nearest_vowel
from speechpipe.synth import static_vowel, write_wav

MALE_I = (301, 2154, 3000, 3600, 4500)
BW = (80, 90, 120, 150, 200)
DUR = 0.2


@pytest.fixture(scope="module")
def male_i_tokens(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ceiling")
    rng = np.random.default_rng(0)
    tokens = []
    for k in range(6):
        f = np.array(MALE_I, float)
        f[:3] *= 1 + 0.03 * rng.standard_normal(3)
        path = folder / f"i{k}.wav"
        write_wav(path, static_vowel(tuple(zip(f, BW)), f0=rng.uniform(100, 140), dur=DUR))
        tokens.append((path, 0.0, DUR))
    return tokens


def test_missing_values_make_score_infinite():
    assert ceiling_score(np.array([[300.0, 2000.0], [310.0, np.nan]])) == float("inf")


def test_needs_two_tokens(male_i_tokens):
    with pytest.raises(ValueError):
        choose_ceiling(male_i_tokens[:1], [5000])


def test_reference_removes_misnumbered_ceiling(male_i_tokens):
    """4000 Hz では F2 の番号がずれる。代表値を渡すと候補から外れる。"""
    res = choose_ceiling(male_i_tokens, [4000, 5000], reference=(301, 2154))
    assert res.eligible.tolist() == [False, True]
    assert res.best == 5000
    assert np.median(res.values_at(4000)[:, 1]) < 1500


def test_no_eligible_ceiling_returns_none(male_i_tokens):
    res = choose_ceiling(male_i_tokens, [4000], reference=(301, 2154))
    assert res.best is None
    assert res.near_best().size == 0


def test_provenance(male_i_tokens):
    prov = choose_ceiling(male_i_tokens, [5000, 5500]).provenance
    for key in ("criterion", "n_tokens", "central", "ceiling_min", "ceiling_max",
                "reference", "engine", "param.n_formants"):
        assert key in prov


def test_nearest_vowel():
    assert nearest_vowel(301, 2154, "male") == "i"
    assert nearest_vowel(381, 1115, "female") != "i"
    with pytest.raises(ValueError):
        nearest_vowel(float("nan"), 1000, "female")
