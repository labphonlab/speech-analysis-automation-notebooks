"""時間構造の関数の検証（第8章）。"""
import numpy as np
import pytest

from speechpipe.synth import FS, Signal, write_wav
from speechpipe.textgrid import Interval, Point, TextGrid, Tier, write_textgrid
from speechpipe.timing import (boundary_errors, detect_silences, durations, pauses, rates,
                               synth_utterance, synth_vowel_tokens, write_table)


def _tg():
    items = [Interval(0.0, 0.10, ""), Interval(0.10, 0.17, "a"), Interval(0.17, 0.25, "k"),
             Interval(0.25, 0.40, "aa"), Interval(0.40, 0.5, "")]
    return TextGrid(0.0, 0.5, [Tier("phones", "IntervalTier", 0.0, 0.5, items),
                               Tier("pts", "TextTier", 0.0, 0.5, [Point(0.1, "x")])])


def test_durations_keeps_excluded_intervals(tmp_path):
    path = tmp_path / "d.TextGrid"
    write_textgrid(path, _tg())
    rows, excluded = durations(path, "phones", targets={"a", "aa"})
    assert [r["label"] for r in rows] == ["a", "aa"]
    assert [round(r["duration_ms"]) for r in rows] == [70, 150]
    assert [e["reason"] for e in excluded] == ["ラベルが空", "対象外のラベル", "ラベルが空"]
    assert len(rows) + len(excluded) == 5
    with pytest.raises(ValueError, match="point tier"):
        durations(path, "pts")


def test_boundary_errors_sign_and_missing():
    ref = [1.0, 2.0, 3.0, 4.0]
    est = [1.005, 1.985, 3.030, np.nan]          # +5, -15, +30 ms, 判定不能
    s = boundary_errors(ref, est)
    assert s["n"] == 4 and s["n_missing"] == 1
    assert s["mean_signed_ms"] == pytest.approx((5 - 15 + 30) / 3)
    assert s["median_abs_ms"] == pytest.approx(15)
    assert s["within_10ms_pct"] == pytest.approx(25.0)     # 分母は 4（判定不能を含む）
    assert s["within_20ms_pct"] == pytest.approx(50.0)
    with pytest.raises(ValueError):
        boundary_errors([1.0], [1.0, 2.0])


def test_pauses_excludes_edges_and_rates():
    class R:
        intervals = [(0.0, 0.3, "silent"), (0.3, 1.0, "sounding"), (1.0, 1.5, "silent"),
                     (1.5, 2.0, "sounding"), (2.0, 2.4, "silent")]

        def silent(self):
            return [(a, b) for a, b, lab in self.intervals if lab == "silent"]

    p = pauses(R(), min_pause=0.25)
    assert p == [(1.0, 1.5)]
    r = rates(12, 0.3, 2.0, p)
    assert r["speech_rate"] == pytest.approx(12 / 1.7)
    assert r["articulation_rate"] == pytest.approx(12 / 1.2)


@pytest.fixture(scope="module")
def utterance(tmp_path_factory):
    pytest.importorskip("parselmouth")
    d = tmp_path_factory.mktemp("utt")
    out = {}
    for snr in (45, 30):
        x, truth = synth_utterance(snr_db=snr)
        write_wav(d / f"u{snr}.wav", Signal(x, FS, np.full(x.size, np.nan)))
        out[snr] = (d / f"u{snr}.wav", truth)
    return out


def test_filtering_later_equals_detecting_with_longer_minimum(utterance):
    """最短長を短くして検出し、後で長さで絞っても、最初から長い最短長で検出したのと同じ。"""
    wav, _ = utterance[45]
    for th in (-15.0, -25.0, -35.0):
        low = detect_silences(wav, threshold_db=th, min_silent=0.05)
        high = detect_silences(wav, threshold_db=th, min_silent=0.25)
        assert np.allclose(pauses(low, 0.25), pauses(high, 0.25))


def test_threshold_and_noise_change_the_pause_count(utterance):
    """第8章の主張: 既定の閾値では閉鎖が1つ混じり、雑音が増えると深い閾値では何も出ない。"""
    wav, truth = utterance[45]
    assert len(truth["pauses"]) == 4
    assert len(pauses(detect_silences(wav), 0.1)) == 5
    assert len(pauses(detect_silences(wav), 0.25)) == 3
    wav30, _ = utterance[30]
    res = detect_silences(wav30, threshold_db=-35.0)
    assert pauses(res, 0.1) == []
    assert res.provenance["silence_threshold_db"] == -35.0


def test_synth_truth_is_consistent():
    x, truth = synth_vowel_tokens(n=5)
    assert len(truth) == 5
    assert all(0.099 < b - a < 0.221 for a, b in truth)
    assert truth[-1][1] < x.size / FS


def test_write_table(tmp_path):
    path = tmp_path / "t.csv"
    write_table(path, [{"token": "a", "duration_ms": 70.0, "vot_ms": float("nan")}],
                {"criteria": "v1"})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ["# criteria,v1", "token,duration_ms,vot_ms", "a,70.000000,"]
