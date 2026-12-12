"""VOT の計算の検証（必須修正 M4）。正負の既知 VOT で確かめる。"""
import numpy as np
import pytest

from speechpipe.synth import stop_vowel, write_wav
from speechpipe.textgrid import Interval, Point, TextGrid, Tier, read_textgrid, write_textgrid
from speechpipe.vot import find_release, find_voicing_onset, vot_from_textgrid, vot_ms, vot_table

KNOWN_VOTS = [-90.0, -40.0, 0.0, 15.0, 60.0, 95.0]


def _landmark_tg(pairs, xmax, token_tier=False):
    pts = []
    for r, v in pairs:
        pts += [Point(r, "rel"), Point(v, "von")]
    tiers = [Tier("landmarks", "TextTier", 0.0, xmax, sorted(pts, key=lambda p: p.time))]
    if token_tier:
        items, t = [], 0.0
        for i, (r, v) in enumerate(pairs):
            a, b = min(r, v) - 0.05, max(r, v) + 0.05
            if a > t:
                items.append(Interval(t, a, ""))
            items.append(Interval(a, b, f"tok{i + 1}"))
            t = b
        items.append(Interval(t, xmax, ""))
        tiers.append(Tier("tokens", "IntervalTier", 0.0, xmax, items))
    return TextGrid(0.0, xmax, tiers)


@pytest.mark.parametrize("vot", KNOWN_VOTS)
def test_vot_sign_and_value(vot):
    rel = 0.25
    assert vot_ms(rel, rel + vot / 1000) == pytest.approx(vot, abs=1e-9)


def test_first_edition_logic_is_always_zero():
    """第1版の書き方（区間層の隣接区間の xmax と xmin の差）は VOT の値によらず 0 になる。"""
    for vot in KNOWN_VOTS:
        rel = 0.25
        von = rel + vot / 1000
        # 第1版の想定: 「closure」区間の終わり＝破裂、「vowel」区間の始まり＝声帯振動開始
        boundary = rel
        tier = [Interval(0.0, boundary, "closure"), Interval(boundary, 0.6, "vowel")]
        buggy = tier[1].xmin - tier[0].xmax
        assert buggy == 0.0
        assert abs(vot_ms(rel, von) - vot) < 1e-9


def test_textgrid_roundtrip_and_pairing(tmp_path):
    pairs = [(0.20 + i * 0.5, 0.20 + i * 0.5 + v / 1000) for i, v in enumerate(KNOWN_VOTS)]
    xmax = 0.2 + len(pairs) * 0.5
    path = tmp_path / "vot.TextGrid"
    write_textgrid(path, _landmark_tg(pairs, xmax, token_tier=True))
    tg = read_textgrid(path)
    got = vot_from_textgrid(tg)                              # 最近接で組にする
    assert [round(t.vot_ms, 6) for t in got] == KNOWN_VOTS
    got2 = vot_from_textgrid(path, token_tier="tokens")      # トークン区間の中で組にする
    assert [round(t.vot_ms, 6) for t in got2] == KNOWN_VOTS
    assert [t.label for t in got2] == [f"tok{i + 1}" for i in range(len(KNOWN_VOTS))]


def test_textgrid_readable_by_praat(tmp_path):
    """書いた TextGrid を Praat（Parselmouth）が読めて、点の数と時刻が一致すること。"""
    parselmouth = pytest.importorskip("parselmouth")
    from parselmouth.praat import call
    pairs = [(0.3, 0.36), (0.8, 0.72)]
    path = tmp_path / "p.TextGrid"
    write_textgrid(path, _landmark_tg(pairs, 1.2))
    tg = parselmouth.read(str(path))
    assert not call(tg, "Is interval tier", 1)
    assert call(tg, "Get number of points", 1) == 4
    assert call(tg, "Get time of point", 1, 1) == pytest.approx(0.3)


def test_interval_tier_rejected():
    tg = TextGrid(0, 1, [Tier("landmarks", "IntervalTier", 0, 1, [Interval(0, 1, "")])])
    with pytest.raises(ValueError, match="point tier"):
        vot_from_textgrid(tg)


def test_unpaired_point_is_an_error():
    tg = TextGrid(0, 1, [Tier("landmarks", "TextTier", 0, 1, [Point(0.3, "rel"), Point(0.35, "von"),
                                                              Point(0.7, "rel")])])
    with pytest.raises(ValueError, match="no voicing-onset point"):
        vot_from_textgrid(tg)


@pytest.mark.parametrize("vot", [-80.0, 70.0])
def test_synthetic_stop_has_voicing_where_expected(vot, tmp_path):
    """合成した閉鎖＋母音で、正解の声帯振動開始より 20 ms 以上前には周期性が無いことを確かめる。
    （自動検出の精度の検証ではなく、教材の合成音が正解どおりに作られていることの確認）"""
    parselmouth = pytest.importorskip("parselmouth")
    sig, truth = stop_vowel(vot)
    wav = tmp_path / "s.wav"
    write_wav(wav, sig)
    pitch = parselmouth.Sound(str(wav)).to_pitch_ac(pitch_floor=75, pitch_ceiling=300)
    f0 = pitch.selected_array["frequency"]
    t = pitch.xs()
    voiced_t = t[f0 > 0]
    assert voiced_t.size > 0
    assert voiced_t.min() > truth["voicing"] - 0.02
    assert abs(np.median(f0[f0 > 0]) - 120) < 3


def test_vot_table_records_incomplete_tokens():
    """点が足りないトークンと、区間の外の点は、除外の記録に残る（止まらず、捨てない）。"""
    tokens = [Interval(0.0, 0.4, "ok"), Interval(0.4, 0.8, "unreleased"), Interval(0.8, 1.0, "")]
    points = [Point(0.2, "rel"), Point(0.11, "von"), Point(0.6, "von"), Point(0.9, "rel")]
    tg = TextGrid(0, 1, [Tier("tokens", "IntervalTier", 0, 1, tokens),
                         Tier("landmarks", "TextTier", 0, 1, points)])
    rows, excluded = vot_table(tg)
    assert [(r["token"], round(r["vot_ms"], 6)) for r in rows] == [("ok", -90.0)]
    assert excluded[0]["token"] == "unreleased" and "破裂の点 0" in excluded[0]["reason"]
    assert "どのトークン区間にも入らない" in excluded[1]["reason"]


def _candidate_vot(vot, tmp_path, snr_db=None, seed=0):
    parselmouth = pytest.importorskip("parselmouth")
    sig, truth = stop_vowel(vot, seed=seed)
    if snr_db is not None:
        vowel = ~np.isnan(sig.f0_true)
        vowel[:int((truth["release"] + 0.025) * sig.fs)] = False
        p = np.mean(sig.samples[vowel] ** 2)
        noise = np.random.default_rng(100 + seed).standard_normal(sig.samples.size)
        sig.samples = sig.samples + noise * np.sqrt(p / 10 ** (snr_db / 10))
    wav = tmp_path / "c.wav"
    write_wav(wav, sig)
    snd = parselmouth.Sound(str(wav))
    rel = find_release(snd.values[0], snd.sampling_frequency)
    von = find_voicing_onset(snd)
    return vot_ms(rel, von), (rel - truth["release"]) * 1000


@pytest.mark.parametrize("vot", [-90.0, -40.0, 15.0, 60.0, 95.0])
def test_candidates_positive_and_negative(vot, tmp_path):
    """雑音の無い合成音では、候補の VOT は正負とも 1 ms 以内に収まる。"""
    est, release_error = _candidate_vot(vot, tmp_path)
    assert abs(release_error) < 1.0
    assert est == pytest.approx(vot, abs=1.0)


def test_candidates_miss_weak_prevoicing_in_noise(tmp_path):
    """第8章の主張: 雑音が先行有声に近い大きさになると、負の VOT が正の値に化ける。
    正の VOT は同じ雑音でも変わらない。"""
    neg, _ = _candidate_vot(-90.0, tmp_path, snr_db=15)
    pos, _ = _candidate_vot(60.0, tmp_path, snr_db=15)
    assert neg > 0
    assert pos == pytest.approx(60.0, abs=1.0)


# ---- 査読 16: 完成した波形で先行有声を独立に確かめる ----

def test_prevoicing_check_separates_silence_from_periodic_voicing():
    import numpy as np
    from speechpipe.vot import prevoicing_check

    fs = 44100
    t = np.arange(int(0.05 * fs)) / fs
    voiced = 0.02 * np.sign(np.sin(2 * np.pi * 120 * t))      # 120 Hz の周期信号
    y = np.concatenate([np.zeros(1000), voiced, np.zeros(2000)])
    release = (1000 + voiced.size) / fs + 0.002          # 検出した破裂は、有声の終わりの少し後
    got = prevoicing_check(y, fs, release, 0.02)
    assert got["r"] > 0.5 and got["lag_ms"] == pytest.approx(1000 / 120, abs=0.2)
    silent = prevoicing_check(np.zeros(5000), fs, 0.05, 0.02)
    assert silent["rms"] == 0.0 and silent["r"] == 0.0
    rng = np.random.default_rng(0)
    noise = prevoicing_check(rng.standard_normal(5000) * 0.02, fs, 0.1, 0.02)
    assert noise["r"] < 0.3                                    # 雑音には周期性が出ない
