"""編集・変換・正規化の関数の検証（第13章）。"""
import numpy as np
import parselmouth
import pytest

from speechpipe import edit

FS = 16000


def sine(f=200.0, dur=1.0, amp=0.5, fs=FS):
    t = (np.arange(int(round(dur * fs))) + 0.5) / fs
    return amp * np.sin(2 * np.pi * f * t)


@pytest.mark.parametrize("fs", [16000, 22050, 44100])
def test_extract_matches_praat(fs):
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.5, 0.5, fs)
    snd = parselmouth.Sound(x, fs)
    for k in range(200):
        t1, t2 = sorted(rng.uniform(0, 1, 2))
        if k % 2:
            t1, t2 = round(t1, 3), round(t2, 3)
        if t2 - t1 < 0.01:
            continue
        seg = edit.extract(x, fs, t1, t2)
        np.testing.assert_array_equal(seg.samples, snd.extract_part(t1, t2).values[0])
        assert seg.offset_s == seg.first / fs


def test_snap_to_zero_and_dc_offset():
    x = sine(100.0)
    z = edit.snap_to_zero(x, FS, 0.2031)
    i = int(round(z * FS))
    assert np.signbit(x[i - 1]) != np.signbit(x[i])
    assert abs(z - 0.205) < 1 / FS
    assert np.isnan(edit.snap_to_zero(x + 0.6, FS, 0.2031))


def test_fade_ends_near_zero_and_keeps_middle():
    x = np.ones(1600)
    y = edit.fade(x, FS, 0.01, 0.01)
    assert y[0] < 1e-3 and y[-1] < 1e-3
    np.testing.assert_array_equal(y[160:-160], 1.0)
    np.testing.assert_allclose(y, y[::-1])
    with pytest.raises(ValueError):
        edit.fade(x, FS, 0.06, 0.06)


def test_concatenate_marks_are_contiguous():
    a, b = sine(dur=0.2), sine(dur=0.1)
    y, fs, marks = edit.concatenate([("a", a, FS), ("b", b, FS)], gap_s=0.05)
    assert y.size == a.size + b.size + 800 and fs == FS
    assert [m[2] for m in marks] == ["a", "", "b"]
    assert all(m[1] == n[0] for m, n in zip(marks, marks[1:]))
    with pytest.raises(ValueError, match="混ざって"):
        edit.concatenate([("a", a, FS), ("b", b, 22050)])


def test_resample_removes_tone_above_new_nyquist():
    x = sine(12000.0, fs=48000)
    assert edit.rms_dbfs(edit.resample(x, 48000, 16000)[1600:-1600]) < -80
    assert edit.rms_dbfs(x[::3]) > -10          # 間引くだけでは 4000 Hz の音として残る


def test_levels():
    x = sine(amp=0.5)
    assert edit.peak_dbfs(x) == pytest.approx(-6.02, abs=0.01)
    assert edit.rms_dbfs(x) == pytest.approx(-9.03, abs=0.01)
    g = edit.gain_to(x, FS, "rms", -23.0)
    assert edit.rms_dbfs(x * 10 ** (g / 20)) == pytest.approx(-23.0)
    padded = np.concatenate([np.zeros(FS), x])
    assert edit.gain_to(padded, FS, "rms", -23.0, region=(1.0, 2.0)) == pytest.approx(g)


def test_loudness_calibration_of_bs1770():
    # BS.1770-5 Annex 1: 0 dBFS の 997 Hz を1チャンネルに入れると -3.01 LKFS
    x = sine(997.0, 5.0, 1.0, 48000)
    assert edit.loudness(x, 48000).lufs == pytest.approx(-3.01, abs=0.005)


@pytest.mark.parametrize("segments", [
    [(20, -23)], [(10, -36), (60, -23), (10, -36)],
    [(10, -72), (10, -36), (60, -23), (10, -36), (10, -72)], [(20, -26), (20.1, -20), (20, -26)]])
def test_loudness_ebu_tech3341(segments):
    # EBU Tech 3341 表1の試験 1・3・4・5（ステレオ 1000 Hz、期待値 -23.0 ±0.1 LUFS）
    x = np.concatenate([sine(1000.0, d, 10 ** (db / 20), 48000) for d, db in segments])
    assert edit.loudness(np.stack([x, x], 1), 48000).lufs == pytest.approx(-23.0, abs=0.1)


def test_loudness_needs_400ms():
    assert np.isnan(edit.loudness(sine(dur=0.39), FS).lufs)
    assert edit.loudness(sine(dur=0.4), FS).n_blocks == 1
    with pytest.raises(ValueError, match="400 ms"):
        edit.gain_to(sine(dur=0.39), FS, "lufs", -23.0)


def test_write_refuses_clipping_and_overwrite(tmp_path):
    with pytest.raises(edit.ClippingError):
        edit.write_wav16(tmp_path / "a.wav", sine(amp=1.2), FS)
    assert not (tmp_path / "a.wav").exists()
    edit.write_wav16(tmp_path / "a.wav", sine(), FS)
    with pytest.raises(FileExistsError):
        edit.write_wav16(tmp_path / "a.wav", sine(), FS)


def test_flat_run_detects_clipping():
    x = sine(200.0, amp=0.5)
    assert edit.longest_flat_run(x) <= 2
    assert edit.longest_flat_run(np.clip(x * 4, -1, 1) * 0.5) > 10


def test_process_file_keeps_source_and_records_steps(tmp_path):
    src = tmp_path / "in.wav"
    edit.write_wav16(src, sine(dur=1.0, fs=44100), 44100)
    digest = edit.sha256_of(src)
    row = edit.process_file(src, tmp_path / "out.wav", span=(0.1, 0.8), new_fs=16000,
                            fade_s=0.005, level=("rms", -23.0))
    assert edit.sha256_of(src) == digest == row["source_sha256"]
    assert row["fs_out"] == 16000 and row["n_samples"] == 11200
    assert row["offset_s"] == pytest.approx(0.1, abs=1 / 44100)
    assert row["rms_dbfs"] == pytest.approx(-23.0, abs=0.01)
    assert [s["op"] for s in __import__("json").loads(row["steps"])] == [
        "extract", "resample", "fade", "level"]
    with pytest.raises(FileExistsError):
        edit.process_file(src, tmp_path / "out.wav")
    with pytest.raises(FileExistsError):
        edit.process_file(src, src)
