"""第15章の刺激の生成・台帳・検査のテスト。正解の分かる合成音だけを使う。"""
import copy
import csv
import shutil
from pathlib import Path

import numpy as np
import parselmouth
import pytest

from speechpipe import edit, stimuli
from speechpipe.manipulate import DurationChange, resynthesize
from speechpipe.synth import FS, stop_vowel
from speechpipe.vot import find_release, find_voicing_onset, vot_ms

SPEC = Path(__file__).resolve().parents[1] / "experiments" / "stim_spec.yaml"


@pytest.fixture(scope="module")
def spec():
    return stimuli.load_spec(SPEC)


@pytest.fixture(scope="module")
def built(spec, tmp_path_factory):
    out = tmp_path_factory.mktemp("stim")
    return out, stimuli.build(spec, out)


def token(vot):
    sig, truth = stop_vowel(vot)
    return {"x": sig.samples, "fs": sig.fs,
            "release": truth["release"], "voicing": truth["voicing"]}


def measured(y):
    return vot_ms(find_release(y, FS), find_voicing_onset(parselmouth.Sound(y, FS)))


def answer(out, key, ok="y", bad=()):
    path = out / "answers.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["blind_id", "heard_ok", "note", "listener", "date"])
        for blind, sid in key.items():
            w.writerow([blind, "n" if sid in bad else ok, "", "tester", "2026-12-11"])
    return path


def test_levels_linear_and_log():
    base = {"values": {"start": 100, "end": 200, "n": 5}}
    assert stimuli.levels(base) == pytest.approx([100, 125, 150, 175, 200])
    base["values"]["scale"] = "log"
    v = stimuli.levels(base)
    assert v[1:] / v[:-1] == pytest.approx([2 ** 0.25] * 4)
    assert stimuli.levels({"values": [1, 2]}) == pytest.approx([1, 2])


@pytest.mark.parametrize("change, message", [
    (lambda s: s["continua"][1].update(id="f0"), "重複"),
    (lambda s: s["continua"][0].update(kind="pitch"), "kind"),
    (lambda s: s["continua"][0].update(values=[2, 1]), "小さい順"),
    (lambda s: s["continua"][1].update(values=[100, 1100]), "3倍"),
    (lambda s: s["continua"][1].update(values=[30, 100]), "短い"),
])
def test_spec_errors_stop_before_building(spec, change, message):
    bad = copy.deepcopy(spec)
    change(bad)
    with pytest.raises(ValueError, match=message):
        stimuli.validate_spec(bad)


def test_every_stimulus_passes_and_set_is_clean(spec, built):
    out, rows = built
    assert [r["status"] for r in rows] == ["pass"] * 21
    assert stimuli.inspect(rows, out, spec) == []
    assert {r["fs"] for r in rows} == {48000}
    for r in rows:                      # 割合は丸めて表示されるので、台帳には数値で残す
        if r["kind"] in ("f0", "duration"):
            assert r["lost_voiced"] <= 0.05 and r["n_frames"] > 0
    for r in rows:
        assert abs(r["error"]) <= next(c for c in spec["continua"]
                                       if c["id"] == r["continuum"])["tolerance"]


def test_same_spec_gives_same_audio(spec, built, tmp_path):
    _, rows = built
    again = stimuli.build(spec, tmp_path)
    assert stimuli.compare_builds(rows, again) == []
    assert [r["output_sha256"] for r in rows] == [r["output_sha256"] for r in again]
    assert stimuli.compare_builds(rows, again[1:]) == [rows[0]["stimulus_id"]]


def test_build_does_not_overwrite(spec, built):
    out, _ = built
    with pytest.raises(FileExistsError):
        stimuli.build(spec, out)


def test_inspect_finds_changed_and_orphan_files(spec, built, tmp_path):
    out, rows = built
    work = tmp_path / "copy"
    shutil.copytree(out, work)
    first = work / rows[0]["output"]
    y, fs = edit.read_audio(first)
    first.unlink()
    edit.write_wav16(first, 0.5 * y, fs)
    edit.write_wav16(work / "stimuli" / "extra.wav", y, fs)
    found = {(who, what) for who, what, _ in stimuli.inspect(rows, work, spec)}
    assert (rows[0]["stimulus_id"], "hash") in found
    assert ("extra.wav", "orphan") in found
    assert ("set", "count") in {(a, b) for a, b, _ in stimuli.inspect(rows[1:], work, spec)}


def test_inspect_finds_dc_without_highpass(spec, tmp_path):
    bad = copy.deepcopy(spec)
    bad["dc_highpass_hz"] = None
    bad["continua"] = [bad["continua"][0]]
    rows = stimuli.build(bad, tmp_path)
    assert ("f0_05", "dc") in {(a, b) for a, b, _ in stimuli.inspect(rows, tmp_path, bad)}


@pytest.mark.parametrize("target", [10, 25, 60])
def test_splice_vot_reaches_target(target):
    long, short = token(80), token(0)
    for keep, length in (("syllable", short["x"].size),
                         ("vowel", short["x"].size + target * FS // 1000)):
        y, _ = stimuli.splice_vot(long, short, target, keep=keep)
        assert measured(y) == pytest.approx(target, abs=0.5)
        assert abs(y.size - length) <= 140         # vowel は破裂と重なる1周期（133標本）を捨てる


def test_splice_in_place_is_quantized_by_period():
    long, short = token(80), token(0)
    y, _ = stimuli.splice_vot(long, short, 10, align="none")
    assert measured(y) - 10 > 5


def test_splice_negative_vot_and_errors():
    long, short, lead = token(80), token(0), token(-90)
    y, _ = stimuli.splice_vot(long, short, -60, lead=lead)
    assert measured(y) == pytest.approx(-60, abs=0.5)
    with pytest.raises(ValueError, match="lead"):
        stimuli.splice_vot(long, short, -20)
    with pytest.raises(ValueError, match="短い"):
        stimuli.splice_vot(long, short, -120, lead=lead)
    with pytest.raises(ValueError, match="5 ms"):
        stimuli.splice_vot(long, short, 3)
    with pytest.raises(ValueError, match="帯気"):
        stimuli.splice_vot(long, short, 90)


def test_count_bursts_sees_copies():
    sig, truth = stop_vowel(30)
    i = int(truth["release"] * FS)
    burst = sig.samples[i:i + int(0.003 * FS)]
    assert stimuli.count_bursts(sig.samples, burst, FS) == 1
    long = resynthesize(sig.samples, FS, duration=DurationChange(2.0)).samples
    assert stimuli.count_bursts(long, burst, FS) >= 2


def test_stimulus_list_needs_listening(built, tmp_path):
    out, rows = built
    work = tmp_path / "copy"
    shutil.copytree(out, work)
    with pytest.raises(ValueError, match="使えない"):
        stimuli.write_stimulus_list(work / "stimuli.csv", rows)
    key = stimuli.listening_sheet(rows, work, seed=1)
    assert sorted(key.values()) == sorted(r["stimulus_id"] for r in rows)
    assert len(list((work / "listening").glob("*.wav"))) == len(rows)
    with pytest.raises(ValueError, match="記入"):
        stimuli.merge_listening(rows, work / "listening" / "sheet.csv", key)
    heard = stimuli.merge_listening(rows, answer(work, key, bad={"vot_01"}), key)
    with pytest.raises(ValueError, match="vot_01"):
        stimuli.write_stimulus_list(work / "stimuli.csv", heard)
    heard = stimuli.merge_listening(rows, answer(work, key), key)
    assert stimuli.write_stimulus_list(work / "stimuli.csv", heard) == len(rows)
    with open(work / "stimuli.csv", newline="", encoding="utf-8") as fh:
        got = list(csv.DictReader(fh))
    assert tuple(got[0]) == stimuli.LIST_COLUMNS
    assert all((work / r["sound_file"]).is_file() for r in got)
    assert np.isfinite([float(r["onset_s"]) for r in got]).all()


def test_ledger_keeps_provenance(spec, built, tmp_path):
    _, rows = built
    stimuli.write_ledger(tmp_path / "ledger.csv", rows, spec)
    text = (tmp_path / "ledger.csv").read_text(encoding="utf-8")
    assert "spec_fingerprint" in text and "audio_sha256" in text


def test_file_source_uses_given_vowel_times(spec, tmp_path):
    x, _ = stimuli.synth_vowel(125, 115)
    edit.write_wav16(tmp_path / "rec.wav", x, FS)
    one = copy.deepcopy(spec)
    one["continua"] = [one["continua"][0]]
    one["continua"][0]["source"] = {"file": str(tmp_path / "rec.wav"), "vowel": [0.1, 0.3]}
    rows = stimuli.build(one, tmp_path / "out")
    assert rows[0]["source"] == "rec.wav" and rows[0]["source_sha256"] == edit.sha256_of(
        tmp_path / "rec.wav")
    assert [r["status"] for r in rows] == ["pass"] * 5
    # 母音の両端 20 ms を外さないと、窓が無音にかかるフレームが比較に入り、
    # 1 フレーム落ちただけで 1/19 = 5.3% が許容値 5% を超える
    assert [r["lost_voiced"] for r in rows] == [0.0] * 5
    assert {r["n_frames"] for r in rows} == {16}
