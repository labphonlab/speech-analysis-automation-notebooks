"""一括処理（batch.py）の検証: 台帳の件数、失敗の記録、再開、鍵、Praat の一括処理。"""
import csv
import unicodedata

import numpy as np
import pytest
import yaml

from speechpipe import batch, measure
from speechpipe.synth import FS, Signal, vowel_like, write_wav
from speechpipe.textgrid import Interval, TextGrid, Tier, write_textgrid

needs_praat = pytest.mark.skipif(measure.find_praat() is None, reason="Praat が無い")


def _wav(path, f0=120.0, dur=0.6):
    n = int(dur * FS)
    write_wav(path, Signal(0.4 * vowel_like(np.full(n, f0)), FS, np.full(n, np.nan)))


def _grid(path, dur=0.6):
    ivs = [Interval(0.0, 0.1, ""), Interval(0.1, 0.4, "a"), Interval(0.4, dur, "s")]
    write_textgrid(path, TextGrid(0.0, dur, [Tier("phones", "IntervalTier", 0.0, dur, ivs)]))


def _corpus(root, names=("s1_a", "s1_b", "s2_a"), **f0):
    (root / "wav").mkdir()
    (root / "tg").mkdir()
    for k, name in enumerate(names):
        _wav(root / "wav" / f"{name}.wav", 110 + 20 * k)
        _grid(root / "tg" / f"{name}.TextGrid")
    cfg = {"paths": {"audio": "wav", "textgrid": "tg", "work": "work", "out": "out"},
           "table": {"labels": ["a"]}}
    if f0:
        cfg["f0"] = f0
    (root / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return root / "config.yaml"


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def _computed(rep):
    return {stage: c["computed"] for stage, c in rep.counts.items()}


# ---------------------------------------------------------------- 設定

def test_unknown_key_is_an_error(tmp_path):
    path = _corpus(tmp_path, pitch_flor=60)
    with pytest.raises(ValueError, match="f0.pitch_flor"):
        batch.load_config(path)


def test_key_of_another_method_is_an_error(tmp_path):
    path = _corpus(tmp_path, method="raw_ac", attenuation_at_top=0.1)
    with pytest.raises(ValueError, match="attenuation_at_top"):
        batch.load_config(path)


def test_paths_are_relative_to_the_config_file(tmp_path, monkeypatch):
    path = _corpus(tmp_path)
    monkeypatch.chdir(tmp_path.parent)
    assert batch.load_config(path).paths["audio"] == (tmp_path / "wav").resolve()


# ---------------------------------------------------------------- 棚卸し

def test_inventory_gives_one_row_per_name_with_reason(tmp_path):
    path = _corpus(tmp_path, names=("s1_a", "s1_b", "s1_c", "s1_d", "s1_e"))
    (tmp_path / "tg" / "s1_b.TextGrid").unlink()
    _grid(tmp_path / "tg" / "s9_z.TextGrid")
    (tmp_path / "wav" / "s1_c.wav").write_text("broken")
    data = (tmp_path / "wav" / "s1_d.wav").read_bytes()
    (tmp_path / "wav" / "s1_d.wav").write_bytes(data[: len(data) // 2])
    (tmp_path / "wav" / "sub").mkdir()
    _wav(tmp_path / "wav" / "sub" / "s1_e.wav")
    got = {r["file"]: r["status"] for r in batch.inventory(batch.load_config(path))}
    assert got == {"s1_a": "ok", "s1_b": "no_textgrid", "s1_c": "unreadable",
                   "s1_d": "truncated", "s1_e": "duplicate", "s9_z": "no_audio"}


def test_inventory_matches_nfd_and_nfc_names(tmp_path):
    path = _corpus(tmp_path, names=())
    _wav(tmp_path / "wav" / unicodedata.normalize("NFD", "s1_が.wav"))
    _grid(tmp_path / "tg" / unicodedata.normalize("NFC", "s1_が.TextGrid"))
    rows = batch.inventory(batch.load_config(path))
    assert [r["status"] for r in rows] == ["ok"]


# ---------------------------------------------------------------- 全体

def test_every_input_has_one_status_row_and_every_interval_is_accounted(tmp_path):
    path = _corpus(tmp_path)
    _wav(tmp_path / "wav" / "s3_short.wav", dur=0.02)
    write_textgrid(tmp_path / "tg" / "s3_short.TextGrid", TextGrid(0.0, 0.02, [
        Tier("phones", "IntervalTier", 0.0, 0.02, [Interval(0.0, 0.02, "a")])]))
    rep = batch.run_batch(batch.load_config(path))
    assert rep.tally() == {"done": 3, "failed": 1}
    failed = [r for r in rep.status if r["status"] == "failed"]
    assert failed[0]["stage"] == "f0" and "150 Hz" in failed[0]["reason"]
    status = _read(tmp_path / "out" / "status.csv")
    assert len(status) == 4
    long, excluded = _read(tmp_path / "out" / "long.csv"), _read(tmp_path / "out" / "excluded.csv")
    tokens = {(r["file"], r["interval"]) for r in long}
    assert len(tokens) + len(excluded) == 3 * 3
    assert {r["measure"] for r in long} == {"f0", "intensity"}
    assert not (tmp_path / "out" / "INCOMPLETE").exists()


def test_textgrid_with_issue_is_held(tmp_path):
    path = _corpus(tmp_path)
    grid = tmp_path / "tg" / "s1_a.TextGrid"
    grid.write_text(grid.read_text(encoding="utf-8").replace('"a"', '"a "'), encoding="utf-8")
    rep = batch.run_batch(batch.load_config(path))
    held = [r for r in rep.status if r["status"] == "held"]
    assert held[0]["file"] == "s1_a" and held[0]["stage"] == "check"


def test_only_the_stages_that_depend_on_a_change_are_redone(tmp_path):
    path = _corpus(tmp_path)
    cfg = batch.load_config(path)
    assert _computed(batch.run_batch(cfg)) == {"f0": 3, "intensity": 3, "table": 3}
    assert _computed(batch.run_batch(cfg)) == {"f0": 0, "intensity": 0, "table": 0}
    cfg.table["min_valid"] = 0.9
    assert _computed(batch.run_batch(cfg)) == {"f0": 0, "intensity": 0, "table": 3}
    cfg.intensity["pitch_floor"] = 75
    assert _computed(batch.run_batch(cfg)) == {"f0": 0, "intensity": 3, "table": 3}
    cfg.f0["pitch_floor"] = 60
    assert _computed(batch.run_batch(cfg)) == {"f0": 3, "intensity": 0, "table": 3}
    _wav(tmp_path / "wav" / "s1_a.wav", 180)
    assert _computed(batch.run_batch(cfg)) == {"f0": 1, "intensity": 1, "table": 1}
    (tmp_path / "wav" / "s1_b.wav").unlink()
    rep = batch.run_batch(cfg)
    assert rep.tally() == {"done": 2, "held": 1}
    assert {r["file"] for r in _read(tmp_path / "out" / "long.csv")} == {"s1_a", "s2_a"}


def test_broken_cache_file_is_recomputed(tmp_path):
    cfg = batch.load_config(_corpus(tmp_path))
    batch.run_batch(cfg)
    (tmp_path / "work" / "f0" / "s1_a.json").write_text('{"key": "ab')
    assert batch.run_batch(cfg).counts["f0"] == {"computed": 1, "reused": 2, "failed": 0}


def test_resumed_run_gives_the_same_table(tmp_path, monkeypatch):
    cfg = batch.load_config(_corpus(tmp_path))
    batch.run_batch(cfg)
    expected = (tmp_path / "out" / "long.csv").read_bytes()
    cfg.paths["work"] = tmp_path / "work2"
    original, calls = batch._one_track, []

    def interrupted(stage, *args):
        calls.append(stage)
        if len(calls) == 5:                       # f0 を3件、intensity を1件終えたところ
            raise KeyboardInterrupt
        return original(stage, *args)

    monkeypatch.setattr(batch, "_one_track", interrupted)
    with pytest.raises(KeyboardInterrupt):
        batch.run_batch(cfg)
    assert (tmp_path / "out" / "INCOMPLETE").exists()
    monkeypatch.setattr(batch, "_one_track", original)
    assert _computed(batch.run_batch(cfg)) == {"f0": 0, "intensity": 2, "table": 3}
    assert (tmp_path / "out" / "long.csv").read_bytes() == expected


def test_parallel_run_gives_the_same_table(tmp_path):
    cfg = batch.load_config(_corpus(tmp_path))
    batch.run_batch(cfg, workers=1)
    expected = (tmp_path / "out" / "long.csv").read_bytes()
    cfg.paths["work"] = tmp_path / "work2"
    assert _computed(batch.run_batch(cfg, workers=2))["f0"] == 3
    assert (tmp_path / "out" / "long.csv").read_bytes() == expected


# ---------------------------------------------------------------- Praat の一括処理

@needs_praat
def test_praat_batch_matches_one_by_one(tmp_path):
    files = []
    for k, name in enumerate(("a.wav", "日本語 の名前.wav")):
        _wav(tmp_path / name, 120 + 30 * k)
        files.append(str(tmp_path / name))
    tracks, failures, _ = batch.praat_f0_batch(files, "filtered_ac")
    assert not failures
    for f in files:
        one = measure.measure_f0(f, backend="praat_cli", method="filtered_ac")
        np.testing.assert_array_equal(tracks[f].times, one.times)
        np.testing.assert_array_equal(tracks[f].f0, one.f0)


@needs_praat
def test_praat_batch_records_a_failure_and_goes_on(tmp_path, monkeypatch):
    for name in ("a.wav", "c.wav"):
        _wav(tmp_path / name)
    (tmp_path / "b.wav").write_text("not a wav file")
    files = [str(tmp_path / n) for n in ("a.wav", "b.wav", "c.wav")]
    run, commands = batch.subprocess.run, []

    def spy(cmd, **kw):
        commands.append(cmd)
        return run(cmd, **kw)

    monkeypatch.setattr(batch.subprocess, "run", spy)
    tracks, failures, _ = batch.praat_f0_batch(files, "raw_ac")
    assert sorted(tracks) == [files[0], files[2]]
    assert list(failures) == [files[1]] and failures[files[1]].startswith("Error")
    launches = [c for c in commands if "--run" in c]
    assert len(launches) == 2                       # 失敗の次のファイルから起動し直す
    assert all("--FULL-TRUST" not in c for c in launches)


@needs_praat
def test_praat_backend_through_run_batch(tmp_path):
    cfg = batch.load_config(_corpus(tmp_path, backend="praat_cli", method="filtered_ac"))
    cfg.run["files_per_launch"] = 2
    rep = batch.run_batch(cfg)
    assert rep.tally() == {"done": 3} and rep.counts["f0"]["computed"] == 3
    cfg.run["files_per_launch"] = 1                 # 起動のしかたは鍵に入らない
    assert batch.run_batch(cfg).counts["f0"] == {"computed": 0, "reused": 3, "failed": 0}
