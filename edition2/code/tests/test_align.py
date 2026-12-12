"""speechpipe.align のテスト。MFA も Whisper のモデルも無い環境で通る。"""
import csv
import json
import os
import zipfile

import numpy as np
import pytest

from speechpipe.align import (boundary_rows, corpus_report, evaluate_boundaries, mfa_align_command,
                              mfa_env, model_info, pronunciations, read_draft, read_mfa_boundaries,
                              run_align, shift_boundaries, transcribe_draft, unknown_intervals,
                              write_corpus, write_draft)
from speechpipe.textgrid import Interval, TextGrid, Tier


@pytest.fixture
def dictionary(tmp_path):
    path = tmp_path / "ja.dict"
    path.write_text("ビル\t0.99\t0.03\t1.5\t0.9\tbʲ i ɾ ɯ\n"
                    "と\tt o\n"
                    "き\t0.26\t0.1\t1.0\t1.0\tc\n"
                    "き\t0.99\t0.1\t1.0\t1.0\tc i\n", encoding="utf-8")
    return path


def grid(phones, end=1.0):
    ends = [t for t, _ in phones[1:]] + [end]
    items = [Interval(a, b, x) for (a, x), b in zip(phones, ends)]
    return TextGrid(0.0, end, [Tier("phones", "IntervalTier", 0.0, end, items)])


AUTO = [(0.0, ""), (0.2, "bʲ"), (0.27, "i"), (0.36, "ɾ"), (0.40, "ɯ"), (0.48, "")]


def test_pronunciations_keep_variants(dictionary):
    found = pronunciations(dictionary, ["き", "ビル", "ない"])
    assert found == {"ビル": ["bʲ i ɾ ɯ"], "き": ["c", "c i"]}


def test_write_corpus_only_takes_checked_rows(tmp_path):
    for name in ("a.wav", "b.wav"):
        (tmp_path / name).write_bytes(b"RIFF")
    rows = [{"speaker": "S01", "audio": tmp_path / "a.wav", "words": "ビル　と", "checked": "AB"},
            {"speaker": "S01", "audio": tmp_path / "b.wav", "words": "ビル と", "checked": ""}]
    written, skipped = write_corpus(rows, tmp_path / "corpus")
    assert [p.name for p in written] == ["a.wav"]
    # 全角の空白も区切りとして扱う
    assert (tmp_path / "corpus/S01/a.lab").read_text(encoding="utf-8") == "ビル と\n"
    assert [s["reason"] for s in skipped] == ["未確認"]


def test_corpus_report_finds_oov_and_missing_pairs(tmp_path, dictionary):
    folder = tmp_path / "corpus/S01"
    folder.mkdir(parents=True)
    (folder / "a.wav").write_bytes(b"x")
    (folder / "a.lab").write_text("ビル と ほげ\n", encoding="utf-8")
    (folder / "b.wav").write_bytes(b"x")
    (folder / "c.lab").write_text("ビルと\n", encoding="utf-8")      # 分かち書きしていない
    report = corpus_report(tmp_path / "corpus", dictionary)
    assert report["files"] == 1
    assert report["wav_without_lab"] == ["S01/b"]
    assert report["lab_without_wav"] == ["S01/c"]
    assert set(report["oov"]) == {"ほげ", "ビルと"}


def test_command_always_cleans_and_skips_tokenization(tmp_path):
    cmd = mfa_align_command("mfa", "c", "d", "m", "o", "t", reference="ref", command="align_legacy")
    assert cmd[1] == "align_legacy"
    assert "--clean" in cmd and "--no_tokenization" in cmd
    assert cmd[cmd.index("--reference_directory") + 1] == "ref"
    assert "--config_path" not in cmd


def test_mfa_env_puts_the_mfa_folder_first(tmp_path):
    env = mfa_env(tmp_path / "bin" / "mfa", tmp_path / "root")
    assert env["PATH"].startswith(str((tmp_path / "bin").resolve()))
    assert env["MFA_ROOT_DIR"] == str((tmp_path / "root").resolve())


def test_model_info_reads_meta_without_unpacking(tmp_path):
    path = tmp_path / "m.zip"
    meta = {"version": "3.0", "phones": ["a", "i"], "language": "japanese",
            "train_date": "2024-02-08 02:27:14", "features": {"frame_shift": 10, "dither": 1}}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("japanese_mfa/meta.json", json.dumps(meta))
    info = model_info(path)
    assert (info["version"], info["n_phones"], info["frame_shift_ms"], info["dither"]) == ("3.0", 2, 10, 1)
    assert info["train_date"] == "2024-02-08" and len(info["sha256"]) == 64


def test_unknown_intervals():
    assert unknown_intervals(grid([(0.0, "spn"), (0.5, "")])) == [(0.0, 0.5)]


def test_planted_shifts_come_back_as_auto_minus_reference():
    auto = grid(AUTO)
    ref = shift_boundaries(auto, {0.2: -15, 0.36: +10})
    rows = boundary_rows(ref, auto)
    diffs = [round(r["diff_ms"], 6) for r in rows]
    assert diffs == [15.0, 0.0, -10.0, 0.0, 0.0]
    s = evaluate_boundaries(rows)
    assert (s["n"], s["n_missing"]) == (5, 0)
    assert s["within_10ms_pct"] == pytest.approx(80.0)


def test_label_mismatch_is_counted_not_dropped():
    auto = grid(AUTO)
    ref = grid(AUTO)
    ref.tiers[0].items[1].text = "b"
    rows = boundary_rows(ref, auto)
    assert sum(np.isnan(r["diff_ms"]) for r in rows) == 2
    assert evaluate_boundaries(rows)["within_20ms_pct"] == pytest.approx(60.0)  # 分母は全5境界
    mapped = boundary_rows(ref, auto, mapping={"bʲ": "b"})
    assert not any(np.isnan(r["diff_ms"]) for r in mapped)


def test_shift_that_collapses_an_interval_is_refused():
    with pytest.raises(ValueError):
        shift_boundaries(grid(AUTO), {0.36: +40})


def test_mfa_boundary_sign_is_flipped(tmp_path):
    path = tmp_path / "b.csv"
    path.write_text("boundary_error,reference_boundary,test_boundary\n-0.015,0.185,0.2\n",
                    encoding="utf-8")
    assert read_mfa_boundaries(path)[0]["diff_ms"] == pytest.approx(15.0)


def test_draft_needs_a_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        transcribe_draft([], tmp_path / "small")


def test_draft_is_unchecked_until_every_line_is_signed(tmp_path):
    base = {"start_s": 0, "end_s": 1, "asr_text": "x", "avg_logprob": -0.3,
            "no_speech_prob": 0.1, "temperature": 0.0}
    rows = [{**base, "file": "a.wav", "words": "雨 の", "checked": "AB"},
            {**base, "file": "a.wav", "words": "朝", "checked": "AB"},
            {**base, "file": "b.wav", "words": "朝", "checked": "AB"},
            {**base, "file": "b.wav", "words": "窓", "checked": ""}]
    write_draft(tmp_path / "d.csv", rows)
    assert next(csv.DictReader(open(tmp_path / "d.csv", encoding="utf-8")))["file"] == "a.wav"
    out = read_draft(tmp_path / "d.csv", tmp_path, "S01")
    assert [(o["words"], o["checked"]) for o in out] == [("雨 の 朝", "AB"), ("朝 窓", "")]


@pytest.mark.skipif(os.name == "nt", reason="sh の代役を使う")
def test_run_align_passes_absolute_paths(tmp_path, monkeypatch):
    """作業用のフォルダを相対パスで渡すと MFA 3.4.1 は失敗するので、絶対パスに直してから渡す。"""
    mfa = tmp_path / "mfa"                      # 版を答えて、何もせずに終わる代役
    mfa.write_text('#!/bin/sh\n[ "$1" = version ] && echo 0.0\nexit 0\n', encoding="utf-8")
    mfa.chmod(0o755)
    (tmp_path / "c" / "S01").mkdir(parents=True)
    (tmp_path / "c" / "S01" / "a.lab").write_text("と\n", encoding="utf-8")
    (tmp_path / "d.dict").write_text("と\tt o\n", encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as z:
        z.writestr("m/meta.json", json.dumps({"version": "0"}))
    monkeypatch.chdir(tmp_path)
    prov = run_align(mfa, "c", "d.dict", "m.zip", "out", "tmp")
    temp = prov["command"][prov["command"].index("--temporary_directory") + 1]
    assert os.path.isabs(temp) and all(os.path.isabs(p) for p in prov["command"][2:6])
    assert prov["missing"] == ["S01/a.lab"]
