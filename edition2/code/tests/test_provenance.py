"""speechpipe.provenance のテスト（第19章）。Git の操作は、一時フォルダの中の使い捨てのリポジトリだけで行う。"""
import json
import os
import shutil
import subprocess

import pytest

from speechpipe import provenance as pv
from speechpipe.timing import write_table


def _table(path, rows, header=None):
    write_table(path, rows, header or {"settings": "{}"})
    return path


# ---------------------------------------------------------------- 環境と指紋

def test_environment_record_has_versions_and_no_home_path():
    rec = pv.environment_record()
    assert rec["python"] and rec["pkg.numpy"]
    assert rec["praat.bundled"]
    assert os.path.expanduser("~") not in json.dumps(rec)


def test_environment_record_marks_missing_package():
    rec = pv.environment_record(packages=("no-such-package-xyz",))
    assert rec["pkg.no-such-package-xyz"] == ""


def test_diff_environments_reports_only_differences():
    assert pv.diff_environments({"python": "3.11", "a": "1"}, {"python": "3.14", "a": "1"}) == [
        ("python", "3.11", "3.14")]


def test_fingerprint_ignores_key_order_but_not_number_type():
    a = pv.settings_fingerprint({"floor": 75, "ceiling": 500})
    assert a == pv.settings_fingerprint({"ceiling": 500, "floor": 75})
    assert a != pv.settings_fingerprint({"floor": 75.0, "ceiling": 500})
    assert a != pv.settings_fingerprint({"floor": 50, "ceiling": 500})


# ---------------------------------------------------------------- manifest

def test_manifest_uses_relative_paths_and_detects_changes(tmp_path):
    (tmp_path / "wav").mkdir()
    a = tmp_path / "wav" / "a.wav"
    a.write_bytes(b"abc")
    b = tmp_path / "long.csv"
    b.write_text("x\n1\n")
    man = pv.make_manifest(tmp_path, [a], [b], {"floor": 75})
    assert [r["path"] for r in man["inputs"]] == ["wav/a.wav"]
    assert str(tmp_path) not in json.dumps(man)
    assert pv.check_manifest(man, tmp_path) == []
    a.write_bytes(b"abd")
    b.unlink()
    assert pv.check_manifest(man, tmp_path) == [
        ("changed", "wav/a.wav", ""), ("missing", "long.csv", "")]


def test_manifest_rejects_files_outside_root(tmp_path):
    outside = tmp_path / "x.wav"
    outside.write_bytes(b"1")
    (tmp_path / "root").mkdir()
    with pytest.raises(ValueError):
        pv.make_manifest(tmp_path / "root", [outside])


def test_check_manifest_reports_environment_change(tmp_path):
    man = pv.make_manifest(tmp_path, [])
    man["environment"]["pkg.numpy"] = "0.0"
    problems = pv.check_manifest(man, tmp_path)
    assert [(k, i) for k, i, _ in problems] == [("environment", "pkg.numpy")]


# ---------------------------------------------------------------- コードの状態

@pytest.mark.skipif(shutil.which("git") is None, reason="git が無い")
def test_code_state_tracks_commit_dirty_and_tag(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert pv.code_state(tmp_path) == {"commit": None, "dirty": None, "tag": None}

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c",
                        "user.email=t@example.com", *args], check=True, capture_output=True)

    git("init")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-m", "first")
    git("tag", "-a", "v1", "-m", "v1")
    state = pv.code_state(tmp_path)
    assert len(state["commit"]) == 40 and state["dirty"] is False and state["tag"] == "v1"
    (tmp_path / "a.py").write_text("x = 2\n")
    state = pv.code_state(tmp_path)
    assert state["dirty"] is True and state["tag"] == "v1"     # タグがあっても中身は変わりうる


# ---------------------------------------------------------------- 表の照合

def test_read_table_separates_header(tmp_path):
    p = _table(tmp_path / "t.csv", [{"file": "a", "value": 1.5}],
               {"settings": '{"a": 1}', "engine": "x"})
    header, rows = pv.read_table(p)
    assert header == {"settings": '{"a": 1}', "engine": "x"}
    assert rows == [{"file": "a", "value": "1.500000"}]


def test_compare_tables_counts_differences_and_missing(tmp_path):
    base = [{"file": "a", "measure": "f0", "value": 100.0},
            {"file": "b", "measure": "f0", "value": float("nan")},
            {"file": "c", "measure": "f0", "value": 120.0}]
    other = [{"file": "a", "measure": "f0", "value": 100.5},
             {"file": "b", "measure": "f0", "value": 90.0},
             {"file": "d", "measure": "f0", "value": 1.0}]
    a, b = _table(tmp_path / "a.csv", base), _table(tmp_path / "b.csv", other)
    res = pv.compare_tables(a, b, ["file", "measure"])
    assert res.only_a == [("c", "f0")] and res.only_b == [("d", "f0")]
    assert res.groups["f0"] == {"n": 2, "differ": 1, "missing_changed": 1, "max_abs": 0.5}
    assert not res.same
    assert pv.compare_tables(a, a, ["file", "measure"]).same
    assert pv.compare_tables(a, b, ["file", "measure"], tol=1.0).groups["f0"]["differ"] == 0


def test_compare_tables_tolerance_per_group(tmp_path):
    a = _table(tmp_path / "a.csv", [{"file": "a", "measure": "f0", "value": 100.0},
                                    {"file": "a", "measure": "f2", "value": 1500.0}])
    b = _table(tmp_path / "b.csv", [{"file": "a", "measure": "f0", "value": 100.5},
                                    {"file": "a", "measure": "f2", "value": 1500.5}])
    res = pv.compare_tables(a, b, ["file", "measure"], tol={"f2": 1.0})
    assert res.groups["f0"]["differ"] == 1 and res.groups["f2"]["differ"] == 0


def test_time_grid_recovers_start_and_step():
    grid = pv.time_grid([0.02, 0.03, 0.04, 0.05])
    assert grid["n"] == 4 and grid["x1"] == 0.02 and grid["dx"] == pytest.approx(0.01)
    with pytest.raises(ValueError):
        pv.time_grid([0.0, 0.01, 0.03])
    with pytest.raises(ValueError):
        pv.time_grid([0.0])


def test_compare_tables_rejects_duplicate_keys(tmp_path):
    a = _table(tmp_path / "a.csv", [{"file": "a", "measure": "f0", "value": 1.0}] * 2)
    with pytest.raises(ValueError):
        pv.compare_tables(a, a, ["file", "measure"])


# ---------------------------------------------------------------- 来歴のまとめと文章

def test_distinct_provenance_ignores_file_name_and_time():
    p = {"method": "raw_ac", "audio": "a.wav", "elapsed_s": 0.1}
    groups = pv.distinct_provenance([p, p | {"audio": "b.wav", "elapsed_s": 0.2},
                                     p | {"method": "raw_cc"}])
    assert [n for _, n in groups] == [2, 1]


def test_describe_f0_uses_recorded_values():
    prov = {"method": "raw_ac", "engine": "parselmouth 0.4.7 (Praat 6.1.38)",
            "param.time_step": 0.0, "param.pitch_floor": 75.0, "param.pitch_ceiling": 500.0,
            "param.voicing_threshold": 0.45}
    ja, en = pv.describe_f0(prov), pv.describe_f0(prov, "en")
    for text in (ja, en):
        assert "Parselmouth 0.4.7 (Praat 6.1.38)" in text and "75 Hz" in text and "500 Hz" in text
    assert "raw autocorrelation" in en
    with pytest.raises(ValueError):
        pv.describe_f0(prov, "fr")


# ---------------------------------------------------------------- 公開前の点検

def test_release_check_finds_audio_paths_and_missing_files(tmp_path):
    (tmp_path / "a.WAV").write_bytes(b"x")
    (tmp_path / "a.TextGrid").write_text("x", encoding="utf-16")
    (tmp_path / "log.txt").write_text("read " + "/Users/" + "taro/data/a.wav", encoding="utf-8")
    (tmp_path / "win.json").write_text(json.dumps({"p": "C:\\" + "Users\\taro\\a.wav"}))
    (tmp_path / "ok.py").write_text('PATTERN = "/Users/|/home/"\n')
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "x.wav").write_bytes(b"x")
    got = pv.release_check(tmp_path)
    assert ("audio", "a.WAV") in got and ("annotation", "a.TextGrid") in got
    assert {p for k, p in got if k == "home_path"} == {"log.txt", "win.json"}
    assert ("no_readme", "") in got and ("no_license", "") in got
    assert not any(p.startswith(".git") for _, p in got)


def test_release_check_clean_folder(tmp_path):
    (tmp_path / "README.md").write_text("説明\n", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("MIT\n")
    (tmp_path / "values.csv").write_text("file,value\na,1\n")
    assert pv.release_check(tmp_path) == []
