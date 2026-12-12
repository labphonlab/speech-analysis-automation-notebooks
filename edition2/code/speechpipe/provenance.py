"""来歴の記録と、出し直しの照合、公開前の点検（第19章）。

方針:
- 来歴には、値に影響するもの（入力の中身、設定、版、コード）を入れる。
- 公開することを前提に、利用者名の入った絶対パスや機械の名前は入れない。
  ファイルの場所は、基点のフォルダからの相対パスで記録する。
- 記録は読むだけで作る。Git の作業フォルダや、入力のファイルを書き換えない。

設定の指紋とファイルのハッシュは、第11章の batch.stage_key と batch.file_hash を使う。
"""
from __future__ import annotations

import csv
import json
import platform
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path

from . import measure
from .batch import file_hash, stage_key

PACKAGES = ("praat-parselmouth", "numpy", "scipy", "pandas", "soundfile", "PyYAML")


# ---------------------------------------------------------------- 環境とコード

def environment_record(praat_path: str | None = None, packages=PACKAGES) -> dict:
    """実際に動いている環境の版を返す。入っていないものは空文字にする。"""
    rec = {"python": platform.python_version(), "platform": platform.platform()}
    for name in packages:
        try:
            rec[f"pkg.{name}"] = metadata.version(name)
        except metadata.PackageNotFoundError:
            rec[f"pkg.{name}"] = ""
    try:
        import parselmouth
        rec["praat.bundled"] = parselmouth.PRAAT_VERSION
    except ImportError:
        rec["praat.bundled"] = ""
    praat = praat_path or measure.find_praat()
    rec["praat.cli"] = measure.praat_version(praat) if praat else ""
    try:
        import soundfile
        rec["libsndfile"] = soundfile.__libsndfile_version__
    except (ImportError, OSError):
        rec["libsndfile"] = ""
    return rec


def diff_environments(a: dict, b: dict) -> list[tuple[str, str, str]]:
    """値の違う項目を (項目, a の値, b の値) で返す。片方に無い項目は空文字。"""
    return [(k, a.get(k, ""), b.get(k, "")) for k in sorted(set(a) | set(b))
            if a.get(k, "") != b.get(k, "")]


def code_state(path=".") -> dict:
    """path を含む Git の作業フォルダの、コミット、未コミットの変更の有無、タグ。

    Git の管理下に無ければ（git が無い場合も）すべて None にする。読むだけで、何も変えない。
    """
    def git(*args):
        try:
            r = subprocess.run(["git", "--no-optional-locks", "-C", str(path), *args],
                               capture_output=True, text=True, timeout=60)
        except FileNotFoundError:
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "dirty": None, "tag": None}
    return {"commit": commit, "dirty": bool(git("status", "--porcelain")),
            "tag": git("describe", "--tags", "--exact-match", "HEAD")}


def time_grid(times) -> dict:
    """フレームの時刻の並びから、最初の時刻 x1、間隔 dx、数 n を返す（第4章の時間座標）。

    間隔が一定でなければ ValueError。時刻を作り直した配列を記録しないための確認でもある。
    """
    n = len(times)
    if n < 2:
        raise ValueError("at least two frames are needed")
    dx = (float(times[-1]) - float(times[0])) / (n - 1)
    if any(abs((float(b) - float(a)) - dx) > 1e-9 for a, b in zip(times[:-1], times[1:])):
        raise ValueError("frame times are not evenly spaced")
    return {"x1": float(times[0]), "dx": dx, "n": n}


def settings_fingerprint(settings: dict, length: int = 12) -> str:
    """設定の指紋。キーの順序によらない。75 と 75.0 は別の指紋になる。"""
    return stage_key(settings=settings)[:length]


# ---------------------------------------------------------------- ファイルの一覧（manifest）

def file_records(paths, root) -> list[dict]:
    """基点 root からの相対パス、大きさ、SHA-256 の一覧。root の外のファイルは ValueError。"""
    root = Path(root).resolve()
    out = [{"path": Path(p).resolve().relative_to(root).as_posix(),
            "bytes": Path(p).stat().st_size, "sha256": file_hash(p)} for p in paths]
    return sorted(out, key=lambda r: r["path"])


def make_manifest(root, inputs, outputs=(), settings: dict | None = None,
                  praat_path: str | None = None, code_dir=None) -> dict:
    """1回の実行の記録を作る。code_dir を省くと root を調べる。"""
    settings = settings or {}
    return {"created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "environment": environment_record(praat_path),
            "code": code_state(code_dir or root),
            "settings": settings, "settings_fingerprint": settings_fingerprint(settings),
            "inputs": file_records(inputs, root), "outputs": file_records(outputs, root)}


def check_manifest(manifest: dict, root, praat_path: str | None = None) -> list[tuple[str, str, str]]:
    """記録と今の状態を比べ、(種類, 項目, 詳しいこと) の一覧を返す。空なら違いが無い。

    種類は missing（ファイルが無い）、changed（中身が違う）、environment（版が違う）。
    """
    problems = []
    for rec in manifest["inputs"] + manifest["outputs"]:
        p = Path(root) / rec["path"]
        if not p.is_file():
            problems.append(("missing", rec["path"], ""))
        elif file_hash(p) != rec["sha256"]:
            problems.append(("changed", rec["path"], ""))
    now = environment_record(praat_path)
    problems += [("environment", k, f"{a} -> {b}")
                 for k, a, b in diff_environments(manifest["environment"], now)]
    return problems


# ---------------------------------------------------------------- 表の照合

def read_table(path) -> tuple[dict, list[dict]]:
    """先頭の「# 名前,値」の行を来歴として分け、残りを表として読む。値は文字列のまま。"""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    n = 0
    while n < len(rows) and rows[n] and rows[n][0].startswith("# "):
        n += 1
    header = {r[0][2:]: r[1] if len(r) > 1 else "" for r in rows[:n]}
    if n == len(rows):
        return header, []
    return header, [dict(zip(rows[n], r)) for r in rows[n + 1:]]


@dataclass
class Comparison:
    only_a: list        # a にしか無い行の鍵
    only_b: list
    groups: dict        # 群 -> {"n", "differ", "missing_changed", "max_abs"}

    @property
    def same(self) -> bool:
        return not (self.only_a or self.only_b) and all(
            g["differ"] == 0 and g["missing_changed"] == 0 for g in self.groups.values())


def compare_tables(a, b, keys, group: str = "measure", value: str = "value",
                   tol: float | dict = 0.0) -> Comparison:
    """2つの表を、keys の列で行を対応させて比べる。

    値の欄が空の行は欠測。片方だけが欠測なら missing_changed に数える。
    差の絶対値が tol を超えた行を differ に数える。単位の違う測定が混ざる表では、
    tol に {群の名前: 許容幅} の辞書を渡す（辞書に無い群は 0）。keys が重複していれば ValueError。
    """
    def index(path):
        out = {}
        for r in read_table(path)[1]:
            k = tuple(r[c] for c in keys)
            if k in out:
                raise ValueError(f"duplicate key in {Path(path).name}: {k}")
            out[k] = r
        return out

    ia, ib = index(a), index(b)
    groups: dict[str, dict] = {}
    for k in [k for k in ia if k in ib]:
        g = groups.setdefault(ia[k].get(group, ""),
                              {"n": 0, "differ": 0, "missing_changed": 0, "max_abs": 0.0})
        g["n"] += 1
        x, y = ia[k][value], ib[k][value]
        if x == "" or y == "":
            g["missing_changed"] += x != y
            continue
        d = abs(float(x) - float(y))
        g["differ"] += d > (tol.get(ia[k].get(group, ""), 0.0) if isinstance(tol, dict) else tol)
        g["max_abs"] = max(g["max_abs"], d)
    return Comparison([k for k in ia if k not in ib], [k for k in ib if k not in ia], groups)


# ---------------------------------------------------------------- 測定の来歴をまとめる

def distinct_provenance(provenances, ignore=("audio", "elapsed_s")) -> list[tuple[dict, int]]:
    """同じ内容の来歴をまとめて、(来歴, 件数) を返す。2組以上あれば条件が混ざっている。"""
    seen: dict[str, list] = {}
    for p in provenances:
        p = {k: v for k, v in p.items() if k not in ignore}
        seen.setdefault(json.dumps(p, sort_keys=True), [p, 0])[1] += 1
    return [(p, n) for p, n in seen.values()]


def work_provenance(work, stage: str, stems) -> list[dict]:
    """第11章の中間結果 work/<stage>/<名前>.json から、測定時の来歴を集める。"""
    return [json.loads((Path(work) / stage / f"{s}.json").read_text(encoding="utf-8"))["provenance"]
            for s in stems]


_METHODS = {"raw_ac": ("生の自己相関法（raw autocorrelation）", "raw autocorrelation"),
            "raw_cc": ("生の相互相関法（raw cross-correlation）", "raw cross-correlation"),
            "filtered_ac": ("濾波自己相関法（filtered autocorrelation）",
                            "filtered autocorrelation")}


def describe_f0(provenance: dict, lang: str = "ja") -> str:
    """measure_f0 の来歴から、方法の節に書く文を作る。値の書き写しを避けるためのもの。"""
    p = provenance
    ja, en = _METHODS[p["method"]]
    engine = p["engine"].replace("parselmouth", "Parselmouth")
    step = p["param.time_step"]
    floor, ceiling = p["param.pitch_floor"], p["param.pitch_ceiling"]
    voicing = p["param.voicing_threshold"]
    if lang == "ja":
        return (f"F0 は {engine} の{ja}で測定した（時間刻み"
                f"{'は自動' if step == 0 else f' {step:g} s'}、pitch floor {floor:g} Hz、"
                f"上限 {ceiling:g} Hz、voicing threshold {voicing:g}）。")
    if lang != "en":
        raise ValueError("lang must be 'ja' or 'en'")
    return (f"F0 was measured with the {en} method in {engine} "
            f"(time step: {'automatic' if step == 0 else f'{step:g} s'}; "
            f"pitch floor: {floor:g} Hz; pitch ceiling: {ceiling:g} Hz; "
            f"voicing threshold: {voicing:g}).")


# ---------------------------------------------------------------- 公開前の点検

_AUDIO = {".wav", ".flac", ".mp3", ".m4a", ".aif", ".aiff", ".ogg", ".mp4", ".mov"}
_TEXT = {".csv", ".tsv", ".json", ".yaml", ".yml", ".txt", ".md", ".py", ".r", ".praat",
         ".textgrid", ".ipynb", ".log", ".toml", ".cfg", ".sh"}
_HOME = re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\{1,2}Users\\{1,2})[\w.\-]+")
_SKIP = {".git", ".venv", "__pycache__"}


def release_check(folder) -> list[tuple[str, str]]:
    """公開するフォルダを調べ、(種類, 相対パス) の一覧を返す。空でも公開してよいとは限らない。

    audio（音声・映像）、annotation（TextGrid）、home_path（利用者のフォルダの絶対パス）、
    no_readme、no_license を数える。Git の履歴、画像や PDF の中身、氏名は調べない。
    """
    folder = Path(folder)
    found, names = [], []
    for p in sorted(folder.rglob("*")):
        rel = p.relative_to(folder)
        if not p.is_file() or _SKIP & set(rel.parts):
            continue
        names.append(rel.name.upper())
        suffix = p.suffix.lower()
        if suffix in _AUDIO:
            found.append(("audio", rel.as_posix()))
        if suffix == ".textgrid":
            found.append(("annotation", rel.as_posix()))
        if suffix in _TEXT:
            raw = p.read_bytes()
            enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8"
            if _HOME.search(raw.decode(enc, errors="replace")):
                found.append(("home_path", rel.as_posix()))
    for kind, stem in (("no_readme", "README"), ("no_license", "LICENSE")):
        if not any(n.startswith(stem) for n in names):
            found.append((kind, ""))
    return found
