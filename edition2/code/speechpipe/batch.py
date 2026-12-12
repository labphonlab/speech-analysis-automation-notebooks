"""多数のファイルを回す処理（第11章）: 棚卸し・設定・並列化・Praat の一括処理・再開。

方針:
- 入力1件（拡張子を除いたファイル名）につき、状態の記録を必ず1行残す。黙って減らさない。
- 設定は config.yaml の1か所に置く。知らないキーがあれば止める（綴り間違いを通さない）。
- 工程ごとの中間結果に「鍵」を付ける。鍵は入力の中身・設定・エンジンの版・コードから作る。
  鍵が一致する結果だけを使い回すので、何を変えたかに応じて、必要な工程だけがやり直される。
- 中間結果は一時ファイルに書いてから置き換える。途中で止めても、書きかけは結果にならない。
- Praat には測定だけをさせ、標準出力で受け取る。--FULL-TRUST は付けない。

工程は check（TextGrid の検査）→ f0・intensity（時系列）→ table（区間の表）である。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import tempfile
import unicodedata
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from . import intervals, measure, textgrid, timing
from .intervals import TierSpec, check_textgrid, summarize_interval
from .textgrid import read_textgrid
from .timing import durations, write_table

# ---------------------------------------------------------------- 設定

_F0_KEYS = {"backend", "method", "time_step"} | set(measure.DEFAULTS["filtered_ac"])
SECTIONS = {
    "paths": {"audio", "textgrid", "work", "out", "praat"},
    "files": {"speaker_pattern", "sample_rate", "channels"},
    "f0": _F0_KEYS,
    "intensity": {"pitch_floor", "time_step"},
    "table": {"tier", "labels", "how", "min_valid"},
    "run": {"workers", "files_per_launch"},      # 速さだけを変える。鍵には入れない
}
UNITS = {"f0": "Hz", "intensity": "dB"}


@dataclass
class Config:
    paths: dict
    files: dict
    f0: dict
    intensity: dict
    table: dict
    run: dict

    def settings(self) -> dict:
        """値に影響する設定だけ（パスと実行のしかたは含めない）。"""
        return {"files": self.files, "f0": self.f0, "intensity": self.intensity,
                "table": self.table}


def load_config(path) -> Config:
    """config.yaml を読む。相対パスは、設定ファイルのあるフォルダから解決する。"""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = [k for k in raw if k not in SECTIONS]
    for name, keys in SECTIONS.items():
        unknown += [f"{name}.{k}" for k in (raw.get(name) or {}) if k not in keys]
    if unknown:
        raise ValueError(f"unknown keys in {path.name}: {', '.join(unknown)}")
    sec = {name: dict(raw.get(name) or {}) for name in SECTIONS}
    for key in ("audio", "textgrid", "work", "out"):
        if key not in sec["paths"]:
            raise ValueError(f"paths.{key} is required in {path.name}")
        sec["paths"][key] = (path.parent / os.path.expanduser(sec["paths"][key])).resolve()
    sec["files"].setdefault("speaker_pattern", r"^(?P<speaker>[^_]+)_")
    sec["f0"] = {"backend": "parselmouth", "method": "raw_ac"} | sec["f0"]
    method = sec["f0"]["method"]
    if method not in measure.DEFAULTS:
        raise ValueError(f"f0.method must be one of {list(measure.DEFAULTS)}")
    other = set(sec["f0"]) - set(measure.DEFAULTS[method]) - {"backend", "method", "time_step"}
    if other:
        raise ValueError(f"f0 keys not used by {method}: {', '.join(sorted(other))}")
    sec["table"] = {"tier": "phones", "labels": None, "how": "median", "min_valid": 0.0} | sec["table"]
    sec["run"] = {"workers": 1, "files_per_launch": 50} | sec["run"]
    return Config(**sec)


# ---------------------------------------------------------------- 棚卸し

def _find(root: Path, suffix: str) -> dict:
    """root 以下の suffix のファイルを、NFC にそろえた名前（拡張子なし）で引けるようにする。"""
    found: dict[str, list[Path]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() == suffix and not p.name.startswith("."):
            found.setdefault(unicodedata.normalize("NFC", p.stem), []).append(p)
    return found


def _wav_header(path: Path) -> dict:
    """PCM の WAV のヘッダを読み、書かれた長さだけの標本が実際にあるかも調べる。"""
    with wave.open(str(path), "rb") as w:
        n, fs, ch, width = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
        got = 0
        while block := w.readframes(1 << 16):
            got += len(block) // (ch * width)
    return {"sample_rate": fs, "channels": ch, "n_samples": n, "n_read": got,
            "duration_s": n / fs}


def inventory(cfg: Config) -> list[dict]:
    """音声と TextGrid を突き合わせ、1件1行の台帳を返す。status が "ok" の行だけを測る。"""
    wavs = _find(cfg.paths["audio"], ".wav")
    grids = _find(cfg.paths["textgrid"], ".textgrid")
    pattern = re.compile(cfg.files["speaker_pattern"])
    rows = []
    for stem in sorted(set(wavs) | set(grids)):
        a, g = wavs.get(stem, []), grids.get(stem, [])
        m = pattern.search(stem)
        row = {"file": stem, "speaker": m["speaker"] if m else "",
               "wav": str(a[0]) if a else "", "textgrid": str(g[0]) if g else "",
               "status": "ok", "detail": ""}
        if len(a) > 1 or len(g) > 1:
            row |= {"status": "duplicate", "detail": f"{len(a)} wav, {len(g)} TextGrid"}
        elif not a:
            row["status"] = "no_audio"
        elif not g:
            row["status"] = "no_textgrid"
        elif not m:
            row["status"] = "bad_name"
        else:
            try:
                h = _wav_header(a[0])
            except (wave.Error, EOFError) as e:
                row |= {"status": "unreadable", "detail": str(e)}
            else:
                row |= h
                want = {k: cfg.files[k] for k in ("sample_rate", "channels") if k in cfg.files}
                if h["n_read"] < h["n_samples"]:
                    row |= {"status": "truncated",
                            "detail": f"{h['n_read']} of {h['n_samples']} samples"}
                elif any(h[k] != v for k, v in want.items()):
                    row |= {"status": "format", "detail": ", ".join(f"{k}={h[k]}" for k in want)}
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 鍵と中間結果

def file_hash(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _code_hash(*modules) -> str:
    return hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in modules)).hexdigest()[:16]


def stage_key(**parts) -> str:
    """工程の結果を左右するものをすべて渡す。どれか1つでも変われば、別の鍵になる。"""
    text = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path, obj) -> None:
    """一時ファイルに書き、書き終えてから置き換える。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_result(path, key: str) -> dict | None:
    """鍵が一致する中間結果を返す。無い、壊れている、鍵が違うなら None。"""
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if obj.get("key") == key else None


def _cache(cfg: Config, stage: str, stem: str) -> Path:
    return cfg.paths["work"] / stage / f"{stem}.json"


def _nums(a) -> list:
    return [None if np.isnan(v) else float(v) for v in a]


def _save_track(path, key, times, values, provenance) -> None:
    write_json(path, {"key": key, "times": [float(t) for t in times], "values": _nums(values),
                      "provenance": provenance})


# ---------------------------------------------------------------- Praat の一括処理

def _batch_script(command: str) -> str:
    return "\n".join([
        "form batch", "  sentence list", "endform",
        "paths = Read Strings from raw text file: list$",
        "n = Get number of strings",
        "for k to n",
        "  selectObject: paths",
        "  wav$ = Get string: k",
        '  appendInfoLine: "BEGIN", tab$, k',
        "  snd = Read from file: wav$",
        "  pitch = " + command,
        "  frames = Get number of frames",
        "  for i to frames",
        "    t = Get time from frame number: i",
        '    f = Get value in frame: i, "Hertz"',
        "    appendInfoLine: fixed$(t, 6), tab$, f",
        "  endfor",
        '  appendInfoLine: "END", tab$, k',
        "  removeObject: snd, pitch",
        "endfor", ""])


def praat_f0_batch(files, method: str = "filtered_ac", praat_path: str | None = None,
                   files_per_launch: int | None = None, time_step=None, **settings):
    """Praat の1回の起動で複数のファイルの F0 を測る。

    戻り値は (tracks, failures, warnings)。tracks は {渡したパス: F0Track}、
    failures は {渡したパス: Praat のエラーの先頭}。Praat はエラーの行で全体を打ち切るので、
    失敗したファイルを記録し、その次のファイルから起動し直す。
    files_per_launch が None なら、全部を1回の起動で回す。
    """
    praat = praat_path or measure.find_praat()
    if not praat:
        raise measure.BackendUnavailable("Praat not found. Set PRAAT_PATH or pass praat_path=.")
    engine = measure.praat_version(praat)
    p = measure._params(method, time_step, None, None, settings)
    q = dict(p, very_accurate="yes" if p["very_accurate"] else "no")
    script_text = _batch_script(measure._PRAAT_SCRIPT[method].format(**q))
    files = [str(f) for f in files]
    size = files_per_launch or len(files) or 1
    tracks, failures, warnings = {}, {}, []
    with tempfile.TemporaryDirectory() as d:
        script, listing = Path(d) / "batch.praat", Path(d) / "files.txt"
        script.write_text(script_text, encoding="utf-8")
        for start in range(0, len(files), size):
            todo = files[start:start + size]
            while todo:
                listing.write_text("".join(os.path.abspath(f) + "\n" for f in todo),
                                   encoding="utf-8")
                r = subprocess.run(
                    [praat, "--run", "--utf8", "--no-pref-files", "--no-plugins",
                     str(script), str(listing)],
                    capture_output=True, encoding="utf-8", errors="replace", timeout=3600)
                current, frames, done = None, [], 0
                for line in r.stdout.splitlines():
                    head, _, tail = line.partition("\t")
                    if head == "BEGIN":
                        current, frames = int(tail) - 1, []
                    elif head == "END":
                        wav = todo[current]
                        prov = {"function": "praat_f0_batch", "backend": "praat_cli",
                                "engine": engine, "method": method,
                                "audio": os.path.basename(wav),
                                **{f"param.{k}": v for k, v in sorted(p.items())}}
                        t = np.array([a for a, _ in frames], float)
                        f = np.array([b for _, b in frames], float)
                        tracks[wav] = measure.F0Track(t, f, prov)
                        current, done = None, done + 1
                    elif current is not None and tail:
                        frames.append((float(head), np.nan if "undefined" in tail else float(tail)))
                warnings += [s for s in r.stderr.splitlines() if s.startswith("Warning")]
                if r.returncode == 0 and done == len(todo):
                    break
                if current is None:          # ファイルの処理に入る前に失敗した
                    raise measure.BackendUnavailable(
                        f"Praat failed ({engine}): {r.stderr.strip()[:400]}")
                message = " ".join(r.stderr.split("\n")[:2]).strip()
                failures[todo[current]] = message or f"exit status {r.returncode}"
                todo = todo[current + 1:]
    return tracks, failures, warnings


# ---------------------------------------------------------------- 時系列の工程（並列に回す）

def _one_track(stage: str, wav: str, settings: dict, praat: str | None):
    if stage == "f0":
        s = dict(settings)
        tr = measure.measure_f0(wav, backend=s.pop("backend"), method=s.pop("method"),
                                praat_path=praat, **s)
        return tr.times, tr.f0, tr.provenance
    tr = measure.measure_intensity(wav, **settings)
    return tr.times, tr.db, tr.provenance


def _track_job(stage: str, items: list, settings: dict, praat: str | None) -> list:
    """items は (名前, WAV, 鍵, 保存先)。結果は保存し、(名前, 失敗の理由 or None) を返す。"""
    out = []
    if stage == "f0" and settings["backend"] == "praat_cli":
        s = {k: v for k, v in settings.items() if k not in ("backend", "method")}
        try:
            tracks, failures, _ = praat_f0_batch([i[1] for i in items], settings["method"],
                                                 praat, **s)
        except Exception as e:                       # 起動そのものの失敗は、組の全件に記録する
            return [(i[0], f"{type(e).__name__}: {e}") for i in items]
        for stem, wav, key, dest in items:
            if wav in tracks:
                tr = tracks[wav]
                _save_track(dest, key, tr.times, tr.f0, tr.provenance)
            out.append((stem, failures.get(wav)))
        return out
    for stem, wav, key, dest in items:
        try:
            _save_track(dest, key, *_one_track(stage, wav, settings, praat))
            out.append((stem, None))
        except Exception as e:                       # 1件の失敗で全体を止めない
            out.append((stem, f"{type(e).__name__}: {' '.join(str(e).split())}"))
    return out


def _run_jobs(jobs: list, workers: int) -> list:
    """jobs は _track_job の引数の並び。workers が1なら、この Python の中で順に回す。

    ファイルの失敗は _track_job が結果として返す。作業プロセスそのものが落ちた場合は
    ここで例外になり、全体が止まる（試していないファイルを「失敗」にしないため）。
    """
    if workers <= 1:
        return [r for job in jobs for r in _track_job(*job)]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_track_job, *job) for job in jobs]
        for fut in as_completed(futures):
            results += fut.result()
    return results


# ---------------------------------------------------------------- 区間の表

def _table_for(row: dict, grid, tracks: dict, table: dict) -> tuple[list, list]:
    rows, excluded = durations(grid, table["tier"],
                               None if table["labels"] is None else set(table["labels"]))
    head = {"file": row["file"], "speaker": row["speaker"]}
    long = []
    for r in rows:
        for name, tr in tracks.items():
            values = [np.nan if v is None else v for v in tr["values"]]
            s = summarize_interval(tr["times"], values, r["start_s"], r["end_s"],
                                   table["how"], table["min_valid"])
            long.append(head | r | {"measure": name, "unit": UNITS[name],
                                    "value": None if np.isnan(s.value) else s.value,
                                    "n": s.n_frames,
                                    "valid": None if np.isnan(s.valid_fraction)
                                    else s.valid_fraction})
    return long, [head | r for r in excluded]


# ---------------------------------------------------------------- 全体を回す

@dataclass
class RunReport:
    status: list                 # 入力1件につき1行
    counts: dict                 # 工程ごとの {"computed", "reused", "failed"}
    n_rows: int
    n_excluded: int

    def tally(self) -> dict:
        out: dict[str, int] = {}
        for r in self.status:
            out[r["status"]] = out.get(r["status"], 0) + 1
        return out


def run_batch(cfg: Config, workers: int | None = None) -> RunReport:
    """棚卸しから表の書き出しまでを回す。同じ呼び出しをもう一度すれば、続きから進む。"""
    workers = cfg.run["workers"] if workers is None else workers
    work, out = cfg.paths["work"], cfg.paths["out"]
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "INCOMPLETE").write_text("このフォルダの表は、実行の途中か、中断した実行のものである\n",
                                    encoding="utf-8")
    praat = cfg.paths.get("praat") or measure.find_praat()
    engines = measure.available_backends()
    ledger = inventory(cfg)
    status = {r["file"]: {"file": r["file"], "speaker": r["speaker"], "status": "done",
                          "stage": "", "reason": "", "n_rows": 0, "n_excluded": 0}
              for r in ledger}

    def stop(stem, state, stage, reason):
        status[stem] |= {"status": state, "stage": stage, "reason": reason}

    ready, grids = [], {}
    for r in ledger:
        if r["status"] != "ok":
            stop(r["file"], "held", "inventory", f"{r['status']} {r['detail']}".strip())
            continue
        try:
            grid = read_textgrid(r["textgrid"])
            issues = check_textgrid(grid, [TierSpec(cfg.table["tier"])], r["duration_s"],
                                    tol=0.5 / r["sample_rate"])
        except Exception as e:
            stop(r["file"], "failed", "check", f"{type(e).__name__}: {e}")
            continue
        if issues:
            stop(r["file"], "held", "check",
                 "; ".join(f"{i.code} {i.tier} {i.detail}" for i in issues[:3]))
            continue
        grids[r["file"]] = grid
        ready.append(r)

    counts, keys, used = {}, {}, {}
    audio = {r["file"]: file_hash(r["wav"]) for r in ready}
    for stage, settings in (("f0", cfg.f0), ("intensity", cfg.intensity)):
        engine = engines.get(settings.get("backend", "parselmouth"), "unavailable")
        if settings.get("backend") == "praat_cli" and cfg.paths.get("praat"):
            engine = measure.praat_version(praat)
        used[settings.get("backend", "parselmouth")] = engine
        code = _code_hash(measure)
        todo, reused = [], 0
        for r in ready:
            stem = r["file"]
            key = stage_key(stage=stage, audio=audio[stem], settings=settings,
                            engine=engine, code=code)
            keys[stem, stage] = key
            if read_result(_cache(cfg, stage, stem), key):
                reused += 1
            else:
                todo.append((stem, r["wav"], key, str(_cache(cfg, stage, stem))))
        batched = settings.get("backend") == "praat_cli"
        size = max(1, cfg.run["files_per_launch"]) if batched else 1
        jobs = [(stage, todo[i:i + size], settings, praat) for i in range(0, len(todo), size)]
        failed = 0
        for stem, error in _run_jobs(jobs, workers):
            if error:
                failed += 1
                stop(stem, "failed", stage, error)
        counts[stage] = {"computed": len(todo) - failed, "reused": reused, "failed": failed}
        ready = [r for r in ready if status[r["file"]]["status"] == "done"]

    code = _code_hash(intervals, timing, textgrid) + _code_hash(measure)
    code += hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    long, excluded, computed, reused = [], [], 0, 0
    for r in ready:
        stem = r["file"]
        key = stage_key(stage="table", f0=keys[stem, "f0"], intensity=keys[stem, "intensity"],
                        textgrid=file_hash(r["textgrid"]), settings=cfg.table,
                        speaker=r["speaker"], code=code)
        path = _cache(cfg, "table", stem)
        res = read_result(path, key)
        if res:
            reused += 1
        else:
            tracks = {s: read_result(_cache(cfg, s, stem), keys[stem, s])
                      for s in ("f0", "intensity")}
            rows, ex = _table_for(r, grids[stem], tracks, cfg.table)
            res = {"key": key, "rows": rows, "excluded": ex}
            write_json(path, res)
            computed += 1
        long += res["rows"]
        excluded += res["excluded"]
        status[stem] |= {"n_rows": len(res["rows"]), "n_excluded": len(res["excluded"])}
    counts["table"] = {"computed": computed, "reused": reused, "failed": 0}

    _export(cfg, used, ledger, long, excluded, list(status.values()), counts)
    (out / "INCOMPLETE").unlink()
    return RunReport(list(status.values()), counts, len(long), len(excluded))


def _export(cfg, engines, ledger, long, excluded, status, counts) -> None:
    """表と来歴を書く。表の先頭の来歴には時刻を入れない（同じ入力と設定なら同じ中身になる）。"""
    out = cfg.paths["out"]
    prov = {"settings": json.dumps(cfg.settings(), sort_keys=True, ensure_ascii=False),
            **{f"engine.{k}": v for k, v in sorted(engines.items())}}
    for name, rows in (("long.csv", long), ("excluded.csv", excluded), ("status.csv", status),
                       ("inventory.csv", [{k: v for k, v in r.items()
                                           if k not in ("wav", "textgrid")} for r in ledger])):
        write_table(out / f"{name}.tmp", rows, prov)
        os.replace(out / f"{name}.tmp", out / name)
    write_json(out / "run.json", {
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(), "numpy": np.__version__,
        "platform": platform.platform(), "engines": engines, "settings": cfg.settings(),
        "run": cfg.run, "counts": counts, "inputs": len(status),
        "rows": len(long), "excluded": len(excluded)})
