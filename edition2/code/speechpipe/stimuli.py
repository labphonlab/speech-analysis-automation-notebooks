"""実験刺激の連続体・台帳・検査（第15章）。

方針:
- 刺激セットは、設定（辞書か YAML）から1回の命令で作る。手で直したファイルを混ぜない。
- どの段も元の素材から1回の操作で作る。作った刺激をさらに操作しない。
- 全部の段に同じ後処理（直流の除去 → 標本化周波数 → フェード → 振幅）を掛ける。
- 書いたファイルを読み直して測り、指定した値と並べて、1刺激1行の台帳に残す。
- 台帳に不合格があれば、実験に渡す刺激リストは作らない。

素材は、このモジュールで作る合成音か、時刻（母音の区間、破裂と声帯振動開始）を指定した
WAV ファイルである。持続時間の測定は、前後が静かな孤立した音だけを想定している。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from . import edit
from .manipulate import (MAX_LENGTH_RATIO, DurationChange, F0Change, continuum, f0_track,
                         resynthesize, shift_formant, verify)
from .measure import measure_formants
from .provenance import settings_fingerprint
from .synth import FS, stop_vowel, vowel_like
from .timing import write_table
from .vot import find_release, find_voicing_onset, vot_ms

KINDS = ("f0", "duration", "formant", "vot")
REF_EDGE_S = 0.02          # 母音の両端で、参照の F0 を比べない幅（分析の窓が無音にかかる）
VOWEL_A = ((687, 80), (1283, 90), (2600, 120), (3600, 150), (4500, 200))
CHECKS = {"peak_dbfs_max": -1.0, "rms_db": 0.5, "dc_max": 0.002, "edge_max": 0.001}
LIST_COLUMNS = ("stimulus_id", "sound_file", "continuum", "step", "n_steps", "level_value",
                "level_unit", "measured_value", "duration_s", "onset_s", "fs")


# ------------------------------------------------------------ 設定

def levels(c: dict) -> np.ndarray:
    """連続体の段の値。values は並びか、{start, end, n, scale} の辞書。"""
    v = c["values"]
    if isinstance(v, dict):
        return continuum(v["start"], v["end"], v["n"], v.get("scale", "linear"))
    return np.asarray(v, float)


def validate_spec(spec: dict) -> dict:
    """作り始める前に分かる誤りを止める。通れば spec をそのまま返す。"""
    for key in ("name", "fs_out", "rms_dbfs", "continua"):
        if key not in spec:
            raise ValueError(f"設定に {key} が無い")
    ids = [c["id"] for c in spec["continua"]]
    if len(ids) != len(set(ids)):
        raise ValueError("連続体の id が重複している")
    for c in spec["continua"]:
        if c["kind"] not in KINDS:
            raise ValueError(f"{c['id']}: kind は {KINDS} のどれかにする")
        v = levels(c)
        if len(v) < 2 or not np.all(np.diff(v) > 0):
            raise ValueError(f"{c['id']}: 段の値は2つ以上で、小さい順にする")
        if c["kind"] == "duration":
            _duration_factors(c)
    return spec


def load_spec(path) -> dict:
    import yaml
    return validate_spec(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def _duration_factors(c: dict) -> list[float]:
    """母音の長さ（ms）の指定から、伸縮する区間に掛ける倍率を求める。"""
    src = c["source"]
    vowel = src.get("voiced_s", 0.2)
    total = vowel + 2 * src.get("lead_s", 0.1)
    t1, t2 = c["stretch"]
    out = []
    for ms in levels(c):
        k = (ms / 1000 - (vowel - (t2 - t1))) / (t2 - t1)
        if k <= 0:
            raise ValueError(f"{c['id']}: {ms:g} ms は、変えない部分より短い")
        if total + (t2 - t1) * (k - 1) > MAX_LENGTH_RATIO * total:
            raise ValueError(f"{c['id']}: {ms:g} ms は、元の長さの3倍を超える出力になる")
        out.append(float(k))
    return out


# ------------------------------------------------------------ 素材

def synth_vowel(f0_start: float = 125.0, f0_end: float = 115.0, voiced_s: float = 0.2,
                lead_s: float = 0.1, formants=VOWEL_A, fs: int = FS):
    """前後に無音のある母音。F0 は直線で変わる。戻り値は (波形, (時刻, F0 の正解))。"""
    n, pad = int(round(voiced_s * fs)), int(round(lead_s * fs))
    contour = np.linspace(f0_start, f0_end, n)
    y = vowel_like(contour, fs, formants=formants)
    y = edit.fade(np.diff(y, prepend=y[0]), fs, 0.01, 0.01)
    y = 0.4 * y / np.max(np.abs(y))
    x = np.concatenate([np.zeros(pad), y, np.zeros(pad)])
    f0 = np.concatenate([np.full(pad, np.nan), contour, np.full(pad, np.nan)])
    return x, ((np.arange(x.size) + 0.5) / fs, f0)


def mask_edges(ref, vowel, edge: float = REF_EDGE_S):
    """母音の両端 edge 秒の参照を外す。

    そこは分析の窓が無音にかかるので、参照の値そのものが信用できない。素材でも出力でも
    有声と無声の判定が入れ替わりやすく、比べると操作ではなく窓の端を測ることになる。
    """
    t, f0 = (np.asarray(a, float) for a in ref)
    outside = (t < vowel[0] + edge) | (t > vowel[1] - edge)
    return t, np.where(outside, np.nan, f0)


def _make_source(src: dict, folder: Path) -> dict:
    """素材を1つ用意する。合成音は WAV に書いてから読み直す（ハッシュ値を台帳に残すため）。"""
    kind = src.get("synth")
    if kind is None:                                   # 手元の WAV と、その時刻
        path = Path(src["file"])
        x, fs = edit.read_audio(path)
        ref = f0_track(x, fs)
        info = {k: src[k] for k in ("vowel", "release", "voicing") if k in src}
        if "vowel" in info:                            # 合成音と同じ規則で両端を外す
            ref = mask_edges(ref, info["vowel"])
    else:
        if kind == "vowel":
            keys = ("f0_start", "f0_end", "voiced_s", "lead_s")
            x, ref = synth_vowel(**{k: src[k] for k in keys if k in src})
            lead = src.get("lead_s", 0.1)
            info = {"vowel": [lead, lead + src.get("voiced_s", 0.2)]}
            ref = mask_edges(ref, info["vowel"])
        elif kind == "stop_vowel":
            sig, truth = stop_vowel(src["vot_ms"], seed=src.get("seed", 0))
            x, ref = sig.samples, None
            info = {"release": truth["release"], "voicing": truth["voicing"]}
        else:
            raise ValueError(f"合成音の種類が不明: {kind}")
        fs = FS
        tag = settings_fingerprint(src, 8)
        path = folder / f"{kind}_{tag}.wav"
        if not path.exists():
            edit.write_wav16(path, x, fs)
        x, fs = edit.read_audio(path)
    return {**info, "x": x, "fs": fs, "ref": ref, "name": path.name,
            "sha256": edit.sha256_of(path), "path": path}


# ------------------------------------------------------------ VOT の切り貼り

def period_starts(x, fs: int, pitch_floor: float = 75.0, pitch_ceiling: float = 300.0):
    """周期の切れ目の標本番号。各声門パルスの 0.5 ms より前にある、最後の上向きのゼロ交差。"""
    import parselmouth
    from parselmouth.praat import call
    x = np.asarray(x, float)
    snd = parselmouth.Sound(x, fs)
    pitch = snd.to_pitch_ac(time_step=0.001, pitch_floor=pitch_floor,
                            pitch_ceiling=pitch_ceiling)
    pp = call([snd, pitch], "To PointProcess (cc)")
    pulses = [call(pp, "Get time from index", i)
              for i in range(1, call(pp, "Get number of points") + 1)]
    up = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0)) + 1
    out = []
    for t in pulses:
        before = up[up <= (t - 0.0005) * fs]
        if before.size:
            out.append(int(before[-1]))
    return np.unique(out)


def splice_vot(aspirated: dict, voiced: dict, target_ms: float, *, lead: dict | None = None,
               keep: str = "syllable", align: str = "period"):
    """2つか3つの録音を切り貼りして、VOT が target_ms の音を作る。

    素材は {"x", "fs", "release", "voicing"} の辞書。aspirated は VOT の長い音（破裂と帯気を
    取る）、voiced は VOT がほぼ 0 の音（母音を取る）、lead は先行有声のある音（負の値で使う）。
    keep="syllable" は母音の終わりをほぼ固定し、"vowel" は母音全体を後ろへ送る。
    align="period" は周期の切れ目から母音を取り、破裂から target_ms の位置に置く。
    align="none" は母音を元の時間のまま切る（比較用）。
    戻り値は (波形, 作り方の記録)。
    """
    fs = voiced["fs"]
    if aspirated["fs"] != fs or (lead is not None and lead["fs"] != fs):
        raise ValueError("素材の標本化周波数が違う")
    if keep not in ("syllable", "vowel") or align not in ("period", "none"):
        raise ValueError("keep か align の指定が不明")
    sample = lambda t: int(round(t * fs))  # noqa: E731

    def level(s):               # 母音の定常部の RMS。素材どうしの大きさを合わせる
        a = sample(s["voicing"] + 0.08)
        return math.sqrt(np.mean(s["x"][a:a + sample(0.10)] ** 2))

    ra, rv, xv = sample(aspirated["release"]), sample(voiced["release"]), voiced["x"]
    n = sample(target_ms / 1000)
    post = xv.size - rv                                    # 破裂より後の長さ
    if target_ms < 0:                                      # 先行有声を前に足す
        if lead is None:
            raise ValueError("負の VOT には、先行有声のある素材 lead が要る")
        start = sample(lead["voicing"])
        if start - n > sample(lead["release"]):
            raise ValueError("lead の先行有声が、指定より短い")
        gain = level(voiced) / level(lead)
        head = np.zeros(rv + n)
        y = np.concatenate([head, lead["x"][start:start - n] * gain, xv[rv:]])
        return y, {"gain_db": 20 * math.log10(gain), "voiced_from": sample(0) , "release": rv / fs}
    if target_ms == 0:
        return xv.copy(), {"gain_db": 0.0, "voiced_from": rv, "release": rv / fs}
    if n < sample(0.005):
        raise ValueError("正の VOT は 5 ms 以上にする（破裂が収まらない）")
    gain = level(voiced) / level(aspirated)
    head = aspirated["x"][:ra + n] * gain                  # 閉鎖＋破裂＋帯気
    if ra + n > aspirated["x"].size or sample(aspirated["voicing"]) < ra + n:
        raise ValueError("帯気の長い素材の VOT が、指定より短い")
    if align == "none":
        cut = rv + n
    else:
        starts = period_starts(xv, fs)
        starts = starts[starts >= rv + sample(0.005)]      # 破裂が重なる周期は使わない
        if starts.size == 0:
            raise ValueError("母音に周期の切れ目が見つからない")
        cut = int(starts[0] if keep == "vowel" else starts[np.argmin(np.abs(starts - rv - n))])
    tail = xv[cut:]
    if keep == "syllable":                                 # 端数は末尾で合わせる
        tail = tail[:post - n]
        tail = np.concatenate([tail, np.zeros(post - n - tail.size)])
    y = np.concatenate([head, tail])
    return y, {"gain_db": 20 * math.log10(gain), "voiced_from": cut, "release": ra / fs}


# ------------------------------------------------------------ 後処理と測定の部品

def highpass(x, fs: int, cutoff_hz: float = 40.0) -> np.ndarray:
    """位相をずらさない高域通過（4次を往復）。操作で生じた直流の偏りを取る。"""
    sos = butter(4, cutoff_hz, "highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, float))


def sound_span(x, fs: int, threshold: float = 0.01) -> float:
    """最大値の threshold 倍を超える最初の標本から、最後の標本までの長さ（秒）。

    前後が静かな孤立した母音向け。背景雑音のある録音や、語の中の母音には使えない。
    """
    hit = np.flatnonzero(np.abs(x) > threshold * np.max(np.abs(x)))
    return (hit[-1] - hit[0] + 1) / fs


def count_bursts(y, burst, fs: int) -> int:
    """見本の破裂と波形の似た箇所を数える。見本の 0.15 倍より弱いものは数えない。"""
    y, burst = np.asarray(y, float), np.asarray(burst, float)
    c = np.correlate(y, burst, "valid")
    energy = np.convolve(y ** 2, np.ones(burst.size), "valid") * np.sum(burst ** 2)
    rho = c / np.sqrt(np.maximum(energy, 1e-12))
    hits = np.flatnonzero((rho > 0.8) & (c > 0.15 * np.sum(burst ** 2)))
    return int(np.sum(np.diff(hits, prepend=-10 * fs) > 0.0015 * fs))


def audio_hash(path) -> str:
    """標本値と標本化周波数だけのハッシュ値。WAV の見出し部分の違いを除いて比べる。"""
    data, fs = sf.read(str(path), dtype="int16")
    return hashlib.sha256(str(fs).encode() + data.tobytes()).hexdigest()


def finish(y, fs: int, spec: dict, region):
    """直流の除去 → 標本化周波数 → フェード → 振幅。region は大きさをそろえる区間（秒）。"""
    cutoff = spec.get("dc_highpass_hz")
    if cutoff:
        y = highpass(y, fs, cutoff)
    new_fs = int(spec["fs_out"])
    y = edit.resample(y, fs, new_fs)
    y = edit.fade(y, new_fs, spec.get("fade_s", 0.005), spec.get("fade_s", 0.005))
    where = None if region is None else tuple(region)
    gain = edit.gain_to(y, new_fs, "rms", spec["rms_dbfs"], where)
    return y * 10 ** (gain / 20), new_fs, gain


# ------------------------------------------------------------ 生成

def _operate(c: dict, value: float, sources: dict, spec: dict):
    """1つの段を作る。戻り値は (波形, fs, 大きさをそろえる区間, 記録)。"""
    src = sources["source"]
    kind = c["kind"]
    if kind == "vot":
        y, info = splice_vot(sources["aspirated"], src, value, lead=sources.get("lead"),
                             keep=c.get("keep", "syllable"), align=c.get("align", "period"))
        return y, src["fs"], c["level_region"], {"op": "splice_vot", "vot_ms": value, **info}
    x, fs = src["x"], src["fs"]
    t1, t2 = src["vowel"]
    inner = (t1 + 0.01, t2 - 0.01)
    if kind == "formant":                    # 母音だけを通し、前後の無音は作り直す
        seg = edit.extract(x, fs, t1, t2).samples
        y, new_fs = shift_formant(seg, fs, c["number"], value)
        y = edit.fade(y, new_fs, 0.01, 0.01)
        tail = x.size / fs - t2
        y = np.concatenate([np.zeros(round(t1 * new_fs)), y, np.zeros(round(tail * new_fs))])
        return y, new_fs, inner, {"op": "shift_formant", "number": c["number"], "hz": value}
    change, duration = None, None
    if kind == "f0":
        change = F0Change("shift_st", value)
    else:
        ratio = _duration_factors(c)[list(levels(c)).index(value)]
        duration = DurationChange(ratio, *c["stretch"])
        inner = (t1 + 0.01, t1 + value / 1000 - 0.01)
    res = resynthesize(x, fs, change, duration, seed=spec.get("seed", 1),
                       backend=spec.get("backend", "parselmouth"))
    return res.samples, fs, inner, {"op": "psola", **res.provenance}


def _measure(c: dict, value: float, y, fs: int, path: Path, region, release,
             sources: dict) -> dict:
    """書いたファイルから、連続体の値と、固定したはずの性質を測る。"""
    src = sources["source"]
    t1, t2 = region
    t, f0 = f0_track(y, fs, 75.0, 400.0)
    inside = f0[(t >= t1) & (t <= t2)]
    formants = measure_formants(path, max_formant=5000.0)
    out = {"f0_hz": float(np.nanmedian(inside)) if np.isfinite(inside).any() else math.nan,
           "f1_hz": formants.median(1, t1, t2), "f2_hz": formants.median(2, t1, t2)}
    status, reasons = "pass", []
    if c["kind"] in ("f0", "duration"):
        change = F0Change("shift_st", value) if c["kind"] == "f0" else None
        duration = None
        if c["kind"] == "duration":
            ratio = _duration_factors(c)[list(levels(c)).index(value)]
            duration = DurationChange(ratio, *c["stretch"])
        chk = verify(y, fs, src["x"].size / src["fs"], src["ref"], change, duration,
                     pitch_ceiling=400.0)
        out["f0_median_st"] = chk.f0_median_st
        out["f0_p95_st"] = chk.f0_p95_st
        out["n_frames"] = chk.n_frames             # 比べたフレームの数。割合の細かさが分かる
        out["lost_voiced"] = chk.lost_voiced       # 丸めた表示では許容値との差が読めない
        status, reasons = chk.status, list(chk.reasons)
        if c["kind"] == "f0":
            out["measured"] = value + 12 * math.log2(chk.measured_hz / chk.target_hz)
        else:                                  # 同じ測り方で素材も測り、その偏りを引く
            v1, v2 = src["vowel"]
            bias = sound_span(src["x"], src["fs"]) - (v2 - v1)
            out["measured"] = (sound_span(y, fs) - bias) * 1000
    elif c["kind"] == "formant":
        base = measure_formants(src["path"], max_formant=5000.0)
        out["measured"] = formants.median(c["number"], t1, t2) \
            - base.median(c["number"], *src["vowel"])
    else:
        import parselmouth
        rel = find_release(y, fs)
        von = find_voicing_onset(parselmouth.Sound(np.asarray(y, float), fs))
        out["measured"] = vot_ms(rel, von)
        i = int(round(src["release"] * src["fs"]))
        donor = src if value <= 0 else sources["aspirated"]
        burst = edit.resample(donor["x"][i:i + int(0.003 * donor["fs"])], donor["fs"], fs)
        out["n_bursts"] = count_bursts(y, burst, fs)
    error = out["measured"] - value
    if not math.isfinite(error):
        status, reasons = "unmeasured", reasons + ["値が測れない"]
    elif abs(error) > c["tolerance"]:
        status, reasons = "fail", reasons + [f"指定との差が {error:+.2f}"]
    return {**out, "error": error, "status": status, "reasons": "; ".join(reasons)}


def build(spec: dict, outdir) -> list[dict]:
    """設定のすべての段を作り、台帳の行の並びを返す。outdir に stimuli/ があれば止まる。"""
    import parselmouth
    spec = validate_spec(spec)
    outdir = Path(outdir)
    (outdir / "stimuli").mkdir(parents=True)               # 既にあれば例外
    (outdir / "sources").mkdir(exist_ok=True)
    engine = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
    fingerprint = settings_fingerprint(spec)
    rows = []
    for c in spec["continua"]:
        sources = {k: _make_source(c[k], outdir / "sources")
                   for k in ("source", "aspirated", "lead") if k in c}
        values = levels(c)
        for step, value in enumerate(values, 1):
            value = float(value)
            sid = f"{c['id']}_{step:02d}"
            row = {"stimulus_id": sid, "continuum": c["id"], "kind": c["kind"], "step": step,
                   "n_steps": len(values), "value": value, "unit": c["unit"],
                   "source": " ".join(s["name"] for s in sources.values()),
                   "source_sha256": " ".join(s["sha256"] for s in sources.values()),
                   "spec_fingerprint": fingerprint, "seed": spec.get("seed", 1)}
            y, fs, region, record = _operate(c, value, sources, spec)
            y, fs, gain = finish(y, fs, spec, region)
            path = outdir / "stimuli" / f"{sid}.wav"
            edit.write_wav16(path, y, fs)
            y, fs = edit.read_audio(path)                  # ここから先は書いた音を測る
            release = record.get("release")
            vowel_on = sources["source"].get("vowel", [None])[0]
            row.update(
                engine=record.get("engine", engine),
                operation=json.dumps({**record, "post_gain_db": round(gain, 3)}),
                output=f"stimuli/{sid}.wav", output_sha256=edit.sha256_of(path),
                audio_sha256=audio_hash(path), fs=fs, duration_s=y.size / fs,
                onset_s=release if c["kind"] == "vot" else vowel_on,
                region_t1=region[0], region_t2=region[1],
                rms_region_dbfs=edit.rms_dbfs(edit.extract(y, fs, *region).samples),
                peak_dbfs=edit.peak_dbfs(y),
                dc_region=float(np.mean(edit.extract(y, fs, *region).samples)))
            row.update(_measure(c, value, y, fs, path, region, release, sources))
            rows.append(row)
    return rows


# ------------------------------------------------------------ 全刺激の検査

def inspect(rows: list[dict], outdir, spec: dict) -> list[tuple[str, str, str]]:
    """ファイルを読み直して刺激セット全体を調べ、(対象, 項目, 内容) の一覧を返す。"""
    outdir, lim = Path(outdir), {**CHECKS, **spec.get("checks", {})}
    found = []
    expected = [f"{c['id']}_{k:02d}" for c in spec["continua"]
                for k in range(1, len(levels(c)) + 1)]
    ids = [r["stimulus_id"] for r in rows]
    if ids != expected:
        found.append(("set", "count", f"設定は {len(expected)} 件、台帳は {len(ids)} 件"))
    on_disk = {p.name for p in (outdir / "stimuli").iterdir()}
    for name in sorted(on_disk - {Path(r["output"]).name for r in rows}):
        found.append((name, "orphan", "台帳に無いファイルがある"))
    for r in rows:
        sid, path = r["stimulus_id"], outdir / r["output"]
        if r["status"] != "pass":
            found.append((sid, "status", f"{r['status']}: {r['reasons']}"))
        if not path.is_file() or edit.sha256_of(path) != r["output_sha256"]:
            found.append((sid, "hash", "ファイルが無いか、中身が台帳と違う"))
            continue
        info = sf.info(str(path))
        if (info.samplerate, info.channels, info.subtype) != (spec["fs_out"], 1, "PCM_16"):
            found.append((sid, "format", f"{info.samplerate} Hz {info.channels}ch {info.subtype}"))
            continue
        y, fs = edit.read_audio(path)
        seg = edit.extract(y, fs, r["region_t1"], r["region_t2"]).samples
        n = int(0.005 * fs)
        for name, bad, value in (
                ("peak", edit.peak_dbfs(y) > lim["peak_dbfs_max"], edit.peak_dbfs(y)),
                ("rms", abs(edit.rms_dbfs(seg) - spec["rms_dbfs"]) > lim["rms_db"],
                 edit.rms_dbfs(seg)),
                ("dc", abs(np.mean(seg)) > lim["dc_max"], np.mean(seg)),
                ("edge", max(np.abs(y[:n]).max(), np.abs(y[-n:]).max()) > lim["edge_max"],
                 max(np.abs(y[:n]).max(), np.abs(y[-n:]).max()))):
            if bad:
                found.append((sid, name, f"{value:.4f}"))
        if r.get("n_bursts", 1) != 1:
            found.append((sid, "burst", f"破裂が {r['n_bursts']} 個"))
    for c in spec["continua"]:
        part = [r for r in rows if r["continuum"] == c["id"]]
        if not part:
            continue
        measured = np.array([r["measured"] for r in part], float)
        if not np.all(np.diff(measured) > 0):
            found.append((c["id"], "order", "測定値が段の順に増えていない"))
        for column, allowed in c.get("fixed", {}).items():
            v = np.array([r[column] for r in part], float)
            if not np.ptp(v) <= allowed:                   # 測れない値があっても指摘する
                found.append((c["id"], "fixed", f"{column} の幅が {np.ptp(v):.2f}"))
        for column in ("engine", "seed", "spec_fingerprint"):
            if len({r[column] for r in part}) > 1:
                found.append((c["id"], "mixed", f"{column} が混ざっている"))
    return found


def compare_builds(a: list[dict], b: list[dict]) -> list[str]:
    """2回の生成を比べ、音（標本値）が違う、または片方にしか無い刺激の id を返す。"""
    ha = {r["stimulus_id"]: r["audio_sha256"] for r in a}
    hb = {r["stimulus_id"]: r["audio_sha256"] for r in b}
    return sorted(k for k in set(ha) | set(hb) if ha.get(k) != hb.get(k))


# ------------------------------------------------------------ 台帳、聴き取り、刺激リスト

def write_ledger(path, rows: list[dict], spec: dict) -> None:
    write_table(path, rows, {"spec": spec["name"], "chapter": "ch15",
                             "spec_fingerprint": settings_fingerprint(spec)})


def listening_sheet(rows: list[dict], outdir, seed: int = 1) -> dict[str, str]:
    """番号だけの名前に写したファイルと記入表を作る。戻り値は {番号: stimulus_id}（聴く人に渡さない）。"""
    outdir = Path(outdir)
    folder = outdir / "listening"
    folder.mkdir()
    order = np.random.default_rng(seed).permutation(len(rows))
    key = {}
    for number, i in enumerate(order, 1):
        blind = f"{number:03d}"
        shutil.copyfile(outdir / rows[i]["output"], folder / f"{blind}.wav")
        key[blind] = rows[i]["stimulus_id"]
    with open(folder / "sheet.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["blind_id", "heard_ok", "note", "listener", "date"])
        w.writerows([blind, "", "", "", ""] for blind in key)
    (outdir / "listening_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    return key


def merge_listening(rows: list[dict], sheet_path, key: dict[str, str]) -> list[dict]:
    """記入表を台帳の行に足す。空欄や y・n 以外があれば止まる。"""
    ids = {row["stimulus_id"] for row in rows}
    if len(ids) != len(rows) or len(key) != len(ids) or set(key.values()) != ids:
        raise ValueError("台帳と聴き取りの対応表が1対1になっていない")
    answers = {}
    with open(sheet_path, newline="", encoding="utf-8-sig") as fh:
        for answer in csv.DictReader(fh):
            blind_id = answer["blind_id"]
            if blind_id not in key:
                raise ValueError(f"聴き取り記入表の未知の番号: {blind_id}")
            stimulus_id = key[blind_id]
            if stimulus_id in answers:
                raise ValueError(f"聴き取り記入表の番号が重複: {blind_id}")
            answers[stimulus_id] = answer
    out = []
    for r in rows:
        a = answers.get(r["stimulus_id"])
        if a is None or a["heard_ok"] not in ("y", "n") or not a["listener"].strip():
            raise ValueError(f"{r['stimulus_id']}: 聴き取りの記入が足りない")
        out.append({**r, "heard_ok": a["heard_ok"], "heard_note": a["note"],
                    "listener": a["listener"]})
    return out


def write_stimulus_list(path, rows: list[dict], *, require_listening: bool = True) -> int:
    """第16章に渡す刺激リスト（コメント行の無い CSV）を書く。

    不合格、または聴き取りで n の刺激が1つでもあれば、書かずに例外にする。
    sound_file は、このリストを置くフォルダからの相対パス。
    """
    bad = [r["stimulus_id"] for r in rows
           if r["status"] != "pass" or r.get("heard_ok") == "n"
           or (require_listening and r.get("heard_ok") != "y")]
    if bad:
        raise ValueError(f"使えない刺激がある: {', '.join(bad[:6])}"
                         f"{' ほか' if len(bad) > 6 else ''}（{len(bad)} 件）")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LIST_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({"stimulus_id": r["stimulus_id"], "sound_file": r["output"],
                        "continuum": r["continuum"], "step": r["step"], "n_steps": r["n_steps"],
                        "level_value": f"{r['value']:g}", "level_unit": r["unit"],
                        "measured_value": f"{r['measured']:.2f}",
                        "duration_s": f"{r['duration_s']:.4f}",
                        "onset_s": f"{r['onset_s']:.4f}", "fs": r["fs"]})
    return len(rows)
