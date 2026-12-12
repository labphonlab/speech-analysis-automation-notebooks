"""共通測定関数（第2版 付属教材）。まず F0 を実装し、ほかの測定は同じ形で足す。

measure_f0(audio, backend=..., method=...) は、次の2つのエンジンのどちらでも測れる。

  backend="parselmouth" … Python の中で測る。Parselmouth 0.4.7 が内蔵する Praat（6.1.38）を使う。
  backend="praat_cli"   … 手元に入れた Praat 本体（7.0.x など）を `praat --run` で呼ぶ。

method は Praat 7 の命令名に合わせて次の名前で指す。

  "raw_ac"      … To Pitch (raw autocorrelation)。Praat 6.1.38 では "To Pitch (ac)" にあたる
  "raw_cc"      … To Pitch (raw cross-correlation)。Praat 6.1.38 では "To Pitch (cc)"
  "filtered_ac" … To Pitch (filtered autocorrelation)。Praat 6.1.38 には無い（新しい Praat だけ）

2つのエンジンが同じ値を返すとは約束しない。返り値の provenance に、エンジン・Praat の版・
方法・全パラメータを残し、エンジンの違いを測って確かめられるようにするのが目的である。
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Praat の既定値（Praat の manual の各命令の項による。factcheck/ に照合の記録を置く）
DEFAULTS = {
    "raw_ac": dict(pitch_floor=75.0, pitch_ceiling=600.0, max_candidates=15, very_accurate=False,
                   silence_threshold=0.03, voicing_threshold=0.45, octave_cost=0.01,
                   octave_jump_cost=0.35, voiced_unvoiced_cost=0.14),
    "raw_cc": dict(pitch_floor=75.0, pitch_ceiling=600.0, max_candidates=15, very_accurate=False,
                   silence_threshold=0.03, voicing_threshold=0.45, octave_cost=0.01,
                   octave_jump_cost=0.35, voiced_unvoiced_cost=0.14),
    "filtered_ac": dict(pitch_floor=50.0, pitch_ceiling=800.0, max_candidates=15, very_accurate=False,
                        attenuation_at_top=0.03, silence_threshold=0.09, voicing_threshold=0.50,
                        octave_cost=0.055, octave_jump_cost=0.35, voiced_unvoiced_cost=0.14),
}

PRAAT_CANDIDATES = [
    os.environ.get("PRAAT_PATH", ""),
    "/Applications/Praat.app/Contents/MacOS/Praat",
    shutil.which("praat") or "",
    shutil.which("Praat") or "",
    r"C:\Program Files\Praat\Praat.exe",
]


class BackendUnavailable(RuntimeError):
    """そのエンジンが無い、またはその方法をそのエンジンが持たない。"""


@dataclass
class F0Track:
    times: np.ndarray            # フレームの中心時刻（Praat の時間座標そのもの。linspace で作り直さない）
    f0: np.ndarray               # Hz。無声・測定不能は NaN（0 ではない）
    provenance: dict = field(default_factory=dict)

    @property
    def voiced(self) -> np.ndarray:
        return ~np.isnan(self.f0)

    def to_csv(self, path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            for k, v in self.provenance.items():
                w.writerow([f"# {k}", v])
            w.writerow(["time_s", "f0_hz"])
            for t, f in zip(self.times, self.f0):
                w.writerow([f"{t:.6f}", "" if np.isnan(f) else f"{f:.4f}"])


@dataclass
class FormantTrack:
    times: np.ndarray            # フレームの中心時刻（Praat の時間座標）
    f: np.ndarray                # [番号-1, フレーム] の周波数（Hz）。無いフォルマントは NaN
    b: np.ndarray                # 同じ形の帯域幅（Hz）
    provenance: dict = field(default_factory=dict)

    def median(self, n: int, tmin: float | None = None, tmax: float | None = None) -> float:
        """第 n フォルマントの中央値。区間内で値のあるフレームが無ければ NaN。"""
        sel = np.ones(self.times.size, bool)
        if tmin is not None:
            sel &= self.times >= tmin
        if tmax is not None:
            sel &= self.times <= tmax
        v = self.f[n - 1, sel]
        v = v[~np.isnan(v)]
        return float(np.median(v)) if v.size else float("nan")


# ---------------------------------------------------------------- エンジンの検出

def find_praat() -> str | None:
    for p in PRAAT_CANDIDATES:
        if p and Path(p).exists():
            return p
    return None


def praat_version(praat: str) -> str:
    out = subprocess.run([praat, "--version"], capture_output=True, text=True, timeout=30)
    return (out.stdout or out.stderr).strip()


def available_backends() -> dict:
    """使えるエンジンと、その Praat の版を返す。"""
    found = {}
    try:
        import parselmouth
        found["parselmouth"] = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
    except ImportError:
        pass
    p = find_praat()
    if p:
        found["praat_cli"] = praat_version(p)
    return found


# ---------------------------------------------------------------- 本体

def _params(method: str, time_step, pitch_floor, pitch_ceiling, overrides) -> dict:
    if method not in DEFAULTS:
        raise ValueError(f"method must be one of {list(DEFAULTS)}")
    p = dict(DEFAULTS[method])
    # その方法が使わない名前は受け取らない。黙って受け取ると、使っていない値が来歴に残る
    unknown = set(overrides) - set(p)
    if unknown:
        raise TypeError(f"unknown parameter(s) for {method}: {', '.join(sorted(unknown))}")
    if pitch_floor is not None:
        p["pitch_floor"] = float(pitch_floor)
    if pitch_ceiling is not None:
        p["pitch_ceiling"] = float(pitch_ceiling)
    p.update(overrides)
    p["time_step"] = 0.0 if time_step is None else float(time_step)   # 0 = Praat の自動設定
    return p


def measure_f0(audio, backend: str = "parselmouth", method: str = "raw_ac", time_step=None,
               pitch_floor=None, pitch_ceiling=None, praat_path: str | None = None, **overrides) -> F0Track:
    """F0 の時系列を測る。audio は WAV のパス。

    戻り値の F0Track.provenance に、何で・どう測ったかを残す。
    """
    # Praat は相対パスをスクリプトの置き場所から解決するので、絶対パスにしてから渡す
    audio = os.path.abspath(str(audio))
    p = _params(method, time_step, pitch_floor, pitch_ceiling, overrides)
    t0 = time.perf_counter()
    if backend == "parselmouth":
        times, f0, engine = _f0_parselmouth(audio, method, p)
    elif backend == "praat_cli":
        times, f0, engine = _f0_praat_cli(audio, method, p, praat_path)
    else:
        raise ValueError("backend must be 'parselmouth' or 'praat_cli'")
    elapsed = time.perf_counter() - t0
    prov = {"function": "measure_f0", "backend": backend, "engine": engine, "method": method,
            "audio": os.path.basename(audio), "elapsed_s": round(elapsed, 4),
            **{f"param.{k}": v for k, v in sorted(p.items())}}
    return F0Track(np.asarray(times, float), np.asarray(f0, float), prov)


def _f0_parselmouth(audio, method, p):
    import parselmouth
    engine = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
    snd = parselmouth.Sound(audio)
    # Praat の命令は time_step=0 を「自動」と読むが、Parselmouth の API は正の値か None しか
    # 受け取らない（0.0 を渡すと TypeError になる）。ここで None に移し替える。
    time_step = p["time_step"] or None
    common = dict(time_step=time_step, pitch_floor=p["pitch_floor"], pitch_ceiling=p["pitch_ceiling"],
                  max_number_of_candidates=p["max_candidates"], very_accurate=p["very_accurate"],
                  silence_threshold=p["silence_threshold"], voicing_threshold=p["voicing_threshold"],
                  octave_cost=p["octave_cost"], octave_jump_cost=p["octave_jump_cost"],
                  voiced_unvoiced_cost=p["voiced_unvoiced_cost"])
    if method == "raw_ac":
        pitch = snd.to_pitch_ac(**common)
    elif method == "raw_cc":
        pitch = snd.to_pitch_cc(**common)
    else:
        raise BackendUnavailable(
            f"{engine} has no filtered autocorrelation (added in later Praat versions). "
            "Use backend='praat_cli' with Praat 6.4 or later, or method='raw_ac'.")
    f0 = pitch.selected_array["frequency"].astype(float)
    f0[f0 == 0] = np.nan                 # Parselmouth は無声を 0 で返す。0 は F0 ではないので NaN にする
    return pitch.xs(), f0, engine


_PRAAT_SCRIPT = {
    "raw_ac": 'To Pitch (raw autocorrelation): {time_step}, {pitch_floor}, {pitch_ceiling}, {max_candidates}, '
              '"{very_accurate}", {silence_threshold}, {voicing_threshold}, {octave_cost}, '
              '{octave_jump_cost}, {voiced_unvoiced_cost}',
    "raw_cc": 'To Pitch (raw cross-correlation): {time_step}, {pitch_floor}, {pitch_ceiling}, {max_candidates}, '
              '"{very_accurate}", {silence_threshold}, {voicing_threshold}, {octave_cost}, '
              '{octave_jump_cost}, {voiced_unvoiced_cost}',
    "filtered_ac": 'To Pitch (filtered autocorrelation): {time_step}, {pitch_floor}, {pitch_ceiling}, '
                   '{max_candidates}, "{very_accurate}", {attenuation_at_top}, {silence_threshold}, '
                   '{voicing_threshold}, {octave_cost}, {octave_jump_cost}, {voiced_unvoiced_cost}',
}


def _f0_praat_cli(audio, method, p, praat_path):
    praat = praat_path or find_praat()
    if not praat:
        raise BackendUnavailable("Praat not found. Set PRAAT_PATH or pass praat_path=.")
    engine = praat_version(praat)
    q = dict(p, very_accurate="yes" if p["very_accurate"] else "no")
    # 結果は標準出力（Info 窓）で受け取る。Praat 7 は、スクリプトがファイルを書くことを
    # --FULL-TRUST なしでは許さない（7.0 で入った安全確認）。教材のコードには全権限を与えない。
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "f0.praat"
        script.write_text(
            "form f0\n  sentence wav\nendform\n"
            "snd = Read from file: wav$\n"
            + _PRAAT_SCRIPT[method].format(**q) + "\n"
            "n = Get number of frames\n"
            "for i to n\n"
            "  t = Get time from frame number: i\n"
            '  f = Get value in frame: i, "Hertz"\n'
            "  appendInfoLine: fixed$(t, 6), tab$, f\n"
            "endfor\n", encoding="utf-8")
        r = subprocess.run([praat, "--utf8", "--run", str(script), audio],
                           capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise BackendUnavailable(f"Praat failed ({engine}): {r.stderr.strip()[:400]}")
    times, f0 = [], []
    for line in r.stdout.splitlines():
        if "\t" not in line:
            continue
        t, f = line.split("\t")
        times.append(float(t))
        f0.append(np.nan if "undefined" in f else float(f))
    return np.array(times), np.array(f0), engine


# ---------------------------------------------------------------- フォルマント

def measure_formants(audio, backend: str = "parselmouth", max_formant: float = 5500.0,
                     n_formants: float = 5.0, window_length: float = 0.025, time_step=None,
                     pre_emphasis_from: float = 50.0, praat_path: str | None = None) -> FormantTrack:
    """フォルマントの時系列を Praat の To Formant (burg) で測る。

    max_formant は探索の上限（Praat の Formant ceiling）。内部で 2×max_formant に
    標本化し直される。n_formants は 0.5 刻みで指定でき、LPC の極の数はその2倍になる。
    既定値は Praat の標準値（上限 5500 Hz は成人女性の平均を想定した値）で、
    話者に合うとは限らない。
    """
    audio = os.path.abspath(str(audio))
    p = {"max_formant": float(max_formant), "n_formants": float(n_formants),
         "window_length": float(window_length), "pre_emphasis_from": float(pre_emphasis_from),
         "time_step": 0.0 if time_step is None else float(time_step)}
    if backend == "parselmouth":
        times, f, b, engine = _formant_parselmouth(audio, p)
    elif backend == "praat_cli":
        times, f, b, engine = _formant_praat_cli(audio, p, praat_path)
    else:
        raise ValueError("backend must be 'parselmouth' or 'praat_cli'")
    prov = {"function": "measure_formants", "backend": backend, "engine": engine, "method": "burg",
            "audio": os.path.basename(audio), **{f"param.{k}": v for k, v in sorted(p.items())}}
    return FormantTrack(np.asarray(times, float), np.asarray(f, float), np.asarray(b, float), prov)


def _formant_parselmouth(audio, p):
    import parselmouth
    from parselmouth.praat import call
    engine = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
    fm = call(parselmouth.Sound(audio), "To Formant (burg)", p["time_step"], p["n_formants"],
              p["max_formant"], p["window_length"], p["pre_emphasis_from"])
    times = fm.xs()
    n = int(np.ceil(p["n_formants"]))
    f = np.full((n, len(times)), np.nan)
    b = np.full((n, len(times)), np.nan)
    for i in range(n):
        for j, t in enumerate(times):
            f[i, j] = fm.get_value_at_time(i + 1, t)        # 無ければ nan
            b[i, j] = fm.get_bandwidth_at_time(i + 1, t)
    return times, f, b, engine


def _formant_praat_cli(audio, p, praat_path):
    praat = praat_path or find_praat()
    if not praat:
        raise BackendUnavailable("Praat not found. Set PRAAT_PATH or pass praat_path=.")
    engine = praat_version(praat)
    n = int(np.ceil(p["n_formants"]))
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "formant.praat"
        script.write_text(
            "form formant\n  sentence wav\nendform\n"
            "snd = Read from file: wav$\n"
            "To Formant (burg): {time_step}, {n_formants}, {max_formant}, {window_length}, "
            "{pre_emphasis_from}\n".format(**p) +
            "frames = Get number of frames\n"
            "for i to frames\n"
            "  t = Get time from frame number: i\n"
            "  line$ = fixed$(t, 6)\n"
            f"  for k to {n}\n"
            '    f = Get value at time: k, t, "hertz", "linear"\n'
            '    b = Get bandwidth at time: k, t, "hertz", "linear"\n'
            "    line$ = line$ + tab$ + string$(f) + tab$ + string$(b)\n"
            "  endfor\n"
            "  appendInfoLine: line$\n"
            "endfor\n", encoding="utf-8")
        r = subprocess.run([praat, "--utf8", "--run", str(script), audio],
                           capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise BackendUnavailable(f"Praat failed ({engine}): {r.stderr.strip()[:400]}")
    num = lambda x: np.nan if "undefined" in x else float(x)  # noqa: E731
    rows = [line.split("\t") for line in r.stdout.splitlines() if "\t" in line]
    times = [float(row[0]) for row in rows]
    f = [[num(row[1 + 2 * k]) for row in rows] for k in range(n)]
    b = [[num(row[2 + 2 * k]) for row in rows] for k in range(n)]
    return times, f, b, engine


# ---------------------------------------------------------------- 強度

@dataclass
class IntensityTrack:
    times: np.ndarray            # フレームの中心時刻（Praat の時間座標）
    db: np.ndarray               # dB（基準 2e-5 Pa）。エネルギーが 0 のフレームは NaN
    provenance: dict = field(default_factory=dict)

    def mean(self, tmin: float | None = None, tmax: float | None = None,
             average: str = "energy") -> float:
        """中心が区間内にあるフレームの平均。フレームが無ければ NaN。

        average="energy" はパワーに戻して平均してから dB にする（無信号のフレームは
        パワー 0 として数える）。average="dB" は dB の値をそのまま平均する
        （無信号のフレームは dB で表せないので除く）。
        """
        if average not in ("energy", "dB"):
            raise ValueError("average must be 'energy' or 'dB'")
        sel = np.ones(self.times.size, bool)
        if tmin is not None:
            sel &= self.times >= tmin
        if tmax is not None:
            sel &= self.times <= tmax
        v = self.db[sel]
        if not (~np.isnan(v)).any():
            return float("nan")
        if average == "dB":
            return float(np.nanmean(v))
        return float(10 * np.log10(np.mean(np.where(np.isnan(v), 0.0, 10 ** (v / 10)))))


def measure_intensity(audio, backend: str = "parselmouth", pitch_floor: float = 100.0,
                      time_step=None, subtract_mean: bool = True, db_offset: float = 0.0,
                      praat_path: str | None = None) -> IntensityTrack:
    """強度の時系列を Praat の To Intensity で測る。

    pitch_floor は分析の窓の長さを決める（実効の長さは 3.2 / pitch_floor 秒）。
    db_offset は校正で求めた補正値（dB）。0 のままなら、値は録音のファイル上の大きさで、
    マイクの前の音圧レベルではない。
    """
    audio = os.path.abspath(str(audio))
    p = {"pitch_floor": float(pitch_floor), "subtract_mean": bool(subtract_mean),
         "db_offset": float(db_offset),
         "time_step": 0.0 if time_step is None else float(time_step)}
    if backend == "parselmouth":
        import parselmouth
        engine = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
        it = parselmouth.Sound(audio).to_intensity(p["pitch_floor"], p["time_step"] or None,
                                                   p["subtract_mean"])
        times, db = it.xs(), np.array(it.values[0], float)
    elif backend == "praat_cli":
        praat = praat_path or find_praat()
        out, engine = _run_praat(praat, [
            "To Intensity: {0}, {1}, \"{2}\"".format(p["pitch_floor"], p["time_step"],
                                                     "yes" if subtract_mean else "no"),
            "n = Get number of frames",
            "for i to n",
            "  t = Get time from frame number: i",
            "  v = Get value in frame: i",
            '  appendInfoLine: fixed$(t, 9), tab$, v',
            "endfor"], audio)
        rows = [line.split("\t") for line in out.splitlines() if "\t" in line]
        times = np.array([float(r[0]) for r in rows])
        db = np.array([np.nan if "undefined" in r[1] else float(r[1]) for r in rows])
    else:
        raise ValueError("backend must be 'parselmouth' or 'praat_cli'")
    db = np.where(db <= -250, np.nan, db + p["db_offset"])   # Praat はエネルギー 0 を -300 dB にする
    prov = {"function": "measure_intensity", "backend": backend, "engine": engine,
            "audio": os.path.basename(audio), **{f"param.{k}": v for k, v in sorted(p.items())}}
    return IntensityTrack(np.asarray(times, float), db, prov)


def _run_praat(praat, body, audio):
    """snd に音を読み込んでから body を実行し、標準出力とエンジンの版を返す。"""
    if not praat:
        raise BackendUnavailable("Praat not found. Set PRAAT_PATH or pass praat_path=.")
    engine = praat_version(praat)
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "measure.praat"
        script.write_text("\n".join(["form measure", "  sentence wav", "endform",
                                     "snd = Read from file: wav$", *body]) + "\n",
                          encoding="utf-8")
        r = subprocess.run([praat, "--utf8", "--run", str(script), audio],
                           capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise BackendUnavailable(f"Praat failed ({engine}): {r.stderr.strip()[:400]}")
    return r.stdout, engine


# ---------------------------------------------------------------- CPP / CPPS

@dataclass
class CPPValue:
    value: float                 # dB。平滑化をしていれば CPPS。測れなければ NaN
    provenance: dict = field(default_factory=dict)


def measure_cpp(audio, tmin: float | None = None, tmax: float | None = None,
                backend: str = "parselmouth", pitch_floor: float = 60.0, time_step: float = 0.002,
                max_frequency: float = 5000.0, pre_emphasis_from: float = 50.0,
                subtract_trend: bool = False, time_window: float = 0.01,
                quefrency_window: float = 0.001, peak_floor: float = 60.0,
                peak_ceiling: float = 330.0, tolerance: float = 0.05,
                interpolation: str = "parabolic", trend_qmin: float = 0.001,
                trend_qmax: float = 0.0, trend_type: str = "Straight",
                fit_method: str = "Robust", praat_path: str | None = None) -> CPPValue:
    """区間の CPPS を、PowerCepstrogram の Get CPPS で測る。

    既定の設定は Murton, Hillman & Mehta (2020) が Praat 6.0.40 で使ったもの。
    time_window と quefrency_window を 0 にすると、平滑化をしない CPP になる。
    trend_qmax=0 は、当てはめる範囲の上端を設けないという指定。

    区間が分析窓（6 / pitch_floor 秒）より短いときは NaN にする。Praat はこの場合も
    1フレーム分の数値を返すが、本書はそれを測定値として扱わない。
    """
    audio = os.path.abspath(str(audio))
    if (tmin is None) != (tmax is None):
        raise ValueError("give both tmin and tmax, or neither")
    p = {"pitch_floor": float(pitch_floor), "time_step": float(time_step),
         "max_frequency": float(max_frequency), "pre_emphasis_from": float(pre_emphasis_from),
         "subtract_trend": bool(subtract_trend), "time_window": float(time_window),
         "quefrency_window": float(quefrency_window), "peak_floor": float(peak_floor),
         "peak_ceiling": float(peak_ceiling), "tolerance": float(tolerance),
         "interpolation": interpolation, "trend_qmin": float(trend_qmin),
         "trend_qmax": float(trend_qmax), "trend_type": trend_type, "fit_method": fit_method}
    to_cg = (p["pitch_floor"], p["time_step"], p["max_frequency"], p["pre_emphasis_from"])
    cpps = ("yes" if subtract_trend else "no", p["time_window"], p["quefrency_window"],
            p["peak_floor"], p["peak_ceiling"], p["tolerance"], interpolation,
            p["trend_qmin"], p["trend_qmax"], trend_type, fit_method)
    min_dur = 6.0 / p["pitch_floor"]
    value = float("nan")
    if backend == "parselmouth":
        import parselmouth
        from parselmouth.praat import call
        engine = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
        snd = parselmouth.Sound(audio)
        if tmin is not None:
            snd = snd.extract_part(tmin, tmax)
        dur = snd.duration
        if dur >= min_dur - 1e-9:
            value = call(call(snd, "To PowerCepstrogram", *to_cg), "Get CPPS", *cpps)
    elif backend == "praat_cli":
        praat = praat_path or find_praat()
        args = ", ".join(f'"{a}"' if isinstance(a, str) else str(a) for a in cpps)
        body = ([] if tmin is None else
                [f'snd = Extract part: {tmin}, {tmax}, "rectangular", 1, "no"'])
        body += ["dur = Get total duration",
                 'appendInfoLine: "duration", tab$, dur',
                 f"if dur >= {min_dur - 1e-9}",
                 "  To PowerCepstrogram: {0}, {1}, {2}, {3}".format(*to_cg),
                 f"  x = Get CPPS: {args}",
                 '  appendInfoLine: "cpps", tab$, x',
                 "endif"]
        out, engine = _run_praat(praat, body, audio)
        got = dict(line.split("\t") for line in out.splitlines() if "\t" in line)
        dur = float(got["duration"])
        if "undefined" not in got.get("cpps", "--undefined--"):
            value = float(got["cpps"])
    else:
        raise ValueError("backend must be 'parselmouth' or 'praat_cli'")
    prov = {"function": "measure_cpp", "backend": backend, "engine": engine,
            "audio": os.path.basename(audio), "tmin": tmin, "tmax": tmax,
            "duration_s": round(float(dur), 6),
            **{f"param.{k}": v for k, v in sorted(p.items())}}
    return CPPValue(float(value), prov)
