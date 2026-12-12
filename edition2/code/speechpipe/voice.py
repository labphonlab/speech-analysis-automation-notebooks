"""周期性と声質の指標（HNR・jitter・shimmer）と、正解の分かる合成音。

measure_voice は、区間1つにつき1組の値を返す。測れなかった値は 0 ではなく NaN にする。

測り方は Praat の GUI（pitch settings の「声の分析に最適化」）にそろえる。

  1. raw cross-correlation の Pitch を作る
  2. Sound と Pitch から PointProcess（周期ごとの点列）を作る
  3. jitter は点列から、shimmer は点列と音から、HNR は Harmonicity (cc) から読む

perturbed_vowel は、周期の揺れ・振幅の揺れ・雑音の量を指定して母音らしい音を作る。
指定どおりに作った周期と振幅の列から、正解の jitter と shimmer を計算して meta に残す。
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .measure import BackendUnavailable, find_praat, praat_version
from .synth import Signal, _resonator

FS_VOICE = 44100
VOWEL_A = ((700, 80), (1200, 90), (2600, 120))
MEASURES = ("jitter_local", "jitter_rap", "jitter_ppq5", "shimmer_local", "shimmer_local_db",
            "shimmer_apq3", "shimmer_apq11", "hnr_db")


# ---------------------------------------------------------------- 合成音

def local_perturbation(x) -> float:
    """隣どうしの差の絶対値の平均を、全体の平均で割る（Praat の local と同じ定義）。"""
    x = np.asarray(x, float)
    if x.size < 2:
        return float("nan")
    return float(np.mean(np.abs(np.diff(x))) / np.mean(x))


def perturbed_vowel(f0=120.0, dur: float = 1.0, jitter: float = 0.0, shimmer: float = 0.0,
                    hnr_db: float | None = None, formants=VOWEL_A, fs: int = FS_VOICE,
                    rms: float = 0.05, seed: int = 0) -> Signal:
    """周期の揺れ・振幅の揺れ・雑音の量を指定して、母音らしい音を作る。

    f0       … Hz。（始め, 終わり）の組を渡すと、区間の中で滑らかに動かす。
    jitter   … 周期ごとに掛ける相対的な揺れの標準偏差（0.01 = 1%）。
    shimmer  … 周期ごとのパルスの大きさに掛ける相対的な揺れの標準偏差。
    hnr_db   … 周期成分と雑音のエネルギー比（dB）。None なら雑音を足さない。
    rms      … 周期成分の実効値。Praat はこれを Pa と読む（0.05 は約 68 dB）。

    正解は meta に入れる。jitter_local と shimmer_local は、指定した標準偏差ではなく、
    実際に作った周期とパルスの列から計算した値である。
    """
    rng = np.random.default_rng(seed)
    f_start, f_end = (f0, f0) if np.isscalar(f0) else f0
    # 周期は1つずつ決める。標本化の格子に丸めず、窓つき sinc で小数点以下の位置に置く
    times, amps = [], []
    t = 0.005
    while t < dur - 0.005:
        f_now = f_start * (f_end / f_start) ** (t / dur)
        times.append(t)
        amps.append(max(0.05, 1.0 + shimmer * rng.standard_normal()))
        t += max(0.3, 1.0 + jitter * rng.standard_normal()) / f_now
    times, amps = np.array(times), np.array(amps)
    n = int(round(dur * fs))
    x = np.zeros(n)
    half = 32
    for tk, ak in zip(times, amps):
        pos = tk * fs
        i = np.arange(int(pos) - half, int(pos) + half + 1)
        i = i[(i >= 0) & (i < n)]
        d = i - pos
        x[i] += ak * np.sinc(d) * (0.5 + 0.5 * np.cos(np.pi * d / (half + 1)))

    def shape(y):
        # 声門波と唇からの放射を合わせて約 -6 dB/oct にし、フォルマントの共鳴を重ねる
        y = lfilter([1.0], [1.0, -np.exp(-2 * np.pi * 100 / fs)], y)
        for freq, bw in formants:
            y = _resonator(y, freq, bw, fs)
        return y

    y = shape(x)
    y *= rms / np.sqrt(np.mean(y ** 2))
    if hnr_db is not None:
        noise = shape(rng.standard_normal(n))
        noise *= np.sqrt(np.mean(y ** 2) / np.mean(noise ** 2) / 10 ** (hnr_db / 10))
        y = y + noise
    ramp = int(0.01 * fs)
    env = np.ones(n)
    env[:ramp] = np.linspace(0, 1, ramp)
    env[-ramp:] = np.linspace(1, 0, ramp)
    y = y * env
    f0_true = f_start * (f_end / f_start) ** (np.arange(n) / fs / dur)
    periods = np.diff(times)
    meta = {"kind": "perturbed_vowel", "seed": seed, "hnr_db": hnr_db,
            "jitter_sd": jitter, "shimmer_sd": shimmer,
            "jitter_local": local_perturbation(periods),
            "shimmer_local": local_perturbation(amps),
            "pulse_times": times, "amplitudes": amps}
    return Signal(y, fs, f0_true, meta)


def connect(signals, gap_s: float = 0.08) -> tuple[Signal, list]:
    """合成音を無音をはさんでつなぐ。戻り値の2つ目は、各音の（開始, 終了）の秒。"""
    fs = signals[0].fs
    gap = np.zeros(int(round(gap_s * fs)))
    parts, f0, spans, n = [gap], [np.full(gap.size, np.nan)], [], gap.size
    for s in signals:
        spans.append((n / fs, (n + s.samples.size) / fs))
        parts += [s.samples, gap]
        f0 += [s.f0_true, np.full(gap.size, np.nan)]
        n += s.samples.size + gap.size
    return Signal(np.concatenate(parts), fs, np.concatenate(f0), {"kind": "connected"}), spans


# ---------------------------------------------------------------- 測定

@dataclass
class VoiceMeasures:
    """区間1つ分の測定値。jitter と shimmer は比（0.01 = 1%）、HNR は dB。"""
    jitter_local: float
    jitter_rap: float
    jitter_ppq5: float
    shimmer_local: float
    shimmer_local_db: float
    shimmer_apq3: float
    shimmer_apq11: float
    hnr_db: float
    n_periods: int
    provenance: dict = field(default_factory=dict)

    def row(self) -> dict:
        """測定表の1行にする（値と来歴を1つの dict に）。"""
        return {**{k: getattr(self, k) for k in MEASURES}, "n_periods": self.n_periods,
                **self.provenance}


def measure_voice(audio, tmin: float | None = None, tmax: float | None = None,
                  backend: str = "parselmouth", pitch_floor: float = 75.0,
                  pitch_ceiling: float = 600.0, silence_threshold: float = 0.1,
                  praat_path: str | None = None) -> VoiceMeasures:
    """区間（tmin〜tmax 秒。省略すれば全体）の jitter・shimmer・HNR を測る。

    周期の長さの下限・上限は、Praat の manual（Voice 2. Jitter）にある GUI の決め方
    （0.8 / pitch_ceiling と 1.25 / pitch_floor）を使う。周期の長さの比の上限は 1.3、
    振幅の比の上限は 1.6 である。
    """
    audio = os.path.abspath(str(audio))
    p = {"pitch_floor": float(pitch_floor), "pitch_ceiling": float(pitch_ceiling),
         "silence_threshold": float(silence_threshold),
         "period_floor": 0.8 / pitch_ceiling, "period_ceiling": 1.25 / pitch_floor,
         "max_period_factor": 1.3, "max_amplitude_factor": 1.6}
    t = (0.0 if tmin is None else float(tmin), 0.0 if tmax is None else float(tmax))
    if backend == "parselmouth":
        values, engine = _voice_parselmouth(audio, p, t)
    elif backend == "praat_cli":
        values, engine = _voice_praat_cli(audio, p, t, praat_path)
    else:
        raise ValueError("backend must be 'parselmouth' or 'praat_cli'")
    n_periods = int(values.pop("n_periods"))
    prov = {"function": "measure_voice", "backend": backend, "engine": engine,
            "audio": os.path.basename(audio), "tmin": tmin, "tmax": tmax,
            **{f"param.{k}": v for k, v in sorted(p.items())}}
    return VoiceMeasures(**values, n_periods=n_periods, provenance=prov)


# Praat の命令名と、PointProcess だけ（jitter）か Sound も要る（shimmer）か
_JITTER = {"jitter_local": "Get jitter (local)", "jitter_rap": "Get jitter (rap)",
           "jitter_ppq5": "Get jitter (ppq5)"}
_SHIMMER = {"shimmer_local": "Get shimmer (local)", "shimmer_local_db": "Get shimmer (local_dB)",
            "shimmer_apq3": "Get shimmer (apq3)", "shimmer_apq11": "Get shimmer (apq11)"}


def _voice_parselmouth(audio, p, t):
    import parselmouth
    from parselmouth.praat import call
    engine = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
    snd = parselmouth.Sound(audio)
    pitch = call(snd, "To Pitch (cc)", 0.0, p["pitch_floor"], 15, False, 0.03, 0.45,
                 0.01, 0.35, 0.14, p["pitch_ceiling"])
    points = call([snd, pitch], "To PointProcess (cc)")
    jit = (t[0], t[1], p["period_floor"], p["period_ceiling"], p["max_period_factor"])
    values = {"n_periods": call(points, "Get number of periods", *jit)}
    for key, cmd in _JITTER.items():
        values[key] = call(points, cmd, *jit)
    for key, cmd in _SHIMMER.items():
        values[key] = call([snd, points], cmd, *jit, p["max_amplitude_factor"])
    harm = call(snd, "To Harmonicity (cc)", 0.01, p["pitch_floor"], p["silence_threshold"], 1.0)
    values["hnr_db"] = call(harm, "Get mean", t[0], t[1])   # 無音のフレーム（-200 dB）は除かれる
    return values, engine


def _voice_praat_cli(audio, p, t, praat_path):
    praat = praat_path or find_praat()
    if not praat:
        raise BackendUnavailable("Praat not found. Set PRAAT_PATH or pass praat_path=.")
    engine = praat_version(praat)
    jit = "{0}, {1}, {period_floor}, {period_ceiling}, {max_period_factor}".format(*t, **p)
    lines = [
        "form voice", "  sentence wav", "endform",
        "snd = Read from file: wav$",
        "pitch = To Pitch (raw cross-correlation): 0, {pitch_floor}, {pitch_ceiling}, 15, "
        '"no", 0.03, 0.45, 0.01, 0.35, 0.14'.format(**p),
        "selectObject: snd, pitch",
        "points = To PointProcess (cc)",
        f"x = Get number of periods: {jit}",
        'appendInfoLine: "n_periods", tab$, x',
    ]
    for key, cmd in _JITTER.items():
        lines += [f"x = {cmd}: {jit}", f'appendInfoLine: "{key}", tab$, x']
    lines.append("selectObject: snd, points")
    for key, cmd in _SHIMMER.items():
        lines += [f"x = {cmd}: {jit}, {p['max_amplitude_factor']}",
                  f'appendInfoLine: "{key}", tab$, x']
    lines += [
        "selectObject: snd",
        f"To Harmonicity (cc): 0.01, {p['pitch_floor']}, {p['silence_threshold']}, 1.0",
        f"x = Get mean: {t[0]}, {t[1]}",
        'appendInfoLine: "hnr_db", tab$, x',
    ]
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "voice.praat"
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        r = subprocess.run([praat, "--utf8", "--run", str(script), audio],
                           capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise BackendUnavailable(f"Praat failed ({engine}): {r.stderr.strip()[:400]}")
    values = {}
    for line in r.stdout.splitlines():
        if "\t" in line:
            key, v = line.split("\t")
            values[key] = float("nan") if "undefined" in v else float(v)
    return values, engine
