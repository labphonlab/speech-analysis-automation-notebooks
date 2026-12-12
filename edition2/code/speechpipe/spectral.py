"""スペクトルの形を数にする（スペクトルモーメントと傾斜）。第6章。

摩擦音のように、共鳴の番号（F1、F2 …）で表しにくい音のためのもの。区間を1つ切り出し、
その1枚のスペクトルから、重心・標準偏差・歪度・尖度と、傾斜（dB/kHz）を出す。

値は設定で変わるので、窓・帯域・プリエンファシス・パワーの指数・0 の詰め方を引数にし、
すべて provenance に残す。同じ手順を3つのエンジンで走らせて比べられる。

  backend="parselmouth" … Praat 6.1.38 の命令（Parselmouth 0.4.7）
  backend="praat_cli"   … 手元の Praat 本体（7.0.x など）の命令
  backend="numpy"       … Praat を使わない実装。マルチテーパー法はここだけ

定義（f は周波数、|X(f)| はスペクトルの振幅、p はパワーの指数）:

  重心     fc = Σ f·|X|^p / Σ |X|^p
  標準偏差 sqrt(m2)          m_n = Σ (f - fc)^n·|X|^p / Σ |X|^p
  歪度     m3 / m2^1.5
  尖度     m4 / m2^2 - 3     （正規分布の形で 0）

後半の two_tones・shaped_noise は、正解の分かる検証用の信号を作る。
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .measure import BackendUnavailable, find_praat, praat_version
from .synth import Signal

WINDOWS = ("rectangular", "hanning", "hamming")
_PRAAT_WINDOW = {"rectangular": "rectangular", "hanning": "Hanning", "hamming": "Hamming"}


@dataclass
class SpectrumShape:
    cog_hz: float            # 重心
    sd_hz: float             # 標準偏差
    skew: float              # 歪度
    kurtosis: float          # 尖度（3 を引いた値）
    tilt_db_per_khz: float   # tilt_band の中で、dB を周波数（kHz）に回帰した傾き
    provenance: dict = field(default_factory=dict)


# ---------------------------------------------------------------- スペクトルから数へ

def spectral_moments(freqs, power_spec, power: float = 2.0) -> tuple[float, float, float, float]:
    """周波数と |X|^2 の列から、重心・標準偏差・歪度・尖度を出す。

    power は重みの指数 p。重みは |X|^p = (|X|^2)^(p/2)。合計で割るので、
    スペクトル全体を何倍しても値は変わらない。
    """
    f = np.asarray(freqs, float)
    w = np.asarray(power_spec, float) ** (power / 2)
    total = w.sum()
    if not total > 0:
        return (float("nan"),) * 4
    w = w / total
    cog = float((f * w).sum())
    m2, m3, m4 = (float(((f - cog) ** n * w).sum()) for n in (2, 3, 4))
    if m2 <= 0:
        return cog, 0.0, float("nan"), float("nan")
    return cog, m2 ** 0.5, m3 / m2 ** 1.5, m4 / m2 ** 2 - 3


def spectral_tilt(freqs, power_spec, fmin: float, fmax: float) -> float:
    """fmin〜fmax のビンの dB 値を、周波数（kHz）に最小二乗で回帰した傾き（dB/kHz）。

    値が 0 のビンは dB にできないので除く。ビンが2本未満なら NaN。
    """
    f = np.asarray(freqs, float)
    s = np.asarray(power_spec, float)
    sel = (f >= fmin) & (f <= fmax) & (s > 0)
    if sel.sum() < 2:
        return float("nan")
    return float(np.polyfit(f[sel] / 1000, 10 * np.log10(s[sel]), 1)[0])


# ---------------------------------------------------------------- 区間を測る

def measure_spectrum_shape(audio, start: float, end: float, backend: str = "parselmouth",
                           window: str = "hamming", band=(500.0, None),
                           pre_emphasis_from: float | None = None, power: float = 2.0,
                           zero_pad: bool = True, tilt_band=None, tapers: int = 7,
                           nw: float = 4.0, praat_path: str | None = None) -> SpectrumShape:
    """audio（WAV のパス）の start〜end 秒を1枚の窓にして、スペクトルの形を測る。

    window     … "rectangular"・"hanning"・"hamming"。numpy では "multitaper" も使える
                 （tapers 個の直交する窓で出したパワースペクトルを平均する）。
    band       … (下限, 上限) Hz。外のビンを 0 にする。上限 None はナイキスト周波数。
    pre_emphasis_from … 指定すると、切り出した後の区間にプリエンファシスを掛ける。
    zero_pad   … True なら、長さが2のべき乗になるまで 0 を詰める（Praat の To Spectrum の Fast）。
    tilt_band  … 傾斜を回帰する範囲。None なら band と同じ。

    既定値（ハミング窓、下限 500 Hz、プリエンファシスなし、p=2）は本書の実験の基準で、
    標準の設定ではない。
    """
    if window not in WINDOWS + ("multitaper",):
        raise ValueError(f"window must be one of {WINDOWS + ('multitaper',)}")
    if window == "multitaper" and backend != "numpy":
        raise ValueError("window='multitaper' needs backend='numpy'")
    if not end > start:
        raise ValueError("end must be later than start")
    import soundfile as sf
    audio = os.path.abspath(str(audio))
    p = {"start": float(start), "end": float(end), "window": window,
         "band_low": float(band[0]), "band_high": None if band[1] is None else float(band[1]),
         "pre_emphasis_from": None if pre_emphasis_from is None else float(pre_emphasis_from),
         "power": float(power), "zero_pad": bool(zero_pad)}
    run = {"parselmouth": _spectrum_parselmouth, "praat_cli": _spectrum_praat_cli,
           "numpy": _spectrum_numpy}.get(backend)
    if run is None:
        raise ValueError("backend must be 'parselmouth', 'praat_cli' or 'numpy'")
    extra = {"tapers": int(tapers), "nw": float(nw)} if window == "multitaper" else {}
    kwargs = {"praat_path": praat_path} if backend == "praat_cli" else extra
    freqs, spec, moments, engine, n_samples = run(audio, p, **kwargs)
    high = p["band_high"] if p["band_high"] is not None else float(freqs[-1])
    if high > freqs[-1] * (1 + 1e-9):
        raise ValueError(f"upper band limit {high} Hz is above the Nyquist frequency {freqs[-1]:.0f} Hz")
    lo, hi = tilt_band if tilt_band is not None else (p["band_low"], high)
    tilt = spectral_tilt(freqs, spec, max(lo, p["band_low"]), min(hi, high))
    prov = {"function": "measure_spectrum_shape", "backend": backend, "engine": engine,
            "audio": os.path.basename(audio), "sampling_rate": sf.info(audio).samplerate,
            "n_samples": n_samples,
            "tilt_low": float(max(lo, p["band_low"])), "tilt_high": float(min(hi, high)),
            "kurtosis_definition": "m4/m2^2 - 3",
            **{f"param.{k}": v for k, v in sorted({**p, **extra}.items())}}
    return SpectrumShape(*moments, tilt, prov)


def _band_formula(p) -> str:
    cond = f"x < {p['band_low']}"
    if p["band_high"] is not None:
        cond += f" or x > {p['band_high']}"
    return f"if {cond} then 0 else self fi"


def _spectrum_parselmouth(audio, p):
    import parselmouth
    from parselmouth.praat import call
    engine = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
    shape = getattr(parselmouth.WindowShape, p["window"].upper())
    part = parselmouth.Sound(audio).extract_part(p["start"], p["end"], window_shape=shape)
    if p["pre_emphasis_from"] is not None:
        part.pre_emphasize(p["pre_emphasis_from"], normalize=False)
    sp = part.to_spectrum(fast=p["zero_pad"])
    call(sp, "Formula", _band_formula(p))
    q = p["power"]
    moments = (sp.get_centre_of_gravity(q), sp.get_standard_deviation(q),
               sp.get_skewness(q), sp.get_kurtosis(q))
    return sp.xs(), (sp.values ** 2).sum(axis=0), moments, engine, part.n_samples


def _spectrum_praat_cli(audio, p, praat_path=None):
    praat = praat_path or find_praat()
    if not praat:
        raise BackendUnavailable("Praat not found. Set PRAAT_PATH or pass praat_path=.")
    engine = praat_version(praat)
    lines = [
        "form spectrum", "  sentence wav", "endform",
        "snd = Read from file: wav$",
        f'part = Extract part: {p["start"]}, {p["end"]}, "{_PRAAT_WINDOW[p["window"]]}", 1, "no"',
        "n = Get number of samples",
    ]
    if p["pre_emphasis_from"] is not None:
        # 新しい Sound ができる。振幅の尺度が変わっても、モーメントと傾斜は変わらない
        lines.append(f"Filter (pre-emphasis): {p['pre_emphasis_from']}")
    lines += [
        f'spec = To Spectrum: "{"yes" if p["zero_pad"] else "no"}"',
        f'Formula: "{_band_formula(p)}"',
        f"c = Get centre of gravity: {p['power']}",
        f"d = Get standard deviation: {p['power']}",
        f"s = Get skewness: {p['power']}",
        f"k = Get kurtosis: {p['power']}",
        'appendInfoLine: "M", tab$, c, tab$, d, tab$, s, tab$, k, tab$, n',
        "bins = Get number of bins",
        "for i to bins",
        "  f = Get frequency from bin number: i",
        "  re = Get real value in bin: i",
        "  im = Get imaginary value in bin: i",
        "  appendInfoLine: f, tab$, re * re + im * im",
        "endfor",
    ]
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "spectrum.praat"
        script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        r = subprocess.run([praat, "--utf8", "--run", str(script), audio],
                           capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise BackendUnavailable(f"Praat failed ({engine}): {r.stderr.strip()[:400]}")
    num = lambda x: float("nan") if "undefined" in x else float(x)  # noqa: E731
    rows = [line.split("\t") for line in r.stdout.splitlines() if "\t" in line]
    head = rows[0]
    moments = tuple(num(x) for x in head[1:5])
    freqs = np.array([float(row[0]) for row in rows[1:]])
    spec = np.array([float(row[1]) for row in rows[1:]])
    return freqs, spec, moments, engine, int(head[5])


def _window(name: str, n: int) -> np.ndarray:
    """標本の中心の位置で窓を計算する（Praat 7.0.03 の Extract part と同じ値になる）。"""
    if name == "rectangular":
        return np.ones(n)
    a = 0.5 if name == "hanning" else 0.54
    return a - (1 - a) * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)


def _spectrum_numpy(audio, p, tapers: int = 7, nw: float = 4.0):
    import soundfile as sf
    x, fs = sf.read(audio, dtype="float64")
    if x.ndim != 1:
        raise ValueError("measure_spectrum_shape expects a mono file")
    # 標本の時刻は区間の中心 x1 + i*dx（x1 = dx/2）。Praat と同じ式で、start〜end に入る標本を取る
    dx = 1 / fs
    i0 = max(int(np.ceil((p["start"] - dx / 2) / dx)), 0)
    i1 = min(int(np.floor((p["end"] - dx / 2) / dx)), x.size - 1)
    seg = x[i0:i1 + 1]
    n = seg.size
    if n < 2:
        raise ValueError("the interval holds fewer than 2 samples")
    if p["window"] == "multitaper":
        from scipy.signal.windows import dpss
        wins = dpss(n, nw, tapers)                      # [tapers, n]
    else:
        wins = _window(p["window"], n)[None, :]
    seg = seg * wins                                    # [窓の数, n]
    if p["pre_emphasis_from"] is not None:
        a = np.exp(-2 * np.pi * p["pre_emphasis_from"] / fs)
        seg = np.concatenate([seg[:, :1], seg[:, 1:] - a * seg[:, :-1]], axis=1)
    n_fft = 1 << int(np.ceil(np.log2(n))) if p["zero_pad"] else n
    spec = (np.abs(np.fft.rfft(seg, n_fft, axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(n_fft, 1 / fs)
    spec[freqs < p["band_low"]] = 0
    if p["band_high"] is not None:
        spec[freqs > p["band_high"]] = 0
    engine = f"numpy {np.__version__}"
    return freqs, spec, spectral_moments(freqs, spec, p["power"]), engine, n


# ---------------------------------------------------------------- 正解の分かる検証用の信号

def two_tones(freqs=(3000, 7000), amps=(0.4, 0.2), dur: float = 0.04, fs: int = 44100) -> Signal:
    """2つ以上の正弦波の和。区間に整数回の周期が入れば、モーメントは手で計算できる。"""
    t = np.arange(int(round(dur * fs))) / fs
    y = sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(freqs, amps))
    return Signal(y, fs, np.full(t.size, np.nan),
                  {"kind": "two_tones", "freqs": tuple(freqs), "amps": tuple(amps)})


def shaped_noise(psd, dur: float = 0.1, fs: int = 44100, seed: int = 0) -> Signal:
    """パワースペクトルの形 psd(f) を指定した雑音。位相は乱数。

    psd は周波数（Hz）の配列を受け取り、相対的なパワーを返す関数。1本ごとの振幅は
    正規乱数で揺れるので、1枚のスペクトルは psd の周りに散らばる。
    """
    rng = np.random.default_rng(seed)
    n = int(round(dur * fs))
    f = np.fft.rfftfreq(n, 1 / fs)
    z = rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)
    y = np.fft.irfft(z * np.sqrt(psd(f)), n)
    y = 0.25 * y / np.max(np.abs(y))
    return Signal(y, fs, np.full(n, np.nan), {"kind": "shaped_noise", "seed": seed})


def true_moments(psd, band=(500.0, None), power: float = 2.0, fs: int = 44100) -> tuple:
    """shaped_noise の「形そのもの」のモーメント（1 Hz 刻みで計算する）。"""
    high = fs / 2 if band[1] is None else band[1]
    f = np.arange(band[0], high + 0.5, 1.0)
    return spectral_moments(f, psd(f), power)


def _peak(f, freq, bw):
    """周波数 freq で 1、半値幅 bw の山（共鳴の形）。"""
    return 1 / (1 + ((f - freq) / (bw / 2)) ** 2)


def _frication(f, peaks):
    """摩擦音らしい形: 山の和（低域は弱める）＋低域の暗騒音＋ごく弱い平らな雑音。"""
    body = sum(g * _peak(f, fr, bw) for g, fr, bw in peaks)
    highpass = (f / 2000) ** 4 / (1 + (f / 2000) ** 4)
    rumble = 1.0 / (1 + (f / 200) ** 4)
    return body * highpass + rumble + 0.002


def s_like_psd(f):
    """/s/ に似せた形（本書で置いた値。実際の摩擦音の代表値ではない）。"""
    return _frication(np.asarray(f, float), ((1.0, 6500, 1500), (0.5, 9500, 2500)))


def sh_like_psd(f):
    """/ʃ/ に似せた形（同上）。"""
    return _frication(np.asarray(f, float), ((1.0, 3000, 900), (0.4, 5000, 2000)))
