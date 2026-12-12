"""既知の正解を持つ合成音を作る。

本書の基本実習は、購入者全員が使える教材データで成り立たせる。そのために、
F0・有声区間・VOT が「作った時点で分かっている」合成音を使う。
ここで作る音は音声の自然さを目指したものではなく、測定の検証用である。
"""
from __future__ import annotations

import wave
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

FS = 16000


def _resonator(x: np.ndarray, freq: float, bw: float, fs: int) -> np.ndarray:
    """2次の共振器（Klatt 型）。フォルマントの代わりに使う。"""
    r = np.exp(-np.pi * bw / fs)
    theta = 2 * np.pi * freq / fs
    a = [1.0, -2 * r * np.cos(theta), r * r]
    b = [1.0 - 2 * r * np.cos(theta) + r * r]
    return lfilter(b, a, x)


def vowel_like(f0_hz: np.ndarray, fs: int = FS, formants=((700, 80), (1200, 90), (2600, 120)),
               jitter: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """サンプルごとの F0 列から、母音らしい有声音を作る。

    音源は -12 dB/oct で減衰する高調波列（位相累積で作るので F0 が動いても連続）。
    jitter は周期ごとではなく、サンプルごとの F0 に乗せる相対的な揺れ（標準偏差）。
    """
    rng = rng or np.random.default_rng(0)
    f0 = np.asarray(f0_hz, dtype=float)
    if jitter > 0:
        f0 = f0 * (1 + jitter * rng.standard_normal(f0.size))
    phase = 2 * np.pi * np.cumsum(f0) / fs
    src = np.zeros_like(f0)
    n_harm = int((fs / 2) // max(np.min(f0), 40.0))
    for k in range(1, n_harm + 1):
        amp = 1.0 / (k * k)
        alias = (k * f0) < (fs / 2)          # ナイキストを超える高調波は落とす
        src += amp * np.sin(k * phase) * alias
    y = src
    for fr, bw in formants:
        y = _resonator(y, fr, bw, fs)
    return y / (np.max(np.abs(y)) + 1e-12)


@dataclass
class Signal:
    """合成音と、その正解（ground truth）。"""
    samples: np.ndarray
    fs: int
    f0_true: np.ndarray            # サンプルごとの F0。無声は NaN
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.samples.size / self.fs

    def true_f0_at(self, t: np.ndarray) -> np.ndarray:
        idx = np.clip(np.round(np.asarray(t) * self.fs).astype(int), 0, self.samples.size - 1)
        return self.f0_true[idx]


def static_vowel(formants, f0: float = 120.0, dur: float = 0.5, fs: int = FS) -> Signal:
    """フォルマントを指定して、定常母音を作る（フォルマント測定の検証用）。

    formants は (周波数, 帯域幅) の並び。vowel_like の出力に、唇からの放射にあたる
    1次差分（約 +6 dB/oct）を掛ける。母音のスペクトルはおよそ -6 dB/oct で下がるという、
    Praat のプリエンファシスが前提にしている形にそろえるためである。
    正解のフォルマントは meta["formants"] に入れる。
    """
    n = int(round(dur * fs))
    y = vowel_like(np.full(n, float(f0)), fs, formants=formants)
    y = np.diff(y, prepend=y[0])
    ramp = int(0.01 * fs)
    env = np.ones(n)
    env[:ramp] = np.linspace(0, 1, ramp)
    env[-ramp:] = np.linspace(1, 0, ramp)
    y = 0.5 * y * env / np.max(np.abs(y))
    return Signal(y, fs, np.full(n, float(f0)),
                  {"kind": "static_vowel", "f0": float(f0), "formants": [tuple(f) for f in formants]})


def f0_test_signal(kind: str = "steady", fs: int = FS, seed: int = 0) -> Signal:
    """F0 測定の比較に使う合成音。前後と中央に無声区間（無音または雑音）を置く。

    kind:
      steady150  … 150 Hz 一定
      steady100 / steady220 / steady300
      glide      … 100→250 Hz の上昇（1 s）
      fall       … 250→90 Hz の下降
      low60      … 60 Hz（低い声・きしみ声の帯域。pitch floor の設定の効果を見る）
      jitter     … 150 Hz に 2% の揺れ
      noisy10    … 150 Hz に SNR 10 dB の白色雑音
    """
    rng = np.random.default_rng(seed)
    seg = lambda s: int(round(s * fs))  # noqa: E731
    lead, gap, tail = 0.20, 0.15, 0.20
    v1 = v2 = 0.50

    def contour(n, a, b=None):
        return np.full(n, a, float) if b is None else np.geomspace(a, b, n)

    table = {
        "steady150": (150, None), "steady100": (100, None), "steady220": (220, None),
        "steady300": (300, None), "glide": (100, 250), "fall": (250, 90),
        "low60": (60, None), "jitter": (150, None), "noisy10": (150, None),
    }
    if kind not in table:
        raise ValueError(f"unknown kind: {kind}")
    a, b = table[kind]
    n1, n2 = seg(v1), seg(v2)
    c1 = contour(n1, a, None if b is None else np.sqrt(a * b))
    c2 = contour(n2, a if b is None else np.sqrt(a * b), b)
    jit = 0.02 if kind == "jitter" else 0.0
    voiced1 = vowel_like(c1, fs, jitter=jit, rng=rng)
    voiced2 = vowel_like(c2, fs, jitter=jit, rng=rng)
    # 中央の無声区間は摩擦音らしい雑音（有声と誤判定されないかを見る）
    fric = _resonator(rng.standard_normal(seg(gap)), 4500, 1500, fs)
    fric = 0.15 * fric / np.max(np.abs(fric))
    x = np.concatenate([np.zeros(seg(lead)), 0.8 * voiced1, fric, 0.8 * voiced2, np.zeros(seg(tail))])
    f0 = np.concatenate([np.full(seg(lead), np.nan), c1, np.full(seg(gap), np.nan), c2,
                         np.full(seg(tail), np.nan)])
    if kind == "noisy10":
        p_sig = np.mean(x[~np.isnan(f0)] ** 2)
        x = x + rng.standard_normal(x.size) * np.sqrt(p_sig / 10 ** (10 / 10))
    x = 0.5 * x / np.max(np.abs(x))
    return Signal(x, fs, f0, {"kind": kind, "seed": seed})


def stop_vowel(vot_ms: float, fs: int = FS, f0: float = 120.0, seed: int = 0,
               closure_s: float = 0.10, vowel_s: float = 0.25, lead_s: float = 0.15) -> tuple[Signal, dict]:
    """既知の VOT を持つ「閉鎖＋破裂＋母音」を作る。

    vot_ms > 0 … 破裂のあと（帯気雑音をはさんで）声帯振動が始まる（例: 英語の /p/）。
    vot_ms < 0 … 破裂の前から声帯振動がある（先行有声。例: 有声破裂音の voicing lead）。
    戻り値の dict に、破裂（release）と声帯振動開始（voicing）の正解時刻を入れる。
    """
    rng = np.random.default_rng(seed)
    n = lambda s: int(round(s * fs))  # noqa: E731
    vot = vot_ms / 1000.0
    t_release = lead_s + closure_s
    t_voicing = t_release + vot
    total = t_release + max(vot, 0) + vowel_s + 0.10
    x = np.zeros(n(total))
    f0_true = np.full(x.size, np.nan)
    # 破裂: 3 ms の短いインパルス的な雑音
    b0 = n(t_release)
    burst = rng.standard_normal(n(0.003)) * np.hanning(n(0.003))
    x[b0:b0 + burst.size] += 0.9 * burst
    # 帯気雑音（正の VOT のときだけ。破裂から声帯振動開始まで）
    if vot > 0:
        asp = _resonator(rng.standard_normal(n(vot)), 1500, 2000, fs)
        asp = 0.12 * asp / np.max(np.abs(asp)) * np.linspace(1, 0.6, asp.size)
        x[b0:b0 + asp.size] += asp
    # 声帯振動: t_voicing から母音の終わりまで。閉鎖中（負の VOT）は弱い低域の振動（voice bar）
    v0 = n(t_voicing)
    v_end = n(t_release + max(vot, 0) + vowel_s)
    voiced = vowel_like(np.full(v_end - v0, f0), fs)
    amp = np.ones(voiced.size)
    if vot < 0:
        amp[: b0 - v0] = 0.15   # 閉鎖中の声帯振動は弱い
    x[v0:v_end] += 0.7 * voiced * amp
    f0_true[v0:v_end] = f0
    x = 0.5 * x / np.max(np.abs(x))
    truth = {"release": t_release, "voicing": t_voicing, "vot_ms": vot_ms}
    return Signal(x, fs, f0_true, {"kind": "stop_vowel", **truth}), truth


def write_wav(path, sig: Signal) -> None:
    """16 bit PCM で書く（標準ライブラリだけで書けるので環境差が出ない）。"""
    pcm = np.clip(np.round(sig.samples * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sig.fs)
        w.writeframes(pcm.tobytes())
