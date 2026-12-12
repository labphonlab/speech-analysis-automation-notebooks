"""標本化周波数の変換: 折り返し、時間のずれ、鳴きを測る（第13章）。

48,000 Hz の純音とパルスを 16,000 Hz に変換して比べる。librosa と ffmpeg は、
入っていれば比べる。

    python3 experiments/edit_resample.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import edit      # noqa: E402

SR, NEW = 48000, 16000
T = (np.arange(SR) + 0.5) / SR          # Praat の座標（標本の中心）


def methods() -> dict:
    m = {"x[::3]（間引くだけ）": lambda x: x[::3],
         "Praat Resample（precision 50）": lambda x: edit.resample(x, SR, NEW),
         "scipy.signal.resample": lambda x: signal.resample(x, len(x) // 3),
         "scipy.signal.resample_poly": lambda x: signal.resample_poly(x, 1, 3)}
    try:
        import librosa
        m["librosa.resample（soxr_hq）"] = lambda x: librosa.resample(x, orig_sr=SR, target_sr=NEW)
    except ImportError:
        pass
    if shutil.which("ffmpeg"):
        def ffmpeg(x):
            with tempfile.TemporaryDirectory() as d:
                sf.write(f"{d}/i.wav", x, SR, subtype="DOUBLE")
                subprocess.run(["ffmpeg", "-v", "error", "-i", f"{d}/i.wav", "-ar", str(NEW),
                                "-c:a", "pcm_f64le", f"{d}/o.wav"], check=True)
                return sf.read(f"{d}/o.wav")[0]
        m["ffmpeg -ar 16000"] = ffmpeg
    return m


def level(y, f, amp=0.5) -> float:
    """中ほど 0.6 s の、周波数 f の成分の大きさ（入力の振幅に対する dB）。"""
    seg = y[int(0.2 * NEW): int(0.8 * NEW)]
    w = np.hanning(seg.size)
    c = np.sum(seg * w * np.exp(-2j * np.pi * f * np.arange(seg.size) / NEW))
    a = 2 * abs(c) / w.sum()
    return 20 * np.log10(max(a, 1e-30) / amp)


def tones() -> None:
    cases = [(1000, 1000), (7000, 7000), (7800, 7800), (8200, 7800), (9000, 7000), (12000, 4000)]
    print("入力 → 出力で見る周波数（Hz）:", cases)
    for name, fn in methods().items():
        row = [level(fn(0.5 * np.sin(2 * np.pi * f * T)), g) for f, g in cases]
        print(name.ljust(32), " ".join("  <-100" if v < -100 else f"{v:7.2f}" for v in row))


def shift_and_ringing() -> None:
    pulse = 0.5 * np.exp(-0.5 * ((T - 0.5) / 0.001) ** 2)
    k = SR // 2 + 2                                  # 間引きで残らない位置の1標本
    click = np.zeros(SR)
    click[k] = 0.9
    print("\n名前 / パルスの中心のずれ（μs）/ 孤立した1標本の応答が -40・-60 dB を超える範囲（前後 ms）")
    for name, fn in methods().items():
        y = fn(pulse)
        tt = (np.arange(len(y)) + 0.5) / NEW        # 書き出して Praat で読んだときの時刻
        shift = (np.sum(tt * y ** 2) / np.sum(y ** 2) - 0.5) * 1e6
        z = fn(click)
        out = []
        for db in (-40, -60):
            idx = np.flatnonzero(np.abs(z) > np.max(np.abs(z)) * 10 ** (db / 20))
            if np.max(np.abs(z)) == 0:
                out.append("消える")
                continue
            before = (T[k] - tt[idx[0]]) * 1000
            after = (tt[idx[-1]] - T[k]) * 1000
            out.append(f"{before:5.1f} / {after:5.1f}")
        print(name.ljust(32), f"{shift:+6.1f}", " | ".join(out))


if __name__ == "__main__":
    tones()
    shift_and_ringing()
