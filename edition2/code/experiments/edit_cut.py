"""切り出しと連結: 時間座標、切り口の雑音、フェードで削れる量（第13章）。

    python3 experiments/edit_cut.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import edit                                # noqa: E402
from speechpipe.synth import stop_vowel, vowel_like        # noqa: E402

FS = 16000


def vowel() -> np.ndarray:
    return 0.5 * vowel_like(np.full(FS, 120.0), FS)


def time_axis() -> None:
    print("## 切り出した音の時間座標")
    snd = parselmouth.Sound(vowel(), FS)
    part = snd.extract_part(from_time=0.200045, to_time=0.5)
    print(f"x1 {part.x1:.9f}  dx/2 {part.dx / 2:.9f}  長さ {part.duration:.6f}")
    with tempfile.TemporaryDirectory() as d:
        part.save(f"{d}/p.wav", "WAV")
        back = parselmouth.Sound(f"{d}/p.wav")
        print(f"保存して読み直すと x1 {back.x1:.9f}  長さ {back.duration:.6f}")
    seg = edit.extract(snd.values[0], FS, 0.200045, 0.5)
    print(f"最初の標本は {seg.first} 番（0 始まり）、新しい 0 秒は元の {seg.offset_s:.6f} 秒")
    print("ゼロ交差（Praat）:", round(call(snd, "Get nearest zero crossing", 1, 0.2), 6),
          " snap_to_zero:", round(edit.snap_to_zero(snd.values[0], FS, 0.2), 6))
    shifted = snd.values[0] + 0.6
    print("直流 0.6 を足した音の snap_to_zero:", edit.snap_to_zero(shifted, FS, 0.2))


def edge_noise() -> None:
    """切り口の前後 ±3 ms で、4 kHz 以上の成分の最大値を、母音の波形のピークと比べる。"""
    print("\n## 切り口の雑音（4 kHz 以上の最大値。母音の波形のピークに対する dB）")
    x = vowel()
    sos = signal.butter(8, 4000, "highpass", fs=FS, output="sos")
    top = np.max(np.abs(x))
    steady = np.max(np.abs(signal.sosfiltfilt(sos, x)[4000:12000]))
    print(f"{'（母音の定常部）':<22} {20 * np.log10(steady / top):+19.1f} dB")
    peak_i = int(0.2 * FS) + int(np.argmax(np.abs(x[int(0.2 * FS): int(0.21 * FS)])))
    z = edit.snap_to_zero(x, FS, 0.2)
    sil = np.zeros(int(0.1 * FS))
    cases = {"振幅が最大の点で切る": (peak_i / FS, 0.0), "0.2 s で切る": (0.2, 0.0),
             "ゼロ交差で切る": (z, 0.0), "0.2 s で切って 5 ms フェード": (0.2, 0.005),
             "ゼロ交差で切って 5 ms フェード": (z, 0.005)}
    for name, (t, f) in cases.items():
        seg = edit.extract(x, FS, t, 0.6).samples
        if f:
            seg = edit.fade(seg, FS, f, 0.0)
        y = signal.sosfiltfilt(sos, np.concatenate([sil, seg]))
        edge = np.max(np.abs(y[sil.size - 48: sil.size + 48]))
        print(f"{name:<22} 最初の標本 {seg[0]:+.4f}  {20 * np.log10(edge / top):+6.1f} dB")


def burst() -> None:
    print("\n## 破裂の直前で切ってフェードすると、破裂が削れる")
    sig, truth = stop_vowel(15.0)
    r = truth["release"]
    for margin in (0.0, 0.010):
        for f in (0.001, 0.005, 0.010):
            seg = edit.extract(sig.samples, FS, r - margin, r + 0.2)
            y = edit.fade(seg.samples, FS, f, 0.0)
            i = int(round(margin * FS))
            a, b = seg.samples[i: i + 48], y[i: i + 48]          # 破裂の 3 ms
            print(f"余白 {margin * 1000:4.0f} ms  フェード {f * 1000:4.0f} ms  破裂のピーク "
                  f"{20 * np.log10(np.max(np.abs(b)) / np.max(np.abs(a))):+6.1f} dB")


def joining() -> None:
    print("\n## 連結")
    a = parselmouth.Sound(vowel()[:3200], FS)
    b = parselmouth.Sound(np.zeros(2205), 22050)
    try:
        parselmouth.Sound.concatenate([a, b])
    except parselmouth.PraatError as e:
        print("Praat:", str(e).strip().replace("\n", " / "))
    y, fs, marks = edit.concatenate([("a", a.values[0], FS), ("a2", a.values[0], FS)], gap_s=0.1)
    print("標本数", y.size, "=", 3200, "+", 1600, "+", 3200)
    for t1, t2, label in marks:
        print(f"  {t1:.3f} - {t2:.3f}  {label!r}")


if __name__ == "__main__":
    time_axis()
    edge_noise()
    burst()
    joining()
