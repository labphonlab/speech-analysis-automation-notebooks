"""強度の窓（pitch floor）と平均の取り方が、値をどう変えるかを確かめる。

    python3 experiments/voice_intensity.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speechpipe.measure import measure_intensity  # noqa: E402
from speechpipe.synth import Signal, write_wav  # noqa: E402
from speechpipe.voice import connect, perturbed_vowel  # noqa: E402


def checks(wav):
    """本文の細かい数値: 振幅いっぱいの正弦波、例どうしの平均、Praat の Get mean との差。"""
    import parselmouth
    from parselmouth.praat import call
    sine = np.sin(2 * np.pi * 200 * np.arange(16000) / 16000)
    print(f"\n振幅いっぱいの正弦波: {parselmouth.Sound(sine, 16000).get_intensity():.1f} dB")
    two = np.array([67.61, 61.58])
    print(f"例どうしの平均: dB のまま {two.mean():.2f} / パワーで "
          f"{10 * np.log10(np.mean(10 ** (two / 10))):.2f}")
    v1, v2 = (perturbed_vowel(dur=0.3, rms=r).samples for r in (0.05, 0.025))
    rest = np.zeros(int(0.3 * 44100))
    x = np.concatenate([v1, rest, v2])
    x = x + 0.0002 * np.random.default_rng(0).standard_normal(x.size)
    write_wav(wav, Signal(x, 44100, np.full(x.size, np.nan)))
    tr = measure_intensity(wav)
    it = parselmouth.Sound(str(wav)).to_intensity(100)
    diff = [abs(tr.mean(a, b, m) - call(it, "Get mean", a, b, m))
            for a, b in ((0, 0.3), (0.6, 0.9), (0, 0.9)) for m in ("energy", "dB")]
    print(f"Praat の Get mean との差の最大: {max(diff):.3f} dB")
    # Harmonicity: 無音のフレーム（-200 dB）を含めて自分で平均すると壊れる
    sig, _ = connect([perturbed_vowel(dur=0.5, hnr_db=20, seed=1)], gap_s=0.5)
    write_wav(wav, sig)
    h = call(parselmouth.Sound(str(wav)), "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
    print(f"HNR: Get mean {call(h, 'Get mean', 0, 0):.1f} dB / "
          f"全フレームの平均 {h.values.mean():.1f} dB")


def main():
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        write_wav(wav, perturbed_vowel(f0=100, dur=1.0))
        print("定常母音（100 Hz）の中央 0.3〜0.7 秒の、強度の揺れ")
        print("| pitch floor | 実効の窓 (ms) | 最大−最小 (dB) | 平均 (dB) |")
        print("|---|---|---|---|")
        for floor in (50, 75, 100, 200, 400):
            tr = measure_intensity(wav, pitch_floor=floor)
            v = tr.db[(tr.times >= 0.3) & (tr.times <= 0.7)]
            print(f"| {floor} | {1000 * 3.2 / floor:.0f} | {np.ptp(v):.2f} "
                  f"| {tr.mean(0.3, 0.7):.2f} |")

        # 母音 0.3 秒 → 休止 0.3 秒 → 母音 0.3 秒（2つ目は大きさを半分に）
        fs = 44100
        v1 = perturbed_vowel(dur=0.3, rms=0.05).samples
        v2 = perturbed_vowel(dur=0.3, rms=0.025).samples
        rest = np.zeros(int(0.3 * fs))
        noise = 0.0002 * np.random.default_rng(0).standard_normal(v1.size * 2 + rest.size)
        spans = {"母音1だけ": (0.0, 0.3), "母音2だけ": (0.6, 0.9), "全体（休止こみ）": (0.0, 0.9)}
        for name, floor_noise in (("休止に弱い雑音", noise), ("休止がデジタル無音", 0.0 * noise)):
            x = np.concatenate([v1, rest, v2]) + floor_noise
            write_wav(wav, Signal(x, fs, np.full(x.size, np.nan)))
            tr = measure_intensity(wav)
            print(f"\n{name}")
            print("| 区間 | パワーで平均 | dB の値を平均 |")
            print("|---|---|---|")
            for label, (a, b) in spans.items():
                print(f"| {label} | {tr.mean(a, b):.2f} | {tr.mean(a, b, 'dB'):.2f} |")

        # 母音の端: 区間の内側のフレームでも、窓は区間の外にかかる
        write_wav(wav, Signal(np.concatenate([v1, rest]), fs, np.full(v1.size + rest.size, np.nan)))
        print("\n0.3 秒の母音のあとに無音。母音の区間の中で平均を取る位置を変える")
        for floor in (100, 400):
            tr = measure_intensity(wav, pitch_floor=floor)
            print(f"floor={floor}: 全区間 {tr.mean(0.0, 0.3):.2f}  中央部 {tr.mean(0.1, 0.2):.2f}  "
                  f"末尾 20 ms {tr.mean(0.28, 0.30):.2f}")
        checks(wav)


if __name__ == "__main__":
    main()
