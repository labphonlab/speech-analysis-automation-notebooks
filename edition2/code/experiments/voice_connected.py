"""持続母音と、つながった発話とで、声質の指標がどう違って出るかを確かめる。

声の揺れも雑音も「指定していない」5音節を、母音と F0 を変えてつなぐ。声質は5音節とも
同じなので、指標が持続母音と違えば、それは声質ではなく発話の構成の差である。

    python3 experiments/voice_connected.py
    python3 experiments/voice_connected.py --backend praat_cli
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speechpipe.measure import measure_cpp  # noqa: E402
from speechpipe.synth import Signal, write_wav  # noqa: E402
from speechpipe.voice import connect, measure_voice, perturbed_vowel  # noqa: E402

A = ((700, 80), (1200, 90), (2600, 120))
I = ((301, 80), (2154, 90), (3000, 120))
U = ((348, 80), (1435, 90), (2400, 120))
# （母音, F0 の始めと終わり, 長さ秒）
SYLLABLES = [(A, (130, 160), 0.16), (I, (165, 150), 0.07), (U, (150, 120), 0.12),
             (A, (125, 140), 0.07), (I, (135, 95), 0.20)]


def add_noise(x, seed: int = 1):
    """録音の背景雑音にあたる弱い白色雑音（母音の実効値 0.05 より 50 dB 下）を足す。"""
    rng = np.random.default_rng(seed)
    return x + 0.05 * 10 ** (-50 / 20) * rng.standard_normal(x.size)


def build(gap_s: float, seed: int = 1, flat: bool = False):
    # flat=True は、音節の中の F0 を始めの値のまま平らにする
    vowels = [perturbed_vowel(f0=(f0[0], f0[0]) if flat else f0, dur=dur, formants=fm,
                              seed=seed + k)
              for k, (fm, f0, dur) in enumerate(SYLLABLES)]
    sig, spans = connect(vowels, gap_s=gap_s)
    return Signal(add_noise(sig.samples, seed), sig.fs, sig.f0_true), spans, vowels


def line(label, v, c):
    cpp = "NaN" if np.isnan(c.value) else f"{c.value:.1f}"
    print(f"| {label} | {100 * v.jitter_local:.2f} | {100 * v.shimmer_local:.2f} "
          f"| {v.hnr_db:.1f} | {cpp} | {v.n_periods} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="parselmouth", choices=["parselmouth", "praat_cli"])
    args = ap.parse_args()
    kw = {"backend": args.backend}
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        print("| 測った範囲 | jitter (%) | shimmer (%) | HNR (dB) | CPPS (dB) | 周期数 |")
        print("|---|---|---|---|---|---|")
        # 持続母音にも、つながった発話と同じ背景雑音を足してそろえる
        one = perturbed_vowel(f0=130, dur=1.0, seed=1)
        write_wav(wav, Signal(add_noise(one.samples), one.fs, one.f0_true))
        line("持続母音 /a/ 1秒（130 Hz 一定）", measure_voice(wav, **kw), measure_cpp(wav, **kw))
        for gap in (0.08, 0.40):
            sig, spans, _ = build(gap)
            write_wav(wav, sig)
            line(f"5音節の全体（音節の間の無音 {1000 * gap:.0f} ms）",
                 measure_voice(wav, **kw), measure_cpp(wav, **kw))
        write_wav(wav, build(0.08, flat=True)[0])
        line("5音節の全体（80 ms、音節の中の F0 は平ら）",
             measure_voice(wav, **kw), measure_cpp(wav, **kw))
        sig, spans, _ = build(0.08)
        write_wav(wav, sig)
        for k, (a, b) in enumerate(spans):
            line(f"音節{k + 1} の母音だけ（{1000 * (b - a):.0f} ms）",
                 measure_voice(wav, a, b, **kw), measure_cpp(wav, a, b, **kw))
        # 短い区間を測るために pitch floor を上げると、同じ音の CPPS がどれだけ変わるか
        write_wav(wav, Signal(add_noise(one.samples), one.fs, one.f0_true))
        print("\n| pitch floor (Hz) | 分析窓 (s) | 持続母音の CPPS (dB) |")
        print("|---|---|---|")
        for floor in (60, 100):
            c = measure_cpp(wav, pitch_floor=floor, **kw)
            print(f"| {floor} | {6 / floor:.2f} | {c.value:.1f} |")


if __name__ == "__main__":
    main()
