"""第14章の実験4: 同じ操作を Parselmouth（Praat 6.1.38）と Praat 本体で行い、出力を比べる。

Praat 本体には --FULL-TRUST を付けない。結果は標準出力で受け取る。
使い方: edition2/code/ で python3 experiments/manip_engines.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.manipulate import (DurationChange, F0Change, resynthesize,  # noqa: E402
                                   scale_formants)
from speechpipe.synth import f0_test_signal  # noqa: E402

KINDS = ("steady150", "glide", "fall", "jitter", "noisy10", "low60")
OPS = {"何も変えない": {},
       "F0 x1.5": {"f0": F0Change("multiply", 1.5)},
       "F0 x1.25": {"f0": F0Change("multiply", 1.25)},
       "F0 +3 st": {"f0": F0Change("shift_st", 3)},
       "長さ x1.5": {"duration": DurationChange(1.5)},
       "長さ x0.75": {"duration": DurationChange(0.75)}}


def compare(sig, seed, **op):
    floor = 50.0 if sig.meta["kind"] == "low60" else 75.0
    a = resynthesize(sig.samples, sig.fs, seed=seed, pitch_floor=floor, **op)
    b = resynthesize(sig.samples, sig.fs, seed=seed, pitch_floor=floor, backend="praat_cli",
                     **op)
    if a.samples.size != b.samples.size:
        return None, None, a, b
    d = np.abs(a.samples - b.samples)
    points = (float(np.abs(a.pitch_source - b.pitch_source).max())
              if a.pitch_source.shape == b.pitch_source.shape else float("nan"))
    return d, points, a, b


if __name__ == "__main__":
    for seed in (1, None):
        print(f"--- 乱数の種 {seed}（音6種、標本値の差の最大 / 差のある音の数）")
        worst_points = 0.0
        for name, op in OPS.items():
            diffs, where = [], []
            for kind in KINDS:
                sig = f0_test_signal(kind)
                d, points, a, _ = compare(sig, seed, **op)
                worst_points = max(worst_points, points)
                diffs.append(float(d.max()))
                if d.max() > 1e-9:
                    i = np.flatnonzero(d > 1e-9)
                    where.append(f"{kind} {i[0] / a.fs:.3f}-{i[-1] / a.fs:.3f}s")
            n = sum(v > 1e-9 for v in diffs)
            print(f"{name:<12} {max(diffs):.3f}  {n}  {', '.join(where) if seed else ''}")
        print(f"取り出した F0 の点の差の最大: {worst_points:.4f} Hz")
    sig = f0_test_signal("steady150")
    a = scale_formants(sig.samples, sig.fs, 1.2)
    b = scale_formants(sig.samples, sig.fs, 1.2, backend="praat_cli")
    print(f"Change gender 比 1.2: 差の最大 {np.abs(a - b).max():.6f}")
    x = sig.samples
    for backend in ("parselmouth", "praat_cli"):
        low = resynthesize(x, sig.fs, f0=F0Change("multiply", 0.3), guard=False,
                           backend=backend)
        long = resynthesize(x, sig.fs, duration=DurationChange(4.0), guard=False,
                            backend=backend)
        print(f"{backend:<12} F0 x0.3 で元と同じ長さ・{np.median(low.pitch_target[:, 1]):.0f} Hz の指示、"
              f"長さ x4 の出力 {long.duration:.3f} s（元 {x.size / sig.fs:.3f} s）")
