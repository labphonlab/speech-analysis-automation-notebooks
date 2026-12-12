"""第14章の実験1: 指示した F0 と長さになったかを、許容範囲で判定する。

合成音の正解の F0 を参照にする。何もファイルを残さない。
使い方: edition2/code/ で python3 experiments/manip_accuracy.py [--backend praat_cli]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.manipulate import (DurationChange, F0Change, Tolerance, f0_track,  # noqa: E402
                                   reference_at, resynthesize, source_time, verify)
from speechpipe.synth import f0_test_signal, vowel_like  # noqa: E402

KINDS = ("steady150", "glide", "fall", "jitter", "noisy10")


def truth(sig):
    t = np.arange(0.0005, sig.duration, 0.001)
    return t, sig.true_f0_at(t)


def run(op, backend, reference="truth"):
    """5つの合成音に同じ操作を掛け、判定の一覧を返す。"""
    out = []
    for kind in KINDS:
        sig = f0_test_signal(kind)
        res = resynthesize(sig.samples, sig.fs, backend=backend, guard=False, **op)
        ref = truth(sig) if reference == "truth" else f0_track(sig.samples, sig.fs)
        floor = min(75.0, 0.8 * np.nanmin(res.pitch_target[:, 1]))
        ceiling = max(600.0, 1.25 * np.nanmax(res.pitch_target[:, 1]))
        out.append((kind, verify(res.samples, res.fs, sig.duration, ref, tol=Tolerance(),
                                 pitch_floor=floor, pitch_ceiling=ceiling, **op)))
    return out


def show(label, checks):
    n_pass = sum(c.status == "pass" for _, c in checks)
    print(f"{label:<16}{n_pass}/{len(checks)}  "
          f"{max(c.f0_median_st for _, c in checks):6.3f} "
          f"{max(c.f0_p95_st for _, c in checks):6.3f} "
          f"{max(c.lost_voiced for _, c in checks):5.3f} "
          f"{max(abs(c.duration_error_ms) for _, c in checks):6.2f}  "
          + ", ".join(k for k, c in checks if c.status != "pass"))


def checker_pitfalls(backend):
    """確認の側の誤差。参照の読み方と、出力の時間のずれ。"""
    sig = f0_test_signal("glide")
    print("--- 参照の読み方（10 ms ごとの正解、glide の F0 x1.25、誤差の中央値 st）")
    res = resynthesize(sig.samples, sig.fs, f0=F0Change("multiply", 1.25), backend=backend)
    t, got = f0_track(res.samples, res.fs)
    rt = np.arange(0.005, sig.duration, 0.01)
    rf = sig.true_f0_at(rt)
    near = rf[np.abs(rt[:, None] - t[None, :]).argmin(axis=0)]
    for name, ref in (("最も近いフレーム", near), ("直線で補間", reference_at(rt, rf, t))):
        m = ~np.isnan(ref) & ~np.isnan(got)
        print(f"{name}: {np.median(np.abs(12 * np.log2(got[m] / (1.25 * ref[m])))):.3f}")
    print("--- 出力の時刻をずらして比べる（glide を半分の長さにした出力）")
    op = DurationChange(0.5)
    res = resynthesize(sig.samples, sig.fs, duration=op, backend=backend)
    t, got = f0_track(res.samples, res.fs)
    for shift in (0.0, -0.002, -0.004, -0.006):
        ref = sig.true_f0_at(source_time(t + shift, sig.duration, op))
        m = ~np.isnan(ref) & ~np.isnan(got)
        print(f"ずれ {shift * 1000:+.0f} ms: "
              f"{np.median(np.abs(12 * np.log2(got[m] / ref[m]))):.3f}")
    print("--- 同じ速さの上昇を直接合成した音で、同じずらし方をする（再合成なし）")
    dur = 0.5
    f0 = np.linspace(100, 250, int(dur * 16000))
    x = 0.5 * vowel_like(f0, 16000)
    ts = (np.arange(f0.size) + 0.5) / 16000
    t, got = f0_track(x, 16000)
    for shift in (0.0, -0.002, -0.004, -0.006):
        u = t + shift
        ref = np.where((u > 0.03) & (u < dur - 0.03), np.interp(u, ts, f0), np.nan)
        m = ~np.isnan(ref) & ~np.isnan(got)
        print(f"ずれ {shift * 1000:+.0f} ms: "
              f"{np.median(np.abs(12 * np.log2(got[m] / ref[m]))):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="parselmouth")
    be = ap.parse_args().backend
    print("操作             合格  中央値  95%点  無声化  長さms  外れた音")
    print("--- 元の音をそのまま測る（再合成なし）")
    base = []
    for kind in KINDS:
        sig = f0_test_signal(kind)
        base.append((kind, verify(sig.samples, sig.fs, sig.duration, truth(sig))))
    show("元の音", base)
    print("--- F0 の倍率")
    for k in (0.5, 0.8, 1.0, 1.25, 1.5, 2.0):
        show(f"F0 x{k}", run({"f0": F0Change("multiply", k)}, be))
    show("F0 +3 st", run({"f0": F0Change("shift_st", 3)}, be))
    show("F0 150 Hz 一定", run({"f0": F0Change("flat", 150)}, be))
    print("--- 持続時間")
    for k in (0.5, 0.75, 1.5, 2.0, 3.0):
        show(f"長さ x{k}", run({"duration": DurationChange(k)}, be))
    show("0.2-0.7s x2", run({"duration": DurationChange(2.0, 0.2, 0.7)}, be))
    print("--- 参照を元の音の測定値にした場合")
    for k in (0.5, 1.25, 2.0):
        show(f"F0 x{k}", run({"f0": F0Change("multiply", k)}, be, reference="measured"))
    checker_pitfalls(be)
