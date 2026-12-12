"""第14章の実験3: 狙いどおりにならない場合を、実際に起こす。

測定の範囲の誤り、50 Hz 未満の目標、3倍を超える伸長、破裂の複製、無声の部分の乱数。
何もファイルを残さない。使い方: edition2/code/ で python3 experiments/manip_failures.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.manipulate import (DurationChange, F0Change, f0_track,  # noqa: E402
                                   resynthesize, verify)
from speechpipe.synth import f0_test_signal, stop_vowel, vowel_like, FS  # noqa: E402


def med(x, t1=0.25, t2=0.65):
    t, f = f0_track(x, FS, 40, 900)
    return float(np.nanmedian(f[(t >= t1) & (t <= t2)]))


def wrong_range():
    """150 Hz の声に、合わない測定範囲で「1.2 倍」を指示する。"""
    s = f0_test_signal("steady150")
    t = np.arange(0.0005, s.duration, 0.001)
    truth = (t, s.true_f0_at(t))
    op = F0Change("multiply", 1.2)
    print("--- 測定範囲（狙いは 180 Hz）")
    print("下限 上限  点の数  点の中央値  出力F0  自分の点と比べる  正解と比べる")
    for floor, ceiling in ((75, 600), (160, 600), (75, 130)):
        r = resynthesize(s.samples, FS, f0=op, pitch_floor=floor, pitch_ceiling=ceiling,
                         guard=False)
        n = len(r.pitch_source)
        # 循環した確認: 操作に使った測定（同じ範囲）を参照にする
        own = verify(r.samples, FS, s.duration, f0_track(s.samples, FS, floor, ceiling), op)
        ind = verify(r.samples, FS, s.duration, truth, op)
        tier = f"{np.median(r.pitch_source[:, 1]):.0f}" if n else "-"
        print(f"{floor:>4} {ceiling:>4} {n:>6} {tier:>9} {med(r.samples):>8.1f}"
              f"  {own.status:<12} {ind.status}")


def low_target():
    s = f0_test_signal("steady150")
    print("--- 低い目標（元は 150 Hz）")
    for k in (0.4, 0.36, 0.34, 0.33, 0.3):
        r = resynthesize(s.samples, FS, f0=F0Change("multiply", k), guard=False)
        print(f"目標 {150 * k:5.1f} Hz -> 出力 {med(r.samples):6.1f} Hz")


def unvoiced_and_large():
    """無声の区間は F0 の操作を受けない。大きな倍率は F0 の確認だけなら通る。"""
    s = f0_test_signal("steady150")
    t = np.arange(0.0005, s.duration, 0.001)
    truth = (t, s.true_f0_at(t))
    print("--- 摩擦音の区間（0.73〜0.82 s）の標本値の差の最大と、大きな倍率")
    rms0 = np.sqrt(np.mean(s.samples[int(0.25 * FS):int(0.65 * FS)] ** 2))
    for k in (1.25, 2.0, 3.0, 4.0):
        op = F0Change("multiply", k)
        y = resynthesize(s.samples, FS, f0=op).samples
        a, b = int(0.73 * FS), int(0.82 * FS)
        chk = verify(y, FS, s.duration, truth, op, pitch_ceiling=900)
        rms = np.sqrt(np.mean(y[int(0.25 * FS):int(0.65 * FS)] ** 2))
        print(f"x{k}: 母音の直流の偏り {np.mean(y[int(0.25 * FS):int(0.65 * FS)]):+.3f}"
              f"（RMS {rms:.3f}）")
        print(f"x{k}: 摩擦音の差 {np.abs(y - s.samples)[a:b].max():.5f}（元の最大 "
              f"{np.abs(s.samples[a:b]).max():.3f}）  {chk.status} {chk.f0_median_st:.3f} st"
              f"  母音の RMS の変化 {20 * np.log10(rms / rms0):+.1f} dB")
    try:
        resynthesize(s.samples, FS, f0=F0Change("flat", 200, 0.72, 0.83))
    except ValueError as e:
        print("摩擦音の区間だけを指定:", e)


def long_factor():
    x = np.concatenate([0.5 * vowel_like(np.full(8000, 150.0)),
                        0.5 * vowel_like(np.full(8000, 250.0))])
    print("--- 1 秒の音（前半 150 Hz、後半 250 Hz）の伸長")
    for k in (2.9, 3.0, 3.1, 4.0):
        r = resynthesize(x, FS, duration=DurationChange(k), guard=False)
        t, f = f0_track(r.samples, FS)
        high_s = np.sum(np.abs(f - 250) < 5) * (t[1] - t[0])
        print(f"x{k}: 指示 {k:.2f} s -> 出力 {r.duration:.2f} s、250 Hz の部分 {high_s:.2f} s"
              f"（指示どおりなら {0.5 * k:.2f} s）")


def burst_copies(y, burst):
    """元の破裂（3 ms）と波形の似た箇所を数える。元の 0.15 倍より弱いものは数えない。"""
    c = np.correlate(y, burst, "valid")
    energy = np.convolve(y ** 2, np.ones(burst.size), "valid") * np.sum(burst ** 2)
    rho = c / np.sqrt(np.maximum(energy, 1e-12))
    hits = np.flatnonzero((rho > 0.8) & (c > 0.15 * np.sum(burst ** 2)))
    return int(np.sum(np.diff(hits, prepend=-1000) > 24))


def burst():
    sig, truth = stop_vowel(60)
    i = int(truth["release"] * FS)
    b = sig.samples[i:i + int(0.003 * FS)]
    print("--- 破裂（VOT 60 ms の合成音）を含む音の持続時間を変える。種 1〜10 の破裂の数")
    for k in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        n = [burst_copies(resynthesize(sig.samples, FS, duration=DurationChange(k),
                                       seed=s).samples, b) for s in range(1, 11)]
        print(f"全体 x{k}: {n}")
    vowel = DurationChange(2.0, truth["voicing"] + 0.02, truth["voicing"] + 0.22)
    n = [burst_copies(resynthesize(sig.samples, FS, duration=vowel, seed=s).samples, b)
         for s in range(1, 11)]
    print(f"母音の部分だけ x2: {n}")


def randomness():
    s = f0_test_signal("steady150")
    op = DurationChange(1.5)
    parts = {"母音1": (0.23, 0.67), "摩擦音": (0.73, 0.82), "母音2": (0.88, 1.32)}

    def spread(seeds):
        runs = np.array([resynthesize(s.samples, FS, duration=op, seed=k).samples
                         for k in seeds])
        d = np.ptp(runs, axis=0)
        return {n: round(float(d[int(a * 1.5 * FS):int(b * 1.5 * FS)].max()), 3)
                for n, (a, b) in parts.items()}

    f0_runs = np.array([resynthesize(s.samples, FS, f0=F0Change("multiply", 1.5),
                                     seed=None).samples for _ in range(6)])
    print("--- 同じ指示を6回実行したときの、標本値の幅の最大")
    print("F0 x1.5（種を固定しない）:", float(np.ptp(f0_runs, axis=0).max()))
    print("種を固定しない:", spread([None] * 6))
    print("種を固定する  :", spread([1] * 6))


def fric_periodicity():
    """無声の摩擦音を伸ばすと、周期性が現れるか。種を変えた中央値。"""
    import parselmouth
    s = f0_test_signal("steady150")

    def hnr(x):
        h = parselmouth.Sound(np.asarray(x, float), FS).to_harmonicity_cc(0.01, 75, 0.1, 1.0)
        v = h.values[0]
        return float(np.median(v[v != -200]))

    print("--- 摩擦音の区間の HNR（dB）、種 1〜10 の中央値と範囲")
    print(f"元の音: {hnr(s.samples[int(0.71 * FS):int(0.84 * FS)]):.1f}")
    for k in (1.5, 2.0, 3.0):
        v = [hnr(resynthesize(s.samples, FS, duration=DurationChange(k), seed=i)
                 .samples[int(0.71 * k * FS):int(0.84 * k * FS)]) for i in range(1, 11)]
        print(f"x{k}: {np.median(v):5.1f}  ({min(v):.1f}〜{max(v):.1f})")


if __name__ == "__main__":
    wrong_range()
    low_target()
    unvoiced_and_large()
    long_factor()
    burst()
    randomness()
    fric_periodicity()
