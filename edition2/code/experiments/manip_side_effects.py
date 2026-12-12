"""第14章の実験2: 操作が、狙っていない性質をどれだけ変えるか。

F0 を変えた PSOLA の出力は、同じ F0 で直接合成した母音と並べて、同じ設定で測る。
何もファイルを残さない。使い方: edition2/code/ で python3 experiments/manip_side_effects.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.manipulate import (DurationChange, F0Change, apply_gain_curve,  # noqa: E402
                                   f0_track, resynthesize, scale_formants, shift_formant,
                                   verify)
from speechpipe.synth import f0_test_signal, static_vowel, FS  # noqa: E402
from speechpipe.voice import VOWEL_A, perturbed_vowel  # noqa: E402

MALE_A = ((687, 80), (1283, 90), (2600, 120), (3600, 150), (4500, 200))


def sound(x, fs=FS):
    import parselmouth
    return parselmouth.Sound(np.asarray(x, float), fs)


def formants(x, fs=FS, ceiling=5000.0, margin=0.1, n=5.0):
    """母音の中ほどの F1〜F3 の中央値（Hz）。

    n は求めるフォルマントの個数。共鳴が3個しかない合成音を既定の5個で測ると、
    F1 の付近に見かけの極が入り、番号が1つずれる（第6章）。
    """
    from parselmouth.praat import call
    fm = call(sound(x, fs), "To Formant (burg)", 0.0, n, ceiling, 0.025, 50.0)
    t = [v for v in fm.xs() if margin < v < len(x) / fs - margin]
    return [round(float(np.nanmedian([fm.get_value_at_time(i, v) for v in t]))) for i in (1, 2, 3)]


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x[1600:-1600] ** 2)))


def dc(x):
    """直流の偏り（両端 0.1 秒を除く平均値）。"""
    return float(np.mean(x[1600:-1600]))


def hnr(x, fs=FS):
    v = sound(x, fs).to_harmonicity_cc(0.01, 50.0, 0.1, 1.0).values[0]
    return float(np.median(v[v != -200]))


def h1_h2(x, f0, fs=FS):
    """0.15〜0.45 秒の振幅スペクトルで、第1倍音と第2倍音の差（dB、フォルマントの補正なし）。"""
    seg = x[int(0.15 * fs):int(0.45 * fs)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size), 1 << 16))
    hz = np.fft.rfftfreq(1 << 16, 1 / fs)
    amp = lambda f: 20 * np.log10(spec[(hz > 0.9 * f) & (hz < 1.1 * f)].max())  # noqa: E731
    return float(amp(f0) - amp(2 * f0))


def median_f0(x, fs=FS):
    return float(np.nanmedian(f0_track(x, fs, 50, 700)[1]))


def f0_effects():
    v = static_vowel(MALE_A, f0=120, dur=0.6).samples
    print("--- F0 の操作と、同じ F0 の直接合成（F1/F2/F3 Hz, H1-H2 dB, RMS dBFS, HNR dB）")
    print(f"{'元':<6} {formants(v)} {h1_h2(v, 120):5.1f} {rms_db(v):6.2f} {hnr(v):5.1f}")
    for k in (0.5, 0.8, 1.0, 1.25, 1.5, 2.0):
        y = resynthesize(v, FS, f0=F0Change("multiply", k)).samples
        d = static_vowel(MALE_A, f0=120 * k, dur=0.6).samples
        print(f"x{k:<5} {formants(y)} {h1_h2(y, 120 * k):5.1f} {rms_db(y):6.2f} {hnr(y):5.1f}"
              f" | 直接 {formants(d)} {h1_h2(d, 120 * k):5.1f} | 直流 {dc(y):+.3f}")
    for k in (0.5, 1.5, 2.0):
        y = resynthesize(v, FS, duration=DurationChange(k)).samples
        print(f"長さ x{k:<4} F0 {median_f0(y):.1f} {formants(y)} {rms_db(y):6.2f}")


def identity_effects():
    print("--- 何も変えない再合成")
    s = f0_test_signal("steady150")
    y = resynthesize(s.samples, s.fs).samples
    a, b = int(0.25 * FS), int(0.65 * FS)
    lags = range(-60, 61)
    corr = [np.corrcoef(s.samples[a:b], y[a + k:b + k])[0, 1] for k in lags]
    best = int(np.argmax(corr))
    print(f"標本ごとの差の最大 {np.abs(y - s.samples)[a:b].max():.3f}（元の最大 "
          f"{np.abs(s.samples[a:b]).max():.3f}）、{lags[best]} 標本ずらすと相関 {corr[best]:.4f}")
    for h in (None, 40, 20, 10):
        if h is None:
            x, fs = static_vowel(MALE_A, f0=120, dur=0.6).samples, FS
        else:
            sig = perturbed_vowel(f0=120, dur=0.8, hnr_db=h, seed=0)
            x, fs = sig.samples, sig.fs
        same = resynthesize(x, fs).samples
        up = resynthesize(x, fs, f0=F0Change("multiply", 1.5)).samples
        print(f"指定 HNR {h}: 元 {hnr(x, fs):5.1f}  再合成 {hnr(same, fs):5.1f}"
              f"  F0 x1.5 {hnr(up, fs):5.1f}  ({fs} Hz)")


def repeated_effects():
    """出力をもう一度操作することを繰り返す（4半音上げて4半音下げる、を1往復とする）。"""
    for h in (40, 20):
        sig = perturbed_vowel(f0=120, dur=0.8, hnr_db=h, seed=0)
        x, fs = sig.samples, sig.fs
        print(f"--- 操作を重ねる（HNR {h} dB の合成母音。共鳴は {VOWEL_A[0][0]}/{VOWEL_A[1][0]}/"
              f"{VOWEL_A[2][0]} Hz）")
        print(f"元       : F1-F3 個数5 {formants(x, fs)}  個数3 {formants(x, fs, n=3.0)}"
              f"  HNR {hnr(x, fs):.1f}")
        y = x
        for n in (1, 2, 3):
            for st in (4.0, -4.0):
                y = resynthesize(y, fs, f0=F0Change("shift_st", st)).samples
            chk = verify(y, fs, x.size / fs, (np.arange(x.size) / fs, sig.f0_true))
            print(f"{n} 往復   : F1-F3 個数5 {formants(y, fs)}"
                  f"  個数3 {formants(y, fs, n=3.0)}  HNR {hnr(y, fs):.1f}"
                  f"  RMS の変化 {20 * np.log10(np.std(y) / np.std(x)):+.2f} dB"
                  f"  F0 の確認 {chk.status}（中央値 {chk.f0_median_st:.3f} st）")


def fric_shape(x, fs=FS, t1=0.72, t2=0.83):
    """無声の区間の、500 Hz 以上の重心（Hz）と、7 kHz 以上が占める割合（dB）。"""
    seg = x[int(t1 * fs):int(t2 * fs)]
    p = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    hz = np.fft.rfftfreq(seg.size, 1 / fs)
    band = hz > 500
    return (float((hz[band] * p[band]).sum() / p[band].sum()),
            float(10 * np.log10(p[hz > 7000].sum() / p.sum())))


def formant_effects():
    v = static_vowel(MALE_A, f0=120, dur=0.6).samples
    s = f0_test_signal("steady150").samples
    print("--- Change gender（すべてのフォルマントを比で動かす）")
    for r in (1.0, 1 / 1.2, 1.1, 1.2):
        y = scale_formants(v, FS, r)
        c, high = fric_shape(scale_formants(s, FS, r))
        print(f"比 {r:.3f}: 上限5000 {formants(y)}  上限5000×比 {formants(y, ceiling=5000 * r)}"
              f"  狙い {[round(f * r) for f, _ in MALE_A[:3]]}")
        print(f"          F0 {median_f0(y):.1f}  長さ {y.size / FS:.3f} s  RMS {rms_db(y):.2f}"
              f"  HNR {hnr(y):.1f}  雑音の重心 {c:.0f} Hz、7 kHz 以上 {high:.1f} dB")
    d = np.abs(scale_formants(v, FS, 1.0) - v)
    print(f"比 1.000 の標本値の差の最大: 両端 50 ms {max(d[:800].max(), d[-800:].max()):.3f}、"
          f"内側 {d[800:-800].max():.5f}")
    print("--- LPC で F2 だけを動かす（10 kHz に変換）")
    for d in (0, -200, 200):
        y, fs = shift_formant(v, FS, 2, d)
        r = 20 * np.log10(np.sqrt(np.mean(y[1000:-1000] ** 2)))
        print(f"F2 {d:+4d}: {formants(y, fs)}  F0 {median_f0(y, fs):.1f}  RMS {r:.2f}"
              f"  ピーク {np.abs(y).max():.3f}  {fs} Hz")
    y0, fs = shift_formant(v, FS, 2, 0)
    from speechpipe.edit import resample
    low = resample(v, FS, fs)
    print(f"動かさない場合の、変換後の元の音との相関 {np.corrcoef(low, y0)[0, 1]:.3f}"
          f"、ピーク 元 {np.abs(low).max():.3f}")


def intensity_effects():
    from parselmouth.praat import call
    v = static_vowel(MALE_A, f0=120, dur=0.6).samples
    print("--- 強度の操作（元の音 RMS", round(rms_db(v), 2), "dBFS、ピーク",
          round(float(np.abs(v).max()), 3), "）")
    for db in (0.0, -6.0):
        tier = call("Create IntensityTier", "g", 0.0, 0.6)
        call(tier, "Add point", 0.0, db)
        call(tier, "Add point", 0.6, db)
        for scale in ("yes", "no"):
            y = call([sound(v), tier], "Multiply", scale).values[0]
            print(f"IntensityTier {db:+.0f} dB, scale={scale:<3}: RMS {rms_db(y):6.2f}"
                  f"  ピーク {np.abs(y).max():.3f}")
        y = apply_gain_curve(v, FS, [(0.0, db), (0.6, db)])
        print(f"apply_gain_curve {db:+.0f} dB      : RMS {rms_db(y):6.2f}  ピーク {np.abs(y).max():.3f}")


if __name__ == "__main__":
    identity_effects()
    f0_effects()
    repeated_effects()
    formant_effects()
    intensity_effects()
