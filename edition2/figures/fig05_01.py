"""図5.1 無声区間を 0 として扱うと、描画と平滑化が壊れる（第5章 §5.3）。

(a) 0 のまま描いて平滑化した図 ―― 線が 0 Hz まで落ち、縁の有声フレームが汚染される
(b) 無声を欠損として保った図   ―― 線が切れ、有声の値はそのまま
"""
import numpy as np
import matplotlib.pyplot as plt
import parselmouth
import seriesfig as sf


def make_two_phrases(sr=22050):
    rng = np.random.default_rng(3)
    def tone(f, d):
        t = np.arange(0, d, 1 / sr)
        env = np.minimum(1, np.minimum(t, d - t) / 0.02)
        return 0.5 * env * np.sin(2 * np.pi * f * t)
    gap = 0.004 * rng.standard_normal(int(0.15 * sr))
    return parselmouth.Sound(np.concatenate([tone(150, 0.30), gap, tone(200, 0.30)]),
                             sampling_frequency=sr)


def moving_average(a, w=5):
    return np.convolve(a, np.ones(w) / w, mode="same")


def smooth_voiced_only(f0, w=5):
    """有声の連続区間ごとに平滑化し、無声は NaN のまま残す。"""
    out = np.where(f0 > 0, f0, np.nan)
    voiced = ~np.isnan(out)
    i = 0
    while i < len(out):
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < len(out) and voiced[j]:
            j += 1
        seg = out[i:j]
        if len(seg) >= w:
            sm = moving_average(seg, w)
            sm[:w // 2] = seg[:w // 2]
            sm[-(w // 2):] = seg[-(w // 2):]
            out[i:j] = sm
        i = j
    return out


sf.setup()
fig, (axL, axR) = plt.subplots(1, 2, figsize=(sf.TEXTWIDTH_IN, 2.4))

snd = make_two_phrases()
pitch = snd.to_pitch_ac(pitch_floor=75, pitch_ceiling=400)
f0 = pitch.selected_array["frequency"]
ts = pitch.xs()

# (a) 0 のまま ―― 第1版の書き方
axL.plot(ts, f0, color="0.72", lw=0.9, label="実測")
axL.plot(ts, moving_average(f0, 5), color="0.12", lw=1.4, label="平滑化")
axL.set_title("(a) 無声を 0 として扱う", fontsize=8)

# (b) 欠損として保つ ―― 直した書き方
f0n = np.where(f0 > 0, f0, np.nan)
axR.plot(ts, f0n, color="0.72", lw=0.9, label="実測")
axR.plot(ts, smooth_voiced_only(f0, 5), color="0.12", lw=1.4, label="平滑化")
axR.set_title("(b) 無声を欠損として保つ", fontsize=8)

for ax in (axL, axR):
    ax.set_xlabel("時間 (s)")
    ax.set_ylim(-8, 265)
    ax.set_xlim(ts[0], ts[-1])
    ax.legend(fontsize=7, loc="lower left", frameon=False,
              handlelength=1.6, borderaxespad=0.3)
axL.set_ylabel("F0 (Hz)")
axR.set_yticklabels([])

sf.save(fig, "fig05_01")

# 本文に出す数字を、図と同じ計算から出す
sm_zero = moving_average(f0, 5)
gap = np.where(f0 == 0)[0]
edge = [k for k in range(len(f0)) if f0[k] > 0 and any(abs(k - g) <= 2 for g in gap)]
print(f"無声フレーム {int((f0==0).sum())}/{f0.size}（{(f0==0).mean()*100:.0f}%）")
print(f"縁の有声フレームの汚染: 最大 {max(abs(sm_zero[k]-f0[k]) for k in edge):.1f} Hz")
print(f"(b) の誤差: 最大 {np.nanmax([abs(smooth_voiced_only(f0,5)[k]-f0[k]) for k in edge]):.1f} Hz")
