"""図4.1 スペクトログラムの軸 ― 第1版の書き方（M5）と直した書き方。

第1版は imshow(values.T, origin="lower") と書いていた。
spectrogram.values は（周波数 × 時間）なので、転置すると軸が入れ替わる。
extent を与えていないので、目盛りも配列の番号になる。
"""
import os
import sys
from pathlib import Path

import numpy as np
import parselmouth
import matplotlib.pyplot as plt

SERIES = Path(os.environ.get("SERIES",
              "~/Projects/books/_shared/series/onseigaku-library")).expanduser()
sys.path.insert(0, str(SERIES / "assets" / "figstyle"))
import seriesfig as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from speechpipe.plotting import spectrogram_extent, pixel_centers

sf.setup()

# 時間と周波数で見え方が違う信号にする。掃引（対角線）では、転置しても
# また対角線になるので、絵では誤りが分からない
sr = 16000
dur = 0.6
t = np.arange(0, dur, 1 / sr)
sig = np.zeros_like(t)
for f0, t0, t1 in ((800, 0.05, 0.20), (2600, 0.30, 0.37), (1600, 0.45, 0.55)):
    m = (t >= t0) & (t < t1)
    n = int(m.sum())
    # 端を滑らかに落とす。矩形で切ると立ち上がりが広帯域の成分になり、
    # スペクトログラムに縦の筋が出る
    w = np.hanning(min(n, int(0.02 * sr) * 2))
    env = np.ones(n)
    half = len(w) // 2
    env[:half] = w[:half]
    env[-half:] = w[-half:]
    sig[m] += 0.5 * env * np.sin(2 * np.pi * f0 * t[m])
snd = parselmouth.Sound(sig, sampling_frequency=sr)

sg = snd.to_spectrogram(window_length=0.01, maximum_frequency=4000)
db = 10 * np.log10(np.maximum(sg.values, 1e-12) / (2e-5) ** 2)

fig, (axL, axR) = plt.subplots(1, 2, figsize=(sf.TEXTWIDTH_IN, 2.5))

# (a) 第1版の書き方 ―― 転置し、extent を与えていない
axL.imshow(db.T, origin="lower", aspect="auto", cmap=sf.SPECTROGRAM)
axL.set_xlabel("時間 (s)")        # 名前はこう書いてあった
axL.set_ylabel("周波数 (Hz)")     # しかし中身は入れ替わっている
axL.set_title("(a) 第1版の書き方", fontsize=8)

# (b) 直した書き方 ―― 転置せず、extent に画素の外縁を与える
#     xs()・ys() は画素の中心なので、半画素ぶん外側に広げる
xs, ys = sg.xs(), sg.ys()
imR = axR.imshow(db, origin="lower", aspect="auto", cmap=sf.SPECTROGRAM,
                 extent=spectrogram_extent(xs, ys))
axR.set_xlabel("時間 (s)")
axR.set_ylabel("周波数 (Hz)")
axR.set_title("(b) 転置せず外縁を与える", fontsize=8)

fig.tight_layout()
sf.save(fig, "figures/fig04_01")

# 確かめ: 軸の範囲が秒と Hz になっているか
print(f"(a) x 軸 {axL.get_xlim()}  y 軸 {axL.get_ylim()}")
print(f"(b) x 軸 {axR.get_xlim()}  y 軸 {axR.get_ylim()}")
px, py = pixel_centers(imR)
print(f"(b) 画素の中心 x {px[0]:.4f}…{px[-1]:.4f}  y {py[0]:.4f}…{py[-1]:.4f}"
      f"  （xs() {xs[0]:.4f}…{xs[-1]:.4f}、ys() {ys[0]:.4f}…{ys[-1]:.4f}）")
print(f"values.shape {sg.values.shape}  xs {len(xs)}  ys {len(ys)}")
print("3つの純音: 800 Hz(0.05-0.20s)、2600 Hz(0.30-0.37s)、1600 Hz(0.45-0.55s)")
