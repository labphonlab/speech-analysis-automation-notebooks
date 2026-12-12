"""スペクトログラムの描画。第4章。

`imshow` の `extent` は、画像の**外縁**（左・右・下・上）である。Praat の `xs()`・`ys()` が
返すのは各フレーム・各周波数帯の**中心**なので、中心の最初と最後をそのまま `extent` に渡すと、
画素の中心が半画素ずつ内側にずれる。ここでは、中心の列から外縁を作る。
"""
from __future__ import annotations

import numpy as np


def cell_edges(centers) -> tuple[float, float]:
    """等間隔の中心の列から、最初の画素の外縁（左）と最後の画素の外縁（右）を返す。"""
    c = np.asarray(centers, float)
    if c.size < 2:
        raise ValueError("中心が2つ以上無いと、画素の幅が決まらない")
    steps = np.diff(c)
    step = float(steps.mean())
    if not np.allclose(steps, step, rtol=1e-6, atol=0):
        raise ValueError("中心の間隔が等しくない。extent で等間隔の画像として描けない")
    return float(c[0] - step / 2), float(c[-1] + step / 2)


def spectrogram_extent(xs, ys) -> list[float]:
    """imshow(..., origin="lower") に渡す [左, 右, 下, 上]。xs は時間、ys は周波数の中心。"""
    x0, x1 = cell_edges(xs)
    y0, y1 = cell_edges(ys)
    return [x0, x1, y0, y1]


def plot_spectrogram(ax, sg, db_ref: float = 2e-5, floor: float = 1e-12, **kwargs):
    """Parselmouth の Spectrogram を ax に描く。転置せず、外縁を extent に与える。

    戻り値は imshow の画像。画素の中心は sg.xs()・sg.ys() に一致する。
    """
    db = 10 * np.log10(np.maximum(sg.values, floor) / db_ref ** 2)
    kwargs.setdefault("cmap", "gray_r")
    return ax.imshow(db, origin="lower", aspect="auto",
                     extent=spectrogram_extent(sg.xs(), sg.ys()), **kwargs)


def pixel_centers(image) -> tuple[np.ndarray, np.ndarray]:
    """描いた画像（imshow の戻り値）から、画素の中心の x・y（データ座標）を読み戻す。

    origin="lower" の画像を前提にする。テストで「描いた結果」から確かめるための関数。
    """
    left, right, bottom, top = image.get_extent()
    arr = image.get_array()
    ny, nx = arr.shape[:2]
    x = left + (np.arange(nx) + 0.5) * (right - left) / nx
    y = bottom + (np.arange(ny) + 0.5) * (top - bottom) / ny
    return x, y
