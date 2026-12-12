"""スペクトログラムの軸が、画素の中心で xs()・ys() と一致するか（第4章・査読 04）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import parselmouth
import pytest

from speechpipe.plotting import cell_edges, pixel_centers, plot_spectrogram, spectrogram_extent

SR = 16000


def tone_sound(f, t0, t1, dur=0.6):
    t = np.arange(0, dur, 1 / SR)
    sig = np.zeros_like(t)
    m = (t >= t0) & (t < t1)
    n = int(m.sum())
    env = np.ones(n)
    k = min(n // 2, int(0.01 * SR))
    ramp = np.hanning(2 * k)
    env[:k] = ramp[:k]
    env[-k:] = ramp[k:]
    sig[m] = 0.5 * env * np.sin(2 * np.pi * f * t[m])
    return parselmouth.Sound(sig, sampling_frequency=SR)


@pytest.fixture(scope="module")
def sg():
    return tone_sound(800, 0.20, 0.30).to_spectrogram(window_length=0.01, maximum_frequency=4000)


def test_cell_edges_are_half_a_step_outside_the_centers():
    assert cell_edges([0.010, 0.012, 0.014]) == pytest.approx((0.009, 0.015))


def test_cell_edges_reject_uneven_spacing():
    with pytest.raises(ValueError):
        cell_edges([0.0, 1.0, 3.0])


def test_pixel_centers_equal_xs_and_ys(sg):
    """描いた画像から画素の中心を読み戻すと、Praat の xs()・ys() と一致する。"""
    fig, ax = plt.subplots()
    img = plot_spectrogram(ax, sg)
    px, py = pixel_centers(img)
    np.testing.assert_allclose(px, sg.xs(), atol=1e-9)
    np.testing.assert_allclose(py, sg.ys(), atol=1e-9)
    plt.close(fig)


def test_old_extent_shifts_pixel_centers(sg):
    """中心をそのまま外縁に渡した旧い書き方では、最初と最後の画素の中心が内側にずれる（検査が効く証拠）。"""
    xs, ys = sg.xs(), sg.ys()
    fig, ax = plt.subplots()
    img = ax.imshow(sg.values, origin="lower", aspect="auto",
                    extent=[xs[0], xs[-1], ys[0], ys[-1]])
    px, py = pixel_centers(img)
    assert abs(px[0] - xs[0]) > 5e-4          # 0.010 が約 0.011 に
    assert abs(py[-1] - ys[-1]) > 5.0         # 3984.375 が約 3976.6 Hz に
    plt.close(fig)


def test_axes_limits_are_edges_not_centers(sg):
    fig, ax = plt.subplots()
    plot_spectrogram(ax, sg)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert (x0, x1) == pytest.approx((sg.xs()[0] - sg.dx / 2, sg.xs()[-1] + sg.dx / 2))
    assert (y0, y1) == pytest.approx((sg.ys()[0] - sg.dy / 2, sg.ys()[-1] + sg.dy / 2))
    plt.close(fig)


def test_tone_lands_at_its_time_and_frequency(sg):
    """既知の純音（800 Hz、0.20–0.30 s）が、画素の中心の座標で所定の時刻・周波数に置かれる。"""
    fig, ax = plt.subplots()
    img = plot_spectrogram(ax, sg)
    px, py = pixel_centers(img)
    arr = np.asarray(img.get_array())
    row = int(np.argmax(arr.mean(axis=1)))
    assert abs(py[row] - 800) <= sg.dy            # 帯の幅（15.6 Hz）以内
    on = arr[row] > arr[row].max() - 20           # 最大から 20 dB 以内の列
    assert 0.19 <= px[on].min() and px[on].max() <= 0.31
    plt.close(fig)
