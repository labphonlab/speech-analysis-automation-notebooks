"""分析の設定を1つずつ変えて、スペクトルモーメントと傾斜がどれだけ動くかを測る（第6章）。

使い方: python3 experiments/spectral_settings.py --out results/

/s/ と /ʃ/ に似せた雑音（speechpipe.spectral の s_like_psd・sh_like_psd。形は本書で置いた値）を
30例ずつ作り（種は 0〜29、100 ms、44.1 kHz）、中央の区間を1枚の窓にして測る。
基準の設定は、ハミング窓 20 ms、500 Hz〜ナイキスト周波数、プリエンファシスなし、p=2、0 詰めあり。
そこから1つだけ変える。測定は numpy の実装（Praat 7.0.03 の命令と同じ値になることは
experiments/spectral_engines.py で確かめる）。

出力: spectral_settings.csv（条件ごとの平均と例の間の標準偏差）
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.spectral import (measure_spectrum_shape, s_like_psd, sh_like_psd,  # noqa: E402
                                 shaped_noise, true_moments)
from speechpipe.synth import write_wav                                             # noqa: E402

FS = 44100
N = 30
DUR = 0.1
SOUNDS = {"s": s_like_psd, "sh": sh_like_psd}
BASE = {"length": 0.02, "window": "hamming", "band": (500.0, None),
        "pre_emphasis_from": None, "power": 2.0}
CONDITIONS = {
    "基準": {},
    "窓長 10 ms": {"length": 0.01},
    "窓長 40 ms": {"length": 0.04},
    "矩形窓": {"window": "rectangular"},
    "ハニング窓": {"window": "hanning"},
    "マルチテーパー": {"window": "multitaper"},
    "下限 0 Hz": {"band": (0.0, None)},
    "下限 1000 Hz": {"band": (1000.0, None)},
    "上限 8000 Hz": {"band": (500.0, 8000.0)},
    "上限 11025 Hz": {"band": (500.0, 11025.0)},
    "プリエンファシス": {"pre_emphasis_from": 50.0},
    "p=1": {"power": 1.0},
    "p=2/3": {"power": 2 / 3},
}
TILT_BANDS = {"1〜6 kHz": (1000, 6000), "6.5〜15 kHz": (6500, 15000), "1〜15 kHz": (1000, 15000)}
KEYS = ("cog_hz", "sd_hz", "skew", "kurtosis", "tilt_db_per_khz")


def linear_psd(f):
    """1 kHz ごとに 2 dB 下がるパワースペクトル。"""
    return 10 ** (-2.0 * np.asarray(f, float) / 1000 / 10)


def make_tokens(folder: Path) -> dict:
    tokens = {}
    for name, psd in SOUNDS.items():
        tokens[name] = []
        for seed in range(N):
            path = folder / f"{name}_{seed:02d}.wav"
            write_wav(path, shaped_noise(psd, dur=DUR, fs=FS, seed=seed))
            tokens[name].append(path)
    return tokens


def interval(length: float) -> tuple[float, float]:
    return DUR / 2 - length / 2, DUR / 2 + length / 2


def measure(path, condition: dict, backend: str = "numpy", **extra):
    c = {**BASE, **condition}
    start, end = interval(c.pop("length"))
    return measure_spectrum_shape(path, start, end, backend=backend, **c, **extra)


def row(table, label, name, results):
    values = np.array([[getattr(r, k) for k in KEYS] for r in results])
    out = {"table": table, "condition": label, "sound": name, "n": len(results)}
    for k, mean, sd in zip(KEYS, values.mean(axis=0), values.std(axis=0, ddof=1)):
        out[f"{k}_mean"], out[f"{k}_sd"] = round(float(mean), 3), round(float(sd), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        tokens = make_tokens(Path(d))
        for label, cond in CONDITIONS.items():
            for name, paths in tokens.items():
                rows.append(row("settings", label, name, [measure(p, cond) for p in paths]))
        for label, band in TILT_BANDS.items():
            for pre in (None, 50.0):
                for name, paths in tokens.items():
                    cond = {"pre_emphasis_from": pre}
                    res = [measure(p, cond, tilt_band=band) for p in paths]
                    tag = label + ("＋プリエンファシス" if pre else "")
                    rows.append(row("tilt", tag, name, res))
        # 0 を詰めない場合（雑音では差が小さいことを確かめる）
        for label in ("基準", "p=1", "p=2/3"):
            for name, paths in tokens.items():
                cond = {**CONDITIONS[label], "zero_pad": False}
                rows.append(row("no_zero_pad", label, name, [measure(p, cond) for p in paths]))
        # 傾きの分かる雑音（-2 dB/kHz）で、傾斜の測り方を確かめる
        slopes = []
        for seed in range(N):
            wav = Path(d) / "slope.wav"
            write_wav(wav, shaped_noise(linear_psd, dur=DUR, fs=FS, seed=seed))
            slopes.append(measure(wav, {"band": (500.0, 12000.0)}))
        rows.append(row("known_slope", "-2 dB/kHz、500〜12000 Hz", "linear", slopes))
    path = out / "spectral_settings.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["table"], r["condition"], r["sound"],
              *(f"{r[f'{k}_mean']:.3f}({r[f'{k}_sd']:.3f})" for k in KEYS), sep="\t")
    for name, psd in SOUNDS.items():
        for band in ((500.0, None), (0.0, None), (500.0, 8000.0)):
            print("形そのもの", name, band, ["%.3f" % v for v in true_moments(psd, band)])


if __name__ == "__main__":
    main()
