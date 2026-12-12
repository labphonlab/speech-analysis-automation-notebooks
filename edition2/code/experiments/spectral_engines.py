"""同じ区間・同じ設定のモーメントと傾斜を、3つのエンジンで比べる（第6章）。

使い方: python3 experiments/spectral_engines.py --out results/

spectral_settings.py と同じ音（/s/・/ʃ/ に似せた雑音 各30例）と同じ条件を使う。
マルチテーパーは Praat に無いので除く。基準は手元の Praat 本体（praat_cli）の値で、
numpy の実装と Parselmouth（Praat 6.1.38）の値との差の絶対値の最大を出す。

最後に、numpy の実装の窓を「i 番目の標本に i/n の位置の値」に差し替えて、Parselmouth との
差がなくなるかを見る（2つの版の差が窓の位置から来ることの確認）。

出力: spectral_engines.csv、spectral_engines_window.csv
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import speechpipe.spectral as spectral                                # noqa: E402
from spectral_settings import CONDITIONS, KEYS, make_tokens, measure   # noqa: E402


def old_window(name, n):
    """i = 1..n の標本に、i/n の位置の窓の値を掛ける。"""
    if name == "rectangular":
        return np.ones(n)
    a = 0.5 if name == "hanning" else 0.54
    return a - (1 - a) * np.cos(2 * np.pi * np.arange(1, n + 1) / n)


def window_check(tokens, out):
    rows, original = [], spectral._window
    spectral._window = old_window
    try:
        for label in ("基準", "窓長 10 ms", "窓長 40 ms", "ハニング窓"):
            diff = np.zeros(len(KEYS))
            for path in tokens:
                a, b = (measure(path, CONDITIONS[label], backend=x) for x in ("numpy", "parselmouth"))
                diff = np.maximum(diff, [abs(getattr(a, k) - getattr(b, k)) for k in KEYS])
            rows.append({"condition": label, **{f"max_diff_{k}": float(f"{v:.3g}")
                                                for k, v in zip(KEYS, diff)}})
    finally:
        spectral._window = original
    with open(out / "spectral_engines_window.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("i/n の窓", *r.values(), sep="\t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        tokens = [p for paths in make_tokens(Path(d)).values() for p in paths]
        for label, cond in CONDITIONS.items():
            if cond.get("window") == "multitaper":
                continue
            values, engines = {}, {}
            for backend in ("praat_cli", "numpy", "parselmouth"):
                res = [measure(p, cond, backend=backend) for p in tokens]
                values[backend] = np.array([[getattr(r, k) for k in KEYS] for r in res])
                engines[backend] = res[0].provenance["engine"]
            for backend in ("numpy", "parselmouth"):
                diff = np.abs(values[backend] - values["praat_cli"]).max(axis=0)
                rows.append({"condition": label, "engine": engines[backend],
                             "reference": engines["praat_cli"], "n": len(tokens),
                             **{f"max_diff_{k}": float(f"{v:.3g}") for k, v in zip(KEYS, diff)}})
        window_check(tokens, out)
    path = out / "spectral_engines.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["condition"], r["engine"].split()[0],
              *(f"{r[f'max_diff_{k}']:.3g}" for k in KEYS), sep="\t")


if __name__ == "__main__":
    main()
