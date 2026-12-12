"""F0 を変えて、F1・F2 の誤差の大きさと偏りを調べる（第6章）。

使い方: python3 experiments/formant_error.py --out results/
        python3 experiments/formant_error.py --out results/n400 --n 400

女声の /a/ /i/（F1・F2 の平均は Yazawa & Kondo 2019 Table 3、F3〜F5 は本実験で置いた値）を、
F1〜F3 を例ごとに揺らして40例ずつ合成し、設定を固定（個数5、上限 5500 Hz）して測る。
フォルマントの分布は同じまま F0 だけを変えるので、差は F0 の効果である。
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import measure_formants                          # noqa: E402
from speechpipe.synth import static_vowel, write_wav             # noqa: E402

BW = (80, 90, 120, 150, 200)
VOWELS = {"a": (801, 1530, 2800, 3900, 4950), "i": (346, 2639, 3300, 4100, 4950)}
F0S = (100, 150, 200, 250, 300, 350)
N = 40
DUR = 0.2
GROSS = 20       # 相対誤差がこれ（%）を超えたら「大外れ」と数える


def summarize(est, true):
    """測定値と正解（同じ長さ）から、誤差の要約を返す。"""
    err = est - true
    return {"bias_hz": float(np.mean(err)),
            "median_abs_hz": float(np.median(np.abs(err))),
            "p95_abs_hz": float(np.percentile(np.abs(err), 95)),
            "n_gross": int((np.abs(err) / true * 100 > GROSS).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--n", type=int, default=N, help="条件ごとの例の数")
    args = ap.parse_args()
    n_tokens = args.n
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for vowel, base in VOWELS.items():
            rng = np.random.default_rng(args.seed)      # 母音ごとに同じ揺れを使う
            freqs = np.array(base, float) * np.ones((n_tokens, 5))
            freqs[:, :3] *= 1 + 0.03 * rng.standard_normal((n_tokens, 3))
            for f0 in F0S:
                est = np.zeros((n_tokens, 2))
                for k in range(n_tokens):
                    wav = Path(d) / "v.wav"
                    write_wav(wav, static_vowel(tuple(zip(freqs[k], BW)), f0=f0, dur=DUR))
                    tr = measure_formants(wav, max_formant=5500)
                    est[k] = tr.median(1, 0.3 * DUR, 0.7 * DUR), tr.median(2, 0.3 * DUR, 0.7 * DUR)
                for n in (1, 2):
                    s = summarize(est[:, n - 1], freqs[:, n - 1])
                    rows.append({"vowel": vowel, "f0": f0, "formant": f"F{n}", "n": n_tokens,
                                 **{k: round(v, 1) for k, v in s.items()}})
    path = out / "formant_error_by_f0.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*r.values(), sep="\t")


if __name__ == "__main__":
    main()
