"""開始と終了の分かっている合成母音で、強度の閾値で引いた境界の誤差を調べる（第8章）。

使い方: python3 experiments/timing_boundaries.py --out results/

母音 40 個（100〜220 ms、立ち上がり 10 ms、立ち下がり 60 ms、SNR 45 dB）を無音をはさんで並べ、
Praat の To TextGrid (silences) の閾値を変えて、有声側の区間の開始・終了・長さを正解と比べる。
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.synth import FS, Signal, write_wav                              # noqa: E402
from speechpipe.timing import boundary_errors, detect_silences, synth_vowel_tokens  # noqa: E402

THRESHOLDS = [-10.0, -25.0, -35.0]
FALLS = [0.01, 0.03, 0.06, 0.10]        # 立ち下がりの長さ（閾値は −25 dB に固定して比べる）


def match(sounding, truth):
    """正解の母音ごとに、重なりが最も大きい有声側の区間を返す（無ければ NaN の組）。"""
    out = []
    for a, b in truth:
        ov = [(min(b, y) - max(a, x), x, y) for x, y in sounding]
        best = max(ov, default=(0, np.nan, np.nan))
        out.append((best[1], best[2]) if best[0] > 0 else (np.nan, np.nan))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    x, truth = synth_vowel_tokens()
    rows = []
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "tokens.wav"
        write_wav(wav, Signal(x, FS, np.full(x.size, np.nan)))
        for th in THRESHOLDS:
            res = detect_silences(wav, threshold_db=th, min_silent=0.1, min_sounding=0.05)
            sounding = [(a, b) for a, b, lab in res.intervals if lab == "sounding"]
            est = match(sounding, truth)
            ref = np.array(truth)
            est = np.array(est)
            for name, r, e in [("start", ref[:, 0], est[:, 0]), ("end", ref[:, 1], est[:, 1])]:
                s = boundary_errors(r, e)
                rows.append({"threshold_db": th, "what": name, **s})
            # 長さの誤差は、「0 を基準にした長さの差」として同じ要約に通す
            dur_err = (est[:, 1] - est[:, 0]) - (ref[:, 1] - ref[:, 0])
            rows.append({"threshold_db": th, "what": "duration",
                         **boundary_errors(np.zeros(len(truth)), dur_err)})
    print("閾値(dB) 対象      n  欠  偏り(ms)  |誤差|中央値  95%点  10ms内(%)  20ms内(%)")
    for r in rows:
        print(f"{r['threshold_db']:7.0f}  {r['what']:8s} {r['n']:3d} {r['n_missing']:3d} "
              f"{r['mean_signed_ms']:8.1f}  {r['median_abs_ms']:11.1f}  {r['p95_abs_ms']:6.1f}"
              f"  {r['within_10ms_pct']:8.1f}  {r['within_20ms_pct']:8.1f}")
    print("\n立ち下がりの形を変える（閾値 -25 dB）")
    print("立ち下がり(ms)  終了の偏り(ms)  長さの偏り(ms)")
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "tokens.wav"
        for fall in FALLS:
            x, truth = synth_vowel_tokens(fall=fall)
            write_wav(wav, Signal(x, FS, np.full(x.size, np.nan)))
            res = detect_silences(wav, threshold_db=-25.0, min_silent=0.1, min_sounding=0.05)
            est = np.array(match([(a, b) for a, b, lab in res.intervals if lab == "sounding"], truth))
            ref = np.array(truth)
            end_bias = boundary_errors(ref[:, 1], est[:, 1])["mean_signed_ms"]
            dur_bias = float(np.mean((est[:, 1] - est[:, 0]) - (ref[:, 1] - ref[:, 0]))) * 1000
            print(f"{fall * 1000:13.0f}  {end_bias:13.1f}  {dur_bias:13.1f}")
    with open(out / "timing_boundaries.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
