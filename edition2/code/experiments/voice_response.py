"""声質の指標が何に反応し、何に反応しないかを、正解の分かる合成音で確かめる。

1つの条件だけを基準から変えた音を、乱数の種を変えて5回作り、各指標の中央値を出す。

    python3 experiments/voice_response.py                 # Parselmouth（Praat 6.1.38）
    python3 experiments/voice_response.py --backend praat_cli
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speechpipe.measure import measure_cpp, measure_intensity  # noqa: E402
from speechpipe.synth import write_wav  # noqa: E402
from speechpipe.voice import measure_voice, perturbed_vowel  # noqa: E402

SEEDS = range(1, 6)
VOWEL_I = ((301, 80), (2154, 90), (3000, 120))
VOWEL_U = ((348, 80), (1435, 90), (2400, 120))
CONDITIONS = [
    ("基準（/a/、120 Hz、揺れ・雑音なし）", {}),
    ("周期の揺れ 0.5%", {"jitter": 0.005}),
    ("周期の揺れ 1%", {"jitter": 0.01}),
    ("周期の揺れ 2%", {"jitter": 0.02}),
    ("振幅の揺れ 2%", {"shimmer": 0.02}),
    ("振幅の揺れ 5%", {"shimmer": 0.05}),
    ("振幅の揺れ 10%", {"shimmer": 0.10}),
    ("雑音 HNR 30 dB", {"hnr_db": 30}),
    ("雑音 HNR 20 dB", {"hnr_db": 20}),
    ("雑音 HNR 10 dB", {"hnr_db": 10}),
    ("大きさを 1/10（-20 dB）", {"rms": 0.005}),
    ("F0 80 Hz", {"f0": 80}),
    ("F0 220 Hz", {"f0": 220}),
    ("F0 が 120→180 Hz に上昇", {"f0": (120, 180)}),
    ("母音 /i/", {"formants": VOWEL_I}),
    ("母音 /u/", {"formants": VOWEL_U}),
]
COLUMNS = ("intensity_db", "true_jitter_pct", "jitter_pct", "true_shimmer_pct", "shimmer_pct",
           "hnr_db", "cpps_db")


def one(path, params, seed, backend):
    sig = perturbed_vowel(seed=seed, **params)
    write_wav(path, sig)
    v = measure_voice(path, backend=backend)
    return {"intensity_db": measure_intensity(path, backend=backend).mean(),
            "true_jitter_pct": 100 * sig.meta["jitter_local"],
            "jitter_pct": 100 * v.jitter_local,
            "true_shimmer_pct": 100 * sig.meta["shimmer_local"],
            "shimmer_pct": 100 * v.shimmer_local,
            "hnr_db": v.hnr_db,
            "cpps_db": measure_cpp(path, backend=backend).value}


def by_duration(backend, seeds=range(1, 41)):
    """周期の揺れ 1% の音で、測る区間を短くすると jitter がどれだけ散るか。"""
    print("\n| 区間の長さ | 周期数の中央値 | jitter 測定の中央値 (%) | 5%点〜95%点 (%) |")
    print("|---|---|---|---|")
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        got = {dur: [] for dur in (0.07, 0.2, 0.8)}
        for s in seeds:
            write_wav(wav, perturbed_vowel(jitter=0.01, seed=s))
            for dur in got:
                v = measure_voice(wav, 0.1, 0.1 + dur, backend=backend)
                got[dur].append((v.n_periods, 100 * v.jitter_local))
    for dur, rows in got.items():
        n, j = np.array(rows).T
        print(f"| {1000 * dur:.0f} ms | {np.median(n):.0f} | {np.nanmedian(j):.2f} "
              f"| {np.nanpercentile(j, 5):.2f}〜{np.nanpercentile(j, 95):.2f} |")


def quantization():
    """大きさを下げると HNR と CPPS が下がるのは、16 bit に丸めた雑音のせいかを確かめる。"""
    import parselmouth
    from parselmouth.praat import call
    print("\n| 実効値 | 書き方 | HNR (dB) | CPPS (dB) |")
    print("|---|---|---|---|")
    for rms in (0.05, 0.005):
        sig = perturbed_vowel(seed=1, rms=rms)
        for label, x in (("丸めない", sig.samples),
                         ("16 bit", np.round(sig.samples * 32767) / 32768)):
            snd = parselmouth.Sound(x, sig.fs)
            h = call(call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0), "Get mean", 0, 0)
            c = call(call(snd, "To PowerCepstrogram", 60, 0.002, 5000, 50), "Get CPPS", "no",
                     0.01, 0.001, 60, 330, 0.05, "parabolic", 0.001, 0, "Straight", "Robust")
            print(f"| {rms} | {label} | {h:.1f} | {c:.1f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="parselmouth", choices=["parselmouth", "praat_cli"])
    ap.add_argument("--out", help="CSV を書くフォルダ")
    args = ap.parse_args()
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for label, params in CONDITIONS:
            got = [one(Path(d) / "x.wav", params, s, args.backend) for s in SEEDS]
            rows.append({"condition": label,
                         **{k: float(np.median([g[k] for g in got])) for k in COLUMNS}})
    print("| 条件 | 強度 | jitter 正解→測定 (%) | shimmer 正解→測定 (%) | HNR | CPPS |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['condition']} | {r['intensity_db']:.1f} "
              f"| {r['true_jitter_pct']:.2f} → {r['jitter_pct']:.2f} "
              f"| {r['true_shimmer_pct']:.2f} → {r['shimmer_pct']:.2f} "
              f"| {r['hnr_db']:.1f} | {r['cpps_db']:.1f} |")
    by_duration(args.backend)
    if args.backend == "parselmouth":
        quantization()
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"voice_response_{args.backend}.csv", "w", newline="",
                  encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["condition", *COLUMNS])
            w.writeheader()
            for r in rows:
                w.writerow({k: (v if isinstance(v, str) else round(v, 4)) for k, v in r.items()})


if __name__ == "__main__":
    main()
