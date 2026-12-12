"""既知のフォルマントを持つ合成母音で、設定・F0・エンジンの影響を測る（第6章）。

使い方: python3 experiments/formant_settings.py --out results/
F1・F2 の値は Yazawa & Kondo (2019) Table 3 の平均、F3〜F5 は本実験で置いた値。
"""
import argparse
import csv
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import available_backends, measure_formants      # noqa: E402
from speechpipe.synth import static_vowel, write_wav             # noqa: E402

BW = (80, 90, 120, 150, 200)
VOWELS = {
    "a_m": (687, 1283, 2500, 3500, 4500),
    "i_m": (301, 2154, 3000, 3600, 4500),
    "a_f": (801, 1530, 2800, 3900, 4950),
    "i_f": (346, 2639, 3300, 4100, 4950),
}
F0S = {"m": (100, 130), "f": (200, 300)}
CEILINGS = (4000, 4500, 5000, 5500, 6000, 6500)
NFORMANTS = (4.0, 5.0, 6.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    backends = [b for b in ("parselmouth", "praat_cli") if b in available_backends()]
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for vowel, freqs in VOWELS.items():
            for f0 in F0S[vowel[-1]]:
                wav = Path(d) / f"{vowel}_{f0}.wav"
                write_wav(wav, static_vowel(tuple(zip(freqs, BW)), f0=f0))
                for backend in backends:
                    for nf in NFORMANTS:
                        for ceil in CEILINGS:
                            tr = measure_formants(wav, backend=backend, max_formant=ceil, n_formants=nf)
                            row = dict(vowel=vowel, f0=f0, backend=backend, n_formants=nf, ceiling=ceil)
                            for k in (1, 2, 3):
                                row[f"true_f{k}"] = freqs[k - 1]
                                row[f"f{k}"] = round(tr.median(k, 0.1, 0.4), 1)
                            rows.append(row)
    path = out / "formant_settings.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(path, len(rows), "rows", {b: available_backends()[b] for b in backends})


if __name__ == "__main__":
    main()
