"""無音区間の検出の設定が、ポーズの数と調音速度をどう変えるかを調べる（第8章）。

使い方: python3 experiments/timing_pauses.py --out results/

合成した「発話」（音節 24、閉鎖の無音 7、ポーズ 4）に、Praat の To TextGrid (silences) を
閾値・最短無音長・雑音の量を変えて当てる。手元に Praat 本体があれば、同じ設定の結果が
Parselmouth と一致するかも確かめる。
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.measure import find_praat, praat_version                        # noqa: E402
from speechpipe.synth import FS, Signal, write_wav                              # noqa: E402
from speechpipe.timing import detect_silences, pauses, rates, synth_utterance   # noqa: E402

THRESHOLDS = [-15.0, -25.0, -35.0]
MIN_SILENT = [0.05, 0.1, 0.25]
SNRS = [45, 30, 20]

PRAAT_SCRIPT = """\
form: "silences"
    sentence: "path", ""
    real: "threshold", "-25"
endform
sound = Read from file: path$
grid = To TextGrid (silences): 100, 0.0, threshold, 0.05, 0.1, "silent", "sounding"
n = Get number of intervals: 1
for i to n
    a = Get start time of interval: 1, i
    b = Get end time of interval: 1, i
    label$ = Get label of interval: 1, i
    appendInfoLine: fixed$ (a, 6), tab$, fixed$ (b, 6), tab$, label$
endfor
"""


def save(path, x):
    write_wav(path, Signal(x, FS, np.full(x.size, np.nan)))


def add_bump(x, gain_db, seed=1):
    """冒頭の無音に、40 ms の雑音（母音の実効値より gain_db 大きい）を足す。"""
    rng = np.random.default_rng(seed)
    y = x.copy()
    n, i = int(0.04 * FS), int(0.1 * FS)
    b = rng.standard_normal(n) * np.hanning(n)
    ref = np.mean(x[int(0.3 * FS):int(0.43 * FS)] ** 2)          # 最初の音節
    y[i:i + n] += b * np.sqrt(ref / np.mean(b ** 2)) * 10 ** (gain_db / 20)
    return 0.5 * y / np.max(np.abs(y))


def measure(wav, truth, th, min_silent):
    res = detect_silences(wav, threshold_db=th, min_silent=min_silent)
    p = pauses(res, min_pause=min_silent)
    r = rates(truth["n_syllables"], truth["start"], truth["end"], p)
    return p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "u.wav"
        for snr in SNRS:
            x, truth = synth_utterance(snr_db=snr)
            save(wav, x)
            p_true = truth["pauses"]
            r_true = rates(truth["n_syllables"], truth["start"], truth["end"], p_true)
            print(f"SNR {snr} dB   正解: ポーズ {len(p_true)} 個、計 {r_true['pause_s']:.2f} s、"
                  f"発話速度 {r_true['speech_rate']:.2f}、調音速度 {r_true['articulation_rate']:.2f}")
            print("閾値  最短長  個数  計(s)  調音速度  各ポーズ(ms)")
            for th in THRESHOLDS:
                for ms in MIN_SILENT:
                    p, r = measure(wav, truth, th, ms)
                    lens = [round((b - a) * 1000) for a, b in p]
                    print(f"{th:4.0f}  {ms:5.2f}  {len(p):4d}  {r['pause_s']:5.2f}  "
                          f"{r['articulation_rate']:8.2f}  {lens}")
                    rows.append({"snr_db": snr, "threshold_db": th, "min_silent_s": ms,
                                 "n_pauses": len(p), "pause_s": f"{r['pause_s']:.3f}",
                                 "speech_rate": f"{r['speech_rate']:.3f}",
                                 "articulation_rate": f"{r['articulation_rate']:.3f}"})
            print()

        print("録音の冒頭に 40 ms の物音を足す（SNR 45 dB、閾値 -25 dB、最短長 0.1 s）")
        x, truth = synth_utterance()
        for gain in (None, 6, 12):
            save(wav, x if gain is None else add_bump(x, gain))
            p, r = measure(wav, truth, -25.0, 0.1)
            name = "なし" if gain is None else f"+{gain} dB"
            print(f"物音 {name:6s} 個数 {len(p)}  調音速度 {r['articulation_rate']:.2f}  "
                  f"{[round((b - a) * 1000) for a, b in p]}")

        praat = find_praat()
        if praat:
            script = Path(d) / "sil.praat"
            script.write_text(PRAAT_SCRIPT, encoding="utf-8")
            save(wav, x)
            worst, same = 0.0, True
            for th in THRESHOLDS:
                done = subprocess.run([praat, "--utf8", "--run", str(script), str(wav), str(th)],
                                      capture_output=True, text=True, check=True)
                cli = [ln.split("\t") for ln in done.stdout.splitlines() if ln.strip()]
                pm = detect_silences(wav, threshold_db=th, min_silent=0.05).intervals
                same &= len(cli) == len(pm) and all(c[2] == q[2] for c, q in zip(cli, pm))
                worst = max([worst] + [max(abs(float(c[0]) - q[0]), abs(float(c[1]) - q[1]))
                                       for c, q in zip(cli, pm)])
            print(f"\n{praat_version(praat)} との比較: 区間の数とラベルが一致 {same}、"
                  f"時刻の差の最大 {worst * 1000:.3f} ms")
    with open(out / "timing_pauses.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
