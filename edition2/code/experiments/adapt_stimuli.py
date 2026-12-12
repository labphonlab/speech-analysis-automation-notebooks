"""F0 の弁別課題の刺激を事前生成し、実測して、一覧を書き出す。

  python3 code/experiments/adapt_stimuli.py --out web

1つの WAV に「音1・無音・音2」を入れる。音と音の間隔をブラウザに任せないためである。
段（2音の差、半音）ごとに、後の音が高い up と、前の音が高い down を作る。
出力: web/audio/*.wav、web/stimuli.csv（1ファイル1行）、web/stimuli.js（ブラウザ用）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.measure import measure_f0  # noqa: E402
from speechpipe.synth import Signal, static_vowel, write_wav  # noqa: E402

FS = 44100
BASE_HZ = 150.0
DUR, GAP = 0.4, 0.5
FORMANTS = ((687, 80), (1283, 90), (3000, 120), (3600, 150), (4500, 200))
LEVELS_ST = np.geomspace(0.05, 4.0, 16)          # 2音の差（半音）


def pair(delta_st: float, order: str) -> Signal:
    low = static_vowel(FORMANTS, f0=BASE_HZ, dur=DUR, fs=FS).samples
    high_hz = BASE_HZ * 2 ** (delta_st / 12)
    high = static_vowel(FORMANTS, f0=high_hz, dur=DUR, fs=FS).samples
    first, second = (low, high) if order == "up" else (high, low)
    x = np.concatenate([first, np.zeros(int(GAP * FS)), second])
    return Signal(x, FS, np.full(x.size, np.nan))


def measured_difference(path: Path) -> float:
    """ファイルを測り直して、後の音から前の音を引いた差（半音）を返す。"""
    track = measure_f0(path, pitch_floor=75, pitch_ceiling=400)
    f0 = []
    for start in (0.0, DUR + GAP):
        inside = (track.times > start + 0.05) & (track.times < start + DUR - 0.05)
        f0.append(np.nanmedian(track.f0[inside]))
    return float(12 * np.log2(f0[1] / f0[0]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    (out / "audio").mkdir(parents=True, exist_ok=True)
    rows = []
    for k, delta in enumerate(LEVELS_ST):
        for order in ("up", "down"):
            path = out / "audio" / f"pair{k:02d}_{order}.wav"
            write_wav(path, pair(delta, order))
            target = delta if order == "up" else -delta
            rows.append({"file": f"audio/{path.name}", "level": k, "order": order,
                         "target_st": round(float(target), 4),
                         "measured_st": round(measured_difference(path), 4),
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    with open(out / "stimuli.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    data = {"levels": [float(np.log10(d)) for d in LEVELS_ST],
            "pairs": [{o: f"audio/pair{k:02d}_{o}.wav" for o in ("up", "down")}
                      for k in range(len(LEVELS_ST))]}
    (out / "stimuli.js").write_text(
        "const STIMULI = " + json.dumps(data) + ";\n"
        "if (typeof module !== 'undefined') module.exports = STIMULI;\n", encoding="utf-8")
    err = [abs(r["measured_st"] - r["target_st"]) for r in rows]
    print(f"{len(rows)} ファイル、段は {LEVELS_ST[0]:.3f}〜{LEVELS_ST[-1]:.3f} 半音、"
          f"隣の段の比は {LEVELS_ST[1] / LEVELS_ST[0]:.3f}")
    print(f"指定した差と実測の差の食い違い: 最大 {max(err):.4f} 半音")


if __name__ == "__main__":
    main()
