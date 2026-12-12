"""オクターブ飛びを、設定の側から起こして測る（第5章 §5.2）。

探索範囲の外に声があるとき、F0 の推定は欠測を返すとはかぎらず、**本来の半分や2倍の値**を
返すことがある。エラーは出ない。ここでは合成音（既知の F0）に対して、上限を声より低く、
または下限を声より高く置いて、何が返るかを数える。

使い方:  python3 experiments/f0_octave.py --out results/f0/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.measure import measure_f0  # noqa: E402
from speechpipe.synth import f0_test_signal, write_wav  # noqa: E402

KINDS = {"steady100": 100.0, "steady150": 150.0, "steady220": 220.0, "steady300": 300.0}
# (名前, floor, ceiling)
SETTINGS = [
    ("既定（75–600）", 75.0, 600.0),
    ("上限を声より低く（75–150）", 75.0, 150.0),
    ("下限を声より高く（250–600）", 250.0, 600.0),
]


def classify(measured: np.ndarray, truth: float, tol: float = 0.06):
    """各フレームを、正しい／半分／2倍／その他に分ける。tol は相対の許容。"""
    m = measured[np.isfinite(measured)]
    if m.size == 0:
        return dict(n=0, ok=0, half=0, double=0, other=0)
    r = m / truth
    ok = np.abs(r - 1.0) <= tol
    half = np.abs(r - 0.5) <= tol / 2
    dbl = np.abs(r - 2.0) <= tol * 2
    return dict(n=int(m.size), ok=int(ok.sum()), half=int(half.sum()),
                double=int(dbl.sum()), other=int(m.size - ok.sum() - half.sum() - dbl.sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/f0")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, truth in KINDS.items():
        sig = f0_test_signal(kind)
        wav = out / f"{kind}.wav"
        write_wav(wav, sig)
        for label, floor, ceil in SETTINGS:
            tr = measure_f0(wav, backend="parselmouth", method="raw_ac",
                            pitch_floor=floor, pitch_ceiling=ceil)
            f0 = np.asarray(tr.f0, dtype=float)
            c = classify(f0, truth)
            med = float(np.nanmedian(f0)) if np.isfinite(f0).any() else float("nan")
            rows.append({"音": kind, "本当の F0": truth, "設定": label,
                         "floor": floor, "ceiling": ceil,
                         "有声フレーム": c["n"], "正しい": c["ok"], "半分": c["half"],
                         "2倍": c["double"], "その他": c["other"],
                         "中央値": round(med, 1) if med == med else None,
                         "中央値の比": round(med / truth, 3) if med == med else None})
    df = pd.DataFrame(rows)
    df.to_csv(out / "octave.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(df.to_string(index=False))
    print(f"\n書き出した: {out / 'octave.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
