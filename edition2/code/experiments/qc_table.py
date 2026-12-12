"""品質管理の実習に使う測定表を、合成音から作る（第12章）。

使い方: python3 experiments/qc_table.py --out 作業フォルダ
        python3 experiments/qc_table.py --out 作業フォルダ --second

1回目は、作業フォルダに音声（wav/）、測定表 qc_tokens.csv、正解の表 qc_truth.csv を作る。
--second は、同じ音声を Praat 本体（F0 は filtered AC、フォルマントは同じ設定）で
測り直し、qc_tokens_praat.csv を作る。1回目の後に実行する。

4人の「話者」が、5母音を句の途中（mid）と句末（final）で8回ずつ言ったことにする。
F1・F2 の平均は Yazawa & Kondo (2019) Table 3 の短母音。F3〜F5、F0、長さは本実験で置いた値。
s4 は声道の短い話者（女声の F1〜F5 をすべて 1.2 倍）で、s2 は声の低い話者である。
2つのファイルは中身を壊し、1つは 30 ms に切ってある（測れない例を作るため）。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import measure_f0, measure_formants                 # noqa: E402
from speechpipe.intervals import summarize_interval                 # noqa: E402
from speechpipe.qc import measure_status                            # noqa: E402
from speechpipe.reference import YAZAWA2019                         # noqa: E402
from speechpipe.synth import FS, Signal, vowel_like, write_wav      # noqa: E402

VOWELS = "iea ou".replace(" ", "")
BW = (80, 90, 120, 150, 200)
UPPER = {"male": {"i": (3000, 3600, 4500), "e": (2650, 3550, 4500), "a": (2500, 3500, 4500),
                  "o": (2500, 3500, 4500), "u": (2400, 3500, 4500)},
         "female": {"i": (3300, 4100, 4950), "e": (3000, 4000, 4950), "a": (2800, 3900, 4950),
                    "o": (2800, 3900, 4950), "u": (2750, 3900, 4950)}}
# 話者: 性別、句の途中と句末の F0（Hz）、フォルマントの倍率
SPEAKERS = {"s1": ("male", 125, 105, 1.0), "s2": ("male", 95, 74, 1.0),
            "s3": ("female", 220, 190, 1.0), "s4": ("female", 250, 215, 1.2)}
DUR = {"mid": 0.12, "final": 0.20}
N_REP = 8
MAX_FORMANT = {"male": 5000, "female": 5500}
BROKEN = ("s3_a_final_2", "s3_o_mid_5")     # 中身を壊すファイル
SHORT = ("s1_u_mid_3",)                     # 30 ms に切るファイル
MIN_VALID = 0.5


def synthesize(formants, f0, dur, rng):
    """ゆるく下がる F0 を持つ母音に、SN 比 35 dB の白色雑音を足す。"""
    n = int(round(dur * FS))
    contour = np.geomspace(f0 * 1.06, f0 / 1.06, n)
    y = np.diff(vowel_like(contour, FS, formants=formants), prepend=0.0)
    env = np.ones(n)
    ramp = int(0.01 * FS)
    env[:ramp] = np.linspace(0, 1, ramp)
    env[-ramp:] = np.linspace(1, 0, ramp)
    y = y * env
    y = y + rng.standard_normal(n) * np.sqrt(np.mean(y ** 2) / 10 ** 3.5)
    return Signal(0.5 * y / np.max(np.abs(y)), FS, contour)


def make_audio(out: Path, seed: int) -> pd.DataFrame:
    """音声を書き、1例1行の正解の表を返す。"""
    rng = np.random.default_rng(seed)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rows = []
    for spk, (sex, f0_mid, f0_final, scale) in SPEAKERS.items():
        for vowel in VOWELS:
            f1, f2, _ = YAZAWA2019[sex][vowel]
            base = np.array((f1, f2, *UPPER[sex][vowel]), float) * scale
            for position, f0_base in (("mid", f0_mid), ("final", f0_final)):
                for rep in range(N_REP):
                    token = f"{spk}_{vowel}_{position}_{rep}"
                    freqs = base.copy()
                    freqs[:3] *= 1 + 0.03 * rng.standard_normal(3)
                    f0 = f0_base * (1 + 0.05 * rng.standard_normal())
                    dur = 0.03 if token in SHORT else DUR[position] * rng.uniform(0.85, 1.15)
                    sig = synthesize(tuple(zip(freqs, BW)), f0, dur, rng)
                    path = out / "wav" / f"{token}.wav"
                    write_wav(path, sig)
                    if token in BROKEN:
                        path.write_bytes(b"RIFF0000broken")
                    rows.append({"token": token, "file": f"wav/{token}.wav", "speaker": spk,
                                 "sex": sex, "vowel": vowel, "position": position,
                                 "duration_ms": sig.duration * 1000, "f0_true": f0,
                                 "f1_true": freqs[0], "f2_true": freqs[1]})
    return pd.DataFrame(rows)


def measure_token(path, dur, sex, backend="parselmouth", method="raw_ac", floor=75.0):
    """1例を測る。失敗しても行を返し、状態の列に何が起きたかを残す。"""
    nan = float("nan")
    row = {"f0_hz": nan, "f0_frames": 0, "f0_valid": nan, "f0_status": "error",
           "f1_hz": nan, "f2_hz": nan, "fm_status": "error", "message": ""}
    try:
        tr = measure_f0(path, backend=backend, method=method, pitch_floor=floor, pitch_ceiling=500)
        s = summarize_interval(tr.times, tr.f0, 0.0, dur, "median", min_valid=MIN_VALID)
        row |= {"f0_hz": s.value, "f0_frames": s.n_frames, "f0_valid": s.valid_fraction,
                "f0_status": measure_status(s.n_frames, s.n_valid, MIN_VALID),
                "engine": tr.provenance["engine"], "f0_method": method, "f0_floor": floor}
    except Exception as e:                       # 測定の失敗は、行の中に残す
        row["message"] = _first_line(e)
    try:
        fm = measure_formants(path, backend=backend, max_formant=MAX_FORMANT[sex])
        f1 = fm.median(1, 0.3 * dur, 0.7 * dur)
        f2 = fm.median(2, 0.3 * dur, 0.7 * dur)
        row |= {"f1_hz": f1, "f2_hz": f2, "max_formant": MAX_FORMANT[sex],
                "fm_status": "no_value" if np.isnan(f1) or np.isnan(f2) else "ok"}
    except Exception as e:
        row["message"] = row["message"] or _first_line(e)
    return row


def _first_line(e: Exception) -> str:
    return f"{type(e).__name__}: {str(e).strip().splitlines()[0]}"


def measure_table(out: Path, truth: pd.DataFrame, **kw) -> pd.DataFrame:
    rows = []
    for t in truth.to_dict("records"):
        keys = ("token", "file", "speaker", "sex", "vowel", "position", "duration_ms")
        rows.append({k: t[k] for k in keys}
                    | measure_token(out / t["file"], t["duration_ms"] / 1000, t["sex"], **kw))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="作業フォルダ（音声と表を書く）")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--second", action="store_true", help="Praat 本体で同じ音声を測り直す")
    ap.add_argument("--floor", type=float, default=75.0, help="1回目の F0 の下限（Hz）")
    args = ap.parse_args()
    out = Path(args.out)
    if args.second:
        truth = pd.read_csv(out / "qc_truth.csv")
        df = measure_table(out, truth, backend="praat_cli", method="filtered_ac", floor=50.0)
        name = "qc_tokens_praat.csv"
    else:
        truth = make_audio(out, args.seed)
        truth.to_csv(out / "qc_truth.csv", index=False)
        df = measure_table(out, truth, floor=args.floor)
        name = "qc_tokens.csv"
    df.to_csv(out / name, index=False, na_rep="NaN")
    print(f"入力 {len(truth)} 例 / 表 {len(df)} 行 → {out / name}")


if __name__ == "__main__":
    main()
