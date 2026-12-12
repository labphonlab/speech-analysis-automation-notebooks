"""第18章の例題: 区間ごとの F0 の中央値を表にする。

仕様は本文の「仕様書を工程の表から起こす」の節にある。受け入れテストは
tests/test_review_f0_table.py、回帰テストは tests/test_regression_example.py。

使い方:  python3 experiments/review_f0_table.py フォルダ
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import parselmouth

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.intervals import summarize_interval  # noqa: E402
from speechpipe.measure import measure_f0  # noqa: E402
from speechpipe.textgrid import read_textgrid  # noqa: E402

SETTINGS = dict(tier="vowel", method="raw_ac", time_step=0.01,
                pitch_floor=75.0, pitch_ceiling=500.0, min_voiced=0.5)
COLUMNS = ("file", "interval", "label", "start_s", "end_s",
           "f0_median_hz", "n_frames", "n_voiced", "status")


def pair_files(folder):
    """拡張子を除いた名前で WAV と TextGrid を組にする。片方だけのものも返す。"""
    folder = Path(folder)
    wavs = {p.stem: p for p in folder.glob("*.wav")}
    grids = {p.stem: p for p in folder.glob("*.TextGrid")}
    return [(s, wavs.get(s), grids.get(s)) for s in sorted(wavs.keys() | grids.keys())]


def track_f0(wav, s):
    return measure_f0(wav, method=s["method"], time_step=s["time_step"],
                      pitch_floor=s["pitch_floor"], pitch_ceiling=s["pitch_ceiling"])


def interval_row(track, iv, s):
    """区間 [xmin, xmax) に時刻があるフレームから、1区間分の列を作る。"""
    got = summarize_interval(track.times, track.f0, iv.xmin, iv.xmax, "median", s["min_voiced"])
    if got.n_frames == 0:
        status = "フレームが無い"
    elif got.n_valid == 0:
        status = "有声フレームが無い"
    elif np.isnan(got.value):
        status = "有声の割合が下限未満"
    else:
        status = "ok"
    return {"start_s": iv.xmin, "end_s": iv.xmax, "f0_median_hz": got.value,
            "n_frames": got.n_frames, "n_voiced": got.n_valid, "status": status}


def _failed_row(stem, status):
    """測れなかったファイルも1行にする。"""
    row = dict.fromkeys(COLUMNS)
    row.update(file=stem, label="", f0_median_hz=float("nan"), status=status)
    return row


def f0_table(folder, **settings):
    """(行のリスト, 来歴) を返す。知らない設定名と、点層の指定は止める。"""
    unknown = set(settings) - set(SETTINGS)
    if unknown:
        raise TypeError(f"unknown settings: {sorted(unknown)}")
    s = {**SETTINGS, **settings}
    rows, provenance = [], {"settings": s}
    for stem, wav, grid in pair_files(folder):
        if wav is None or grid is None:
            rows.append(_failed_row(stem, "WAV が無い" if wav is None else "TextGrid が無い"))
            continue
        try:
            tier = read_textgrid(grid).tier(s["tier"])
            track = track_f0(wav, s)
        except (parselmouth.PraatError, ValueError, KeyError) as e:   # 入力の不備だけを行に残す
            rows.append(_failed_row(stem, f"読めない: {type(e).__name__}"))
            continue
        if tier.is_point_tier:
            raise ValueError(f"tier {s['tier']!r} is a point tier; need an interval tier")
        provenance["engine"] = track.provenance["engine"]
        for i, iv in enumerate(tier.items, 1):
            if iv.text.strip():
                rows.append({"file": stem, "interval": i, "label": iv.text,
                             **interval_row(track, iv, s)})
    return rows, provenance


if __name__ == "__main__":
    table, prov = f0_table(sys.argv[1])
    print("# " + str(prov))
    print("\t".join(COLUMNS))
    for r in table:
        print("\t".join("" if r[c] is None else f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])
                        for c in COLUMNS))
