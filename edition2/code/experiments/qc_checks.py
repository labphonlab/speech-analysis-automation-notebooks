"""第12章の本文に載せた数を出す。先に qc_table.py を実行して表を作っておく。

使い方: python3 experiments/qc_checks.py --dir 作業フォルダ

1. floor     … F0 の下限を 75 と 50 にしたときの、話者と位置ごとの平均と正解。
2. rules     … 外れ値の旗の4つの規則を、正解（大外れ＝F1 か F2 の相対誤差 20% 超）と比べる。
3. ceiling   … 声道の短い s4 の上限周波数を母音ごとに選び直し、全例を測り直す（第6章の手順）。
4. sampling  … 抜き取りの種を 1〜200 に変えたときの、誤りの割合の推定の散らばり。
5. lightness … coolwarm の相関値ごとの CIE 明度 L*。
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import (YAZAWA2019, choose_ceiling, measure_f0, measure_formants,   # noqa: E402
                        nearest_vowel)
from speechpipe.intervals import summarize_interval                                 # noqa: E402
from speechpipe.qc import (flag_outliers, paired, review_cells, sample_for_review,   # noqa: E402
                           weighted_rate, zero_error_upper_bound)

COLS = ["f1_hz", "f2_hz"]


def is_gross(f1, f2, truth):
    return ((f1 / truth.f1_true - 1).abs() > 0.2) | ((f2 / truth.f2_true - 1).abs() > 0.2)


def f0_median(path, dur, floor):
    try:
        tr = measure_f0(path, pitch_floor=floor, pitch_ceiling=500)
    except Exception:                                # 読めないファイル
        return np.nan
    return summarize_interval(tr.times, tr.f0, 0, dur, min_valid=0.5).value


def floor_effect(df, truth):
    d = df.assign(f0_50=[f0_median(f, ms / 1000, 50) for f, ms in zip(df.file, df.duration_ms)],
                  f0_true=truth.f0_true)
    print(d.groupby(["speaker", "position"])[["f0_hz", "f0_50", "f0_true"]].mean().round(1))
    s2 = (d.speaker == "s2") & (d.position == "final")
    print("s2 句末で値が残った例の正解の平均", round(d.f0_true[s2 & d.f0_hz.notna()].mean(), 1))
    print("下限 50 Hz の欠測", int(d.f0_50.isna().sum()))


def rules(df, truth):
    gross = is_gross(df.f1_hz, df.f2_hz, truth)
    cell = df.groupby(["speaker", "vowel"])[COLS]
    flagged = flag_outliers(df, COLS)
    found = {
        "pooled z": ((df[COLS] - df[COLS].mean()) / df[COLS].std()).abs().gt(3).any(axis=1),
        "cell z": ((df[COLS] - cell.transform("mean"))
                   / cell.transform("std")).abs().gt(3).any(axis=1),
        "cell MAD": flagged[["f1_hz_check", "f2_hz_check"]].eq("flag").any(axis=1),
        "reference": pd.Series(
            [not np.isnan(a + b) and nearest_vowel(a, b, s) != v
             for a, b, s, v in zip(df.f1_hz, df.f2_hz, df.sex, df.vowel)], index=df.index)}
    print("大外れ", int(gross.sum()), df[gross].groupby(["speaker", "vowel"]).size().to_dict())
    for name, f in found.items():
        print(f"{name:<9} 旗 {f.sum():2d}  大外れ {(f & gross).sum():2d}"
              f"  大外れでない {(f & ~gross).sum():2d}")
    return gross


def reselect_ceiling(df, truth):
    selected = df.loc[df.speaker == "s4"]
    settings = []
    for (speaker, vowel), group in selected.groupby(["speaker", "vowel"], sort=False):
        tokens = [(r.file, 0.0, r.duration_ms / 1000) for r in group.itertuples()]
        res = choose_ceiling(tokens, range(4500, 8001, 50),
                             reference=YAZAWA2019["female"][vowel][:2])
        settings.append({"speaker": speaker, "vowel": vowel, "ceiling_hz": res.best})
        print(f"{speaker} /{vowel}/ 上限 {res.best} Hz  範囲の端 {res.at_edge}")
    settings = pd.DataFrame(settings)
    to_measure = selected.merge(settings, on=["speaker", "vowel"], how="left",
                                validate="many_to_one")
    if to_measure.ceiling_hz.isna().any():
        raise ValueError("上限が未確定の話者・母音の組がある")
    new = df.set_index("token")[COLS].copy()
    for r in to_measure.itertuples():
        d = r.duration_ms / 1000
        fm = measure_formants(r.file, max_formant=r.ceiling_hz)
        new.loc[r.token] = [fm.median(n, 0.3 * d, 0.7 * d) for n in (1, 2)]
    remeasured = new.loc[to_measure.token].add_suffix("_rechecked")
    audit = to_measure[["token", "speaker", "vowel", "ceiling_hz", *COLS]].join(
        remeasured, on="token", validate="one_to_one")
    audit.to_csv("qc_ceiling_recheck.csv", index=False, na_rep="NaN")
    new = new.loc[df.token].set_axis(df.index)
    print("測り直し後の大外れ", int(is_gross(new.f1_hz, new.f2_hz, truth).sum()))


def sampling(df, gross):
    est = []
    for seed in range(1, 201):
        s = sample_for_review(df, n=3, seed=seed)
        est.append(weighted_rate(df, s, gross.set_axis(df.token)[s.token].to_numpy()))
    print("推定の 5%点と95%点", np.percentile(est, [5, 95]).round(3), "全数", round(gross.mean(), 3))
    s = sample_for_review(df, n=3, seed=1)
    cells = review_cells(df, s, gross.set_axis(df.token)[s.token].to_numpy())
    print("層", len(cells), "全体 N =", int(cells.N.sum()), " 抜いた n =", int(cells.n.sum()),
          " 層の大きさ", sorted(set(cells.N)), " 層ごとに抜いた数", sorted(set(cells.n)))
    print("誤り0/60の95%上限（復元近似） 単純無作為 ", round(1 - 0.05 ** (1 / 60), 4),
          " 層化（層の大きさと抜いた数から）", round(zero_error_upper_bound(cells.N, cells.n), 4))
    print("参考（復元近似）: 大きさの違う層（100, 10, 10, 10, 10）から3例ずつ",
          round(zero_error_upper_bound([100, 10, 10, 10, 10], 3), 3),
          " 単純無作為の式", round(1 - 0.05 ** (1 / 15), 3))


def lightness(rgb):
    c = np.array(rgb[:3])
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = lin @ [0.2126, 0.7152, 0.0722]
    return 116 * np.cbrt(y) - 16 if y > 0.008856 else 903.3 * y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="qc_table.py の出力先")
    args = ap.parse_args()
    os.chdir(args.dir)
    df = pd.read_csv("qc_tokens.csv")
    # 正解の表は行の位置ではなく、token のキーで対応させる（重複・不足は ValueError）
    truth = paired(df, pd.read_csv("qc_truth.csv"), "token")[1].reset_index()
    floor_effect(df, truth)
    gross = rules(df, truth)
    reselect_ceiling(df, truth)
    sampling(df, gross)
    cmap = matplotlib.colormaps["coolwarm"]
    print("coolwarm の L*",
          {r: round(float(lightness(cmap((r + 1) / 2))), 1) for r in (-1.0, -0.5, 0.0, 0.5, 1.0)})


if __name__ == "__main__":
    main()
