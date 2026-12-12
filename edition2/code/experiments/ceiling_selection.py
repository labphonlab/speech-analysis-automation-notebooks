"""合成した「話者」で、上限周波数の決め方を比べる（第6章）。

使い方: python3 experiments/ceiling_selection.py --out results/
        python3 experiments/ceiling_selection.py --out results/wide --upper 8000 --step 50

3人の「話者」について、5母音を20例ずつ作る。男声と女声の F1・F2 の平均は Yazawa & Kondo
(2019) Table 3 の短母音、F3〜F5 は本実験で置いた値。3人目（f12）は声道の短い話者で、
女声の F1〜F5 をすべて 1.2 倍にする。例ごとに F0 と F1〜F3 を揺らし、正解は例ごとに残す。

比べる決め方:
  male_default  … 男声向けの 5000 Hz（女声の2人だけ）
  fixed         … 性別の目安（男 5000、女 5500 Hz）
  var           … 話者と母音ごとに、ばらつき最小（Escudero et al. 2009 の基準）
  var_ref       … 同じ基準に、代表値から離れる上限を外す歯止めを足す
  speaker_ref   … 歯止めを足したうえで、話者ごとに1つ（母音の点数の和が最小）
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import available_backends, choose_ceiling        # noqa: E402
from speechpipe.synth import static_vowel, write_wav             # noqa: E402

BW = (80, 90, 120, 150, 200)
SPEAKERS = {
    "m": dict(f0=(100, 140), fixed=5000, search=(4000, 6000), vowels={
        "i": (301, 2154, 3000, 3600, 4500), "e": (443, 1947, 2650, 3550, 4500),
        "a": (687, 1283, 2500, 3500, 4500), "o": (462, 949, 2500, 3500, 4500),
        "u": (348, 1435, 2400, 3500, 4500)}),
    "f": dict(f0=(190, 260), fixed=5500, search=(4500, 6500), vowels={
        "i": (346, 2639, 3300, 4100, 4950), "e": (516, 2302, 3000, 4000, 4950),
        "a": (801, 1530, 2800, 3900, 4950), "o": (526, 1127, 2800, 3900, 4950),
        "u": (434, 1645, 2750, 3900, 4950)}),
}
_F = SPEAKERS["f"]
SPEAKERS["f12"] = dict(f0=(240, 320), fixed=5500, search=(4500, 7500),
                       vowels={v: tuple(1.2 * x for x in f) for v, f in _F["vowels"].items()})
# 点検に使う代表値（性別の平均）。f12 の話者にも、倍率を掛けない女声の値を使う
REFERENCE = {"m": SPEAKERS["m"]["vowels"], "f": _F["vowels"], "f12": _F["vowels"]}
N_TOKENS = 20
JITTER = 0.03        # F1〜F3 の例ごとの揺れ（相対値の標準偏差）
DUR = 0.2


def make_tokens(spk, vowel, rng, folder):
    """例を作り、(tokens, 正解の [例, 2]) を返す。"""
    cfg = SPEAKERS[spk]
    tokens, truth = [], []
    for k in range(N_TOKENS):
        freqs = np.array(cfg["vowels"][vowel], float)
        freqs[:3] *= 1 + JITTER * rng.standard_normal(3)
        f0 = rng.uniform(*cfg["f0"])
        wav = Path(folder) / f"{spk}_{vowel}_{k:02d}.wav"
        write_wav(wav, static_vowel(tuple(zip(freqs, BW)), f0=f0, dur=DUR))
        tokens.append((str(wav), 0.0, DUR))
        truth.append(freqs[:2])
    return tokens, np.array(truth)


def errors(values, truth):
    """例ごとの相対誤差（%）。[例, 2]。"""
    return 100 * (values - truth) / truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--step", type=int, default=10, help="上限の刻み（Hz）")
    ap.add_argument("--upper", type=int, default=None, help="探索範囲の上端を全員この値にする")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    score_rows, err_rows, choice_rows = [], [], []
    with tempfile.TemporaryDirectory() as d:
        for spk, cfg in SPEAKERS.items():
            ceilings = range(cfg["search"][0], (args.upper or cfg["search"][1]) + 1, args.step)
            results = {}
            for vowel in cfg["vowels"]:
                tokens, truth = make_tokens(spk, vowel, rng, d)
                res = choose_ceiling(tokens, ceilings, reference=REFERENCE[spk][vowel][:2])
                results[vowel] = (res, truth)
            grid = next(iter(results.values()))[0].ceilings
            total = sum(np.where(r.eligible, r.scores, np.inf) for r, _ in results.values())
            per_speaker = float(grid[int(np.argmin(total))])
            for vowel, (res, truth) in results.items():
                var_only = float(res.ceilings[int(np.argmin(res.scores))])
                picks = {"fixed": float(cfg["fixed"]), "var": var_only,
                         "var_ref": res.best, "speaker_ref": per_speaker}
                if spk != "m":
                    picks["male_default"] = 5000.0
                for rule, c in picks.items():
                    e = errors(res.values_at(c), truth)
                    for k in range(N_TOKENS):
                        err_rows.append(dict(speaker=spk, vowel=vowel, rule=rule, ceiling=c, token=k,
                                             err_f1_pct=round(e[k, 0], 3),
                                             err_f2_pct=round(e[k, 1], 3)))
                med = np.median(res.values_at(var_only), axis=0)
                choice_rows.append(dict(speaker=spk, vowel=vowel, var=var_only, var_ref=res.best,
                                        speaker_ref=per_speaker, var_f1=round(med[0]),
                                        var_f2=round(med[1])))
                for c, s_, nm, ok, v in zip(res.ceilings, res.scores, res.n_missing, res.eligible,
                                            res.values):
                    e = errors(v, truth)
                    score_rows.append(dict(speaker=spk, vowel=vowel, ceiling=int(c),
                                           score=f"{s_:.6g}", n_missing=int(nm), eligible=int(ok),
                                           n_gross=int((np.abs(e) > 20).any(axis=1).sum())))
    for name, rows in (("ceiling_scores", score_rows), ("ceiling_errors", err_rows),
                       ("ceiling_choices", choice_rows)):
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

    print("backends:", {k: v for k, v in available_backends().items() if k == "parselmouth"})
    for r in choice_rows:
        print(r)
    print("\nrule, speaker: 中央値|誤差|% (F1, F2) / 最大% (F1, F2) / 20% を超えた例")
    for spk in SPEAKERS:
        for rule in ("male_default", "fixed", "var", "var_ref", "speaker_ref"):
            e = np.array([[r["err_f1_pct"], r["err_f2_pct"]] for r in err_rows
                          if r["speaker"] == spk and r["rule"] == rule])
            if not e.size:
                continue
            a = np.abs(e)
            print(spk, rule, "median", np.round(np.median(a, axis=0), 2),
                  "max", np.round(a.max(axis=0), 1),
                  "gross", int((a > 20).any(axis=1).sum()), "/", len(a))


if __name__ == "__main__":
    main()
