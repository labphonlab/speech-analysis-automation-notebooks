"""既知の VOT を持つ合成音で、VOT の計算と点の置き方を確かめる（第8章）。

使い方: python3 experiments/timing_vot.py --out results/
        python3 experiments/timing_vot.py --out results/ --keep 実習用のフォルダ

1. 正解の位置に点を置いた TextGrid から、vot_table が既知の値を返すか。
2. 第1版の書き方（隣り合う区間の境界の差）が何を返すか。
3. 音声から点の候補を出すと、雑音の量でどれだけずれるか。
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import numpy as np
import parselmouth

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.synth import FS, Signal, stop_vowel, write_wav                  # noqa: E402
from speechpipe.textgrid import (Interval, Point, TextGrid, Tier,              # noqa: E402
                                 read_textgrid, write_textgrid)
from speechpipe.vot import find_release, find_voicing_onset, vot_ms, vot_table  # noqa: E402

VOTS = [60, -40, 0, 95, -90, 15]          # 並び順を混ぜてある
SNRS = [None, 40, 30, 20, 15]             # None は雑音を足さない


def build(vots=VOTS, snr_db=None, seed=0):
    """VOT の違うトークンを1つの波形に並べる。戻り値は (Signal, 正解の TextGrid)。"""
    rng = np.random.default_rng(100 + seed)
    parts, tokens, points, segments, pos = [], [], [], [], 0.0
    for i, v in enumerate(vots, 1):
        sig, truth = stop_vowel(v, seed=seed)
        x = sig.samples
        if snr_db is not None:                       # 雑音は母音の平均パワーを基準にする
            vowel = ~np.isnan(sig.f0_true)
            vowel[:int((truth["release"] + 0.025) * FS)] = False
            p = np.mean(x[vowel] ** 2)
            x = x + rng.standard_normal(x.size) * np.sqrt(p / 10 ** (snr_db / 10))
        parts.append(x)
        end = pos + x.size / FS
        rel, von = pos + truth["release"], pos + truth["voicing"]
        tokens.append(Interval(pos, end, f"tok{i}"))
        points += [Point(rel, "rel"), Point(von, "von")]
        segments += [Interval(pos, rel, "closure"), Interval(rel, end, "vowel")]
        pos = end
    x = np.concatenate(parts)
    x = x / max(1.0, np.max(np.abs(x)))
    tg = TextGrid(0.0, pos, [
        Tier("tokens", "IntervalTier", 0.0, pos, tokens),
        Tier("landmarks", "TextTier", 0.0, pos, sorted(points, key=lambda p: p.time)),
        Tier("segments", "IntervalTier", 0.0, pos, segments)])
    return Signal(x, FS, np.full(x.size, np.nan), {"kind": "vot_demo", "snr_db": snr_db}), tg


def first_edition_vot(tg):
    """第1版の書き方: 1つ目の区間の終わりと、2つ目の区間の始まりの差。"""
    seg = tg.tier("segments").items
    return [(seg[k + 1].xmin - seg[k].xmax) * 1000 for k in range(0, len(seg), 2)]


def candidates(wav, tg):
    """各トークンで、破裂と声帯振動開始の候補を出す。戻り値は (破裂, 声帯振動開始) の列。"""
    snd = parselmouth.Sound(str(wav))
    out = []
    for iv in tg.tier("tokens").items:
        rel = find_release(snd.values[0], snd.sampling_frequency, iv.xmin, iv.xmax)
        von = find_voicing_onset(snd, iv.xmin, iv.xmax)
        out.append((rel, von))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--keep", help="音声と TextGrid を残すフォルダ（実習用）")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(args.keep) if args.keep else Path(tmp)
        d.mkdir(parents=True, exist_ok=True)

        sig, tg = build()
        write_wav(d / "vot_demo.wav", sig)
        write_textgrid(d / "vot_truth.TextGrid", tg)
        empty = Tier("landmarks", "TextTier", 0.0, tg.xmax, [])     # 実習用: 点は読者が置く
        write_textgrid(d / "vot_practice.TextGrid", TextGrid(0.0, tg.xmax, [tg.tier("tokens"), empty]))

        tg2 = read_textgrid(d / "vot_truth.TextGrid")
        rows, excluded = vot_table(tg2)
        print("1) 正解の位置に点を置いた TextGrid から")
        print("token  正解  vot_table  第1版の書き方")
        for v, r, old in zip(VOTS, rows, first_edition_vot(tg2)):
            print(f"{r['token']}  {v:5d}  {r['vot_ms']:8.1f}  {old:8.1f}")
        print("除外", len(excluded))

        print("\n2) 音声から出した候補（雑音を足していない音）")
        print("token  正解  破裂の差  声帯の差   VOT  （ms）")
        truth = tg.tier("landmarks").items
        rel_t = [p.time for p in truth if p.mark == "rel"]
        von_t = [p.time for p in truth if p.mark == "von"]
        for i, (rel, von) in enumerate(candidates(d / "vot_demo.wav", tg)):
            print(f"tok{i + 1}  {VOTS[i]:5d}  {(rel - rel_t[i]) * 1000:8.1f}  "
                  f"{(von - von_t[i]) * 1000:8.1f}  {vot_ms(rel, von):6.1f}")

        print("\n3) 雑音を足したときの VOT の候補（3つの乱数の中央値, ms）")
        order = sorted(range(len(VOTS)), key=lambda i: VOTS[i])
        print("SNR(dB) " + " ".join(f"{VOTS[i]:7d}" for i in order))
        records = []
        for snr in SNRS:
            est = []
            for seed in (0, 1, 2):
                s, g = build(snr_db=snr, seed=seed)
                write_wav(Path(tmp) / "n.wav", s)
                c = [vot_ms(r, v) for r, v in candidates(Path(tmp) / "n.wav", g)]
                est.append(c)
                for i, val in enumerate(c):
                    records.append({"snr_db": "none" if snr is None else snr, "seed": seed,
                                    "true_ms": VOTS[i], "est_ms": f"{val:.2f}"})
            med = np.median(np.array(est), axis=0)
            name = "なし" if snr is None else str(snr)
            print(f"{name:7s} " + " ".join(f"{med[i]:7.1f}" for i in order))
    with open(out / "timing_vot_noise.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["snr_db", "seed", "true_ms", "est_ms"])
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
