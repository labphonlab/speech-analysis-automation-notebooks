"""シミュレーション参加者で、QUEST の組み込み方を確かめる。

  python3 code/experiments/adapt_simulate.py            # 条件ごとに 500 人
  python3 code/experiments/adapt_simulate.py --n 50     # 手早く動作だけ見る

誤差は log10（半音）の単位で、推定値から正解の閾値を引いた値。
偏り・SD は参加者500人の誤差の平均と標準偏差（推定の反復間のばらつき）、事後SD は QUEST が
各参加者について報告した SD の平均、被覆は「推定 ± 1.96 × 事後SD」が正解を含んだ人の割合。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.adaptive import Quest, run_session  # noqa: E402

LEVELS = np.log10(np.geomspace(0.05, 4.0, 16))     # 事前生成する段（半音の log10）
GUESS, GUESS_SD = np.log10(1.0), 0.5               # 事前分布: 1 半音、SD 0.5


def one_session() -> None:
    quest = Quest(GUESS, GUESS_SD)
    trials = run_session(quest, 40, np.random.default_rng(3),
                         true_threshold=np.log10(0.5), levels=LEVELS)
    print("試行  提示（半音）  正誤  推定（半音）  事後SD")
    for t in trials[:6] + trials[-2:]:
        print(f"{t['trial']:3d} {10 ** t['x']:10.3f} {t['correct']:7d} "
              f"{10 ** t['estimate']:11.3f} {t['sd']:9.3f}")


def many(true_st, n_trials, n_people, *, levels=LEVELS, record_presented=True,
         true_model=None, seed=0) -> dict:
    """n_people 人分まわして、推定の偏りとばらつきをまとめる。"""
    rng = np.random.default_rng(seed)
    true = np.log10(true_st)
    err, post_sd, at_edge, covered = [], [], [], []
    for _ in range(n_people):
        quest = Quest(GUESS, GUESS_SD)
        trials = run_session(quest, n_trials, rng, true_threshold=true, levels=levels,
                             record_presented=record_presented, true_model=true_model)
        err.append(quest.mean() - true)
        post_sd.append(quest.sd())
        covered.append(abs(quest.mean() - true) <= 1.96 * quest.sd())   # 事後SDの±1.96倍の区間が正解を含むか
        at_edge.append(np.mean([t["level"] in (0, len(levels) - 1) for t in trials]))
    return {"bias": np.mean(err), "sd": np.std(err), "post_sd": np.mean(post_sd),
            "edge": np.mean(at_edge), "cover": np.mean(covered)}


def line(label: str, r: dict) -> None:
    print(f"{label:24s} 偏り {r['bias']:+.3f}  反復間SD {r['sd']:.3f}  "
          f"事後SD {r['post_sd']:.3f}  正解値の被覆 {r['cover']:.0%}  端の段 {r['edge']:.0%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    n = ap.parse_args().n

    print("== 1人分")
    one_session()
    print("\n== 正解の閾値と試行数")
    for true_st in (0.2, 0.5, 2.0):
        for n_trials in (20, 40, 80, 160):
            line(f"閾値 {true_st} 半音 {n_trials} 試行", many(true_st, n_trials, n))
    print("\n== 段の数と、丸めた後の強さを伝えるか（閾値 0.25 半音、40 試行）")
    sets = {"16段": LEVELS, "6段": LEVELS[::3], "3段": np.log10([0.1, 0.4, 1.6])}
    for name, levels in sets.items():
        for told in (True, False):
            line(f"{name} {'伝える' if told else '伝えない'}",
                 many(0.25, 40, n, levels=levels, record_presented=told))
    print("\n== 参加者が仮定と違うとき（閾値 0.5 半音、40 試行）")
    for name, model in (("仮定どおり", None), ("傾き beta=2", {"beta": 2.0}),
                        ("傾き beta=5", {"beta": 5.0}), ("当て推量 delta=0.1", {"delta": 0.1})):
        line(name, many(0.5, 40, n, true_model=model))
    print("\n== 閾値が段の範囲の外（40 試行）")
    for true_st in (0.02, 6.0):
        line(f"閾値 {true_st} 半音", many(true_st, 40, n))


if __name__ == "__main__":
    main()
