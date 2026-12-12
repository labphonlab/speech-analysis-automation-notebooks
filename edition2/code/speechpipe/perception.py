"""対面の知覚実験の、画面と音に触れない部分（第16章）: 試行表、反応表の読み込みと点検、同定率。

方針:
- 刺激リスト（第15章の `write_stimulus_list`）を入力にし、実験のソフトに渡す試行表を作る。
  試行の順序は乱数の種で決める。種を渡さない呼び出しは例外にする。
- 反応の表は書き換えない。点検は旗と集計を返すだけである。欠けた反応は行を消さずに残す。
- 反応時間は、呈示の時刻を基準にした値に直してから使う。基準の取り方（画面の書き換えか、
  実測した音の立ち上がりか）を列として残す。
- PsychoPy を import しない。この部分だけは測定の環境の python でも動く。
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# 第15章が書く刺激リストの列
STIM_COLUMNS = ("stimulus_id", "sound_file", "continuum", "step", "n_steps",
                "level_value", "level_unit", "measured_value", "duration_s", "onset_s", "fs")

# 実験のソフトに渡す試行表の列
TRIAL_COLUMNS = ("trial_index", "block", "stimulus_id", "sound_file", "continuum", "step",
                 "n_steps", "level_value", "measured_value", "duration_s", "key_left",
                 "key_right", "label_left", "label_right")


# ---------------------------------------------------------------- 刺激リスト

def read_stimulus_list(path) -> list[dict]:
    """第15章の刺激リストを読む。列が足りないか、行が無ければ例外にする。"""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: 刺激が1つも無い")
    missing = [c for c in STIM_COLUMNS if c not in rows[0]]
    if missing:
        raise ValueError(f"{path}: 列が足りない（{', '.join(missing)}）")
    out = []
    for r in rows:
        out.append({**r, "step": int(r["step"]), "n_steps": int(r["n_steps"]),
                    "level_value": float(r["level_value"]),
                    "measured_value": float(r["measured_value"]),
                    "duration_s": float(r["duration_s"]), "fs": int(r["fs"])})
    folder = path.parent
    bad = [r["stimulus_id"] for r in out if not (folder / r["sound_file"]).exists()]
    if bad:
        raise FileNotFoundError(f"音のファイルが無い: {', '.join(bad[:6])}（{len(bad)} 件）")
    return out


# ---------------------------------------------------------------- 試行表

@dataclass
class Assignment:
    """反応のキーと、画面に出す札の割り当て。"""

    keys: tuple[str, str] = ("f", "j")
    labels: tuple[str, str] = ("1", "2")
    swap: bool = False                      # True で左右を入れ替える

    def as_row(self) -> dict:
        k, lab = self.keys, self.labels
        if self.swap:
            k, lab = k[::-1], lab[::-1]
        return {"key_left": k[0], "key_right": k[1],
                "label_left": lab[0], "label_right": lab[1]}


@dataclass
class TrialPlan:
    rows: list[dict]
    seed: int
    n_blocks: int
    settings: dict = field(default_factory=dict)


def build_trials(stimuli: list[dict], *, reps: int, seed: int, n_blocks: int = 1,
                 assignment: Assignment | None = None,
                 max_run: int | None = 1) -> TrialPlan:
    """刺激リストから試行表を作る。

    reps は刺激1つあたりの繰り返し数。block ごとに全刺激を reps//n_blocks 回ずつ置く。
    max_run は、同じ刺激が連続して並ぶ数の上限。None で制限しない。
    """
    if reps < 1 or n_blocks < 1:
        raise ValueError("reps と n_blocks は 1 以上にする")
    if reps % n_blocks:
        raise ValueError(f"reps={reps} は n_blocks={n_blocks} で割り切れない")
    assignment = assignment or Assignment()
    per_block = reps // n_blocks
    rng = np.random.default_rng(seed)
    rows, index = [], 0
    for b in range(n_blocks):
        order = _shuffle_with_limit([s["stimulus_id"] for s in stimuli] * per_block,
                                    rng, max_run)
        by_id = {s["stimulus_id"]: s for s in stimuli}
        for sid in order:
            s = by_id[sid]
            index += 1
            rows.append({"trial_index": index, "block": b + 1,
                         "stimulus_id": sid, "sound_file": s["sound_file"],
                         "continuum": s["continuum"], "step": s["step"],
                         "n_steps": s["n_steps"], "level_value": s["level_value"],
                         "measured_value": s["measured_value"],
                         "duration_s": s["duration_s"], **assignment.as_row()})
    return TrialPlan(rows, seed, n_blocks,
                     {"reps": reps, "max_run": max_run, "n_stimuli": len(stimuli),
                      "keys": list(assignment.keys), "swap": assignment.swap})


def _shuffle_with_limit(items: list[str], rng, max_run: int | None) -> list[str]:
    """同じ値が max_run を超えて連続しない並びを返す。作れなければ例外にする。

    並べ替えてから違反を探す方式は、刺激の種類が少なく繰り返しが多い設計（7種×60回など）
    では現実的な回数で成功しない。ここでは、残りの数が多い値を優先しながら、置ける値の
    中から残りの数に比例した確率で選ぶ。種を決めれば並びは決まるが、**すべての並びが
    同じ確率で出るわけではない**。等確率が要る設計では max_run=None にして、
    順序の偏りを別に点検する。
    """
    if max_run is None:
        out = list(items)
        rng.shuffle(out)
        return out
    if max_run < 1:
        raise ValueError("max_run は 1 以上にする")
    from collections import Counter

    total = len(items)
    for _ in range(40):
        left = Counter(items)
        out: list[str] = []
        stuck = False
        while len(out) < total:
            tail = out[-max_run:]
            blocked = tail[0] if len(tail) == max_run and len(set(tail)) == 1 else None
            allowed = [(v, n) for v, n in left.items() if n > 0 and v != blocked]
            if not allowed:
                stuck = True
                break
            # 残りの数が多い値を優先する。同じ数なら、残りの数に比例した確率で選ぶ
            top = max(n for _, n in allowed)
            pick = [v for v, n in allowed if n == top]
            chosen = pick[int(rng.integers(len(pick)))]
            out.append(chosen)
            left[chosen] -= 1
        if not stuck:
            return out
    raise RuntimeError(f"max_run={max_run} の並びが作れない（刺激の種類に対して繰り返しが多い）")


def write_trial_list(path, plan: TrialPlan) -> int:
    """実験のソフトが読む条件ファイルを書く。列はコメント無しの CSV にする。

    種と設定は、同じ名前の `.json` に別に書く。条件ファイルにコメント行を足すと、
    PsychoPy の `importConditions` が列名として読んでしまう。
    """
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TRIAL_COLUMNS)
        w.writeheader()
        w.writerows(plan.rows)
    path.with_suffix(".json").write_text(
        json.dumps({"seed": plan.seed, "n_blocks": plan.n_blocks,
                    "n_trials": len(plan.rows), **plan.settings},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return len(plan.rows)


# ---------------------------------------------------------------- 反応の表

def read_responses(path, *, key_col: str = "resp.keys", rt_col: str = "resp.rt") -> pd.DataFrame:
    """PsychoPy が書いた横長の CSV を読み、反応の列を `key` と `rt_s` に写す。

    押されなかった試行は、PsychoPy が `None` という文字列を書く。これを NaN にする。
    行は消さない。
    """
    df = pd.read_csv(path)
    for c in (key_col, rt_col):
        if c not in df.columns:
            raise ValueError(f"{path}: 列 {c} が無い")
    key = df[key_col].astype("object").where(~df[key_col].isna(), None)
    key = key.map(lambda v: None if v in (None, "None", "none", "") else str(v))
    out = df.copy()
    out["key"] = key
    out["rt_s"] = pd.to_numeric(df[rt_col], errors="coerce")
    out.loc[out["key"].isna(), "rt_s"] = np.nan
    return out


def shift_rt(df: pd.DataFrame, *, onset_offset_ms: float, basis: str) -> pd.DataFrame:
    """反応時間の基準を、音の立ち上がりに移す。

    onset_offset_ms は、反応時間の 0 から音が実際に出るまでの時間（ms）。
    basis はその値の出どころを表す語で、そのまま列に残す。
      measured_loopback … 折り返しの録音で実測した
      reported_latency  … 音の engine が報告した予測値
      unknown           … 測っていない（この場合 onset_offset_ms は 0 にする）
    """
    if basis == "unknown" and onset_offset_ms != 0.0:
        raise ValueError("basis='unknown' のときは onset_offset_ms を 0 にする")
    out = df.copy()
    out["rt_from_onset_s"] = out["rt_s"] - onset_offset_ms / 1000.0
    out["rt_basis"] = basis
    out["rt_onset_offset_ms"] = onset_offset_ms
    return out


# ---------------------------------------------------------------- 点検

def check_responses(df: pd.DataFrame, plan: TrialPlan, *,
                    allowed: tuple[str, ...] = ("f", "j"),
                    rt_min_s: float = 0.15, rt_max_s: float = 3.0) -> list[dict]:
    """反応の表を点検して、見つかったことを並べて返す。空のリストなら問題なし。

    レベルは "error"（分析に進めない）と "warn"（見て判断する）の2つ。
    """
    issues: list[dict] = []

    def add(level, code, message, **extra):
        issues.append({"level": level, "code": code, "message": message, **extra})

    if len(df) != len(plan.rows):
        add("error", "n_trials", f"試行の数が合わない（表 {len(df)}、計画 {len(plan.rows)}）")
    if "stimulus_id" in df.columns:
        want = sorted(r["stimulus_id"] for r in plan.rows)
        got = sorted(str(v) for v in df["stimulus_id"].dropna())
        if want != got:
            add("error", "stimulus_set", "提示された刺激の組が計画と違う")
    bad = sorted({k for k in df["key"].dropna().unique() if k not in allowed})
    if bad:
        add("error", "key", f"許していないキーがある（{', '.join(bad)}）")
    n_none = int(df["key"].isna().sum())
    if n_none:
        add("warn", "no_response", f"反応の無い試行が {n_none} 件", n=n_none)
    fast = int((df["rt_s"] < rt_min_s).sum())
    if fast:
        add("warn", "rt_fast", f"反応時間が {rt_min_s} 秒未満の試行が {fast} 件", n=fast)
    slow = int((df["rt_s"] > rt_max_s).sum())
    if slow:
        add("warn", "rt_slow", f"反応時間が {rt_max_s} 秒を超える試行が {slow} 件", n=slow)
    if df["key"].notna().any():
        share = df["key"].value_counts(normalize=True)
        top = share.idxmax()
        if share.max() > 0.95:
            add("warn", "one_key", f"反応の {share.max():.0%} が {top} に偏っている")
    if "rt_basis" in df.columns and set(df["rt_basis"].dropna()) == {"unknown"}:
        add("warn", "rt_basis", "呈示の遅れを測っていない。反応時間は画面の基準のままである")
    return issues


def identification(df: pd.DataFrame, *, response: str = "key", target: str | None = None,
                   by: str = "step") -> pd.DataFrame:
    """段ごとの、反応の数と target を選んだ割合。反応の無い試行は n_missing に数える。

    target を省くと、反応の値のうち辞書順で後のものを 1 と数える。
    """
    if target is None:
        vals = sorted(df[response].dropna().unique())
        if len(vals) != 2:
            raise ValueError(f"反応が2種類ではない（{vals}）。target を指定する")
        target = vals[-1]
    g = df.groupby(by, observed=True)
    out = g.agg(n=(response, "size"), n_response=(response, "count"))
    out["n_missing"] = out["n"] - out["n_response"]
    out["n_target"] = g[response].apply(lambda s: int((s == target).sum()))
    out["p_target"] = out["n_target"] / out["n_response"].replace(0, np.nan)
    out["target"] = target
    return out.reset_index()


def crossover(table: pd.DataFrame, *, x: str = "step", y: str = "p_target",
              level: float = 0.5) -> float:
    """同定率が level を横切る位置を、隣り合う2段の直線で求める。

    単調でない場合も、最初に横切る位置を返す。横切らなければ NaN を返す。
    """
    t = table.dropna(subset=[y]).sort_values(x)
    xs, ys = t[x].to_numpy(dtype=float), t[y].to_numpy(dtype=float)
    for i in range(len(xs) - 1):
        lo, hi = ys[i], ys[i + 1]
        if (lo - level) * (hi - level) <= 0 and lo != hi:
            return float(xs[i] + (level - lo) / (hi - lo) * (xs[i + 1] - xs[i]))
    return float("nan")
