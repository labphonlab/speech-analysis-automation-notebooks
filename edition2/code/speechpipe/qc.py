"""測定結果の品質管理（第12章）: 欠測の記録と集計、値を点検する旗、人の判断の記録、抜き取り、一致度。

方針:
- 欠測は NaN で持ち、判定は np.isnan（表では isna）だけで行う。0 や -1 で埋めない。
- 点検の関数は値を書き換えず、行も消さない。旗の列を足すだけである。
- 人の判断は値と別の表に書き、理由の無い判断は受け付けない。元の値は残す。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- 欠測

def measure_status(n_frames: int, n_valid: int, min_valid: float = 0.0) -> str:
    """区間のフレーム数と値のあるフレーム数から、状態の語を返す。

    "ok" 以外は、代表値を NaN にする理由である。
      no_frames  … 区間にフレームが1つも無い
      no_value   … フレームはあるが、値のあるフレームが無い
      low_valid  … 値のあるフレームの割合が min_valid に満たない
    """
    if n_frames == 0:
        return "no_frames"
    if n_valid == 0:
        return "no_value"
    if n_valid / n_frames < min_valid:
        return "low_valid"
    return "ok"


def missing_summary(df: pd.DataFrame, value: str, by, status: str | None = None) -> pd.DataFrame:
    """組ごとの、対象の数・欠測の数・欠測の割合。status を渡すと理由ごとの数も付ける。

    行が欠けていないこと（測れなかった例も1行あること）が前提である。
    """
    g = df.assign(_missing=df[value].isna()).groupby(by, observed=True)
    out = g["_missing"].agg(n="size", n_missing="sum")
    out["rate"] = out["n_missing"] / out["n"]
    if status is not None:
        miss = df[df[value].isna()]
        if len(miss):
            reasons = pd.crosstab([miss[c] for c in _as_list(by)], miss[status])
            out = out.join(reasons)
            out[list(reasons.columns)] = out[list(reasons.columns)].fillna(0).astype(int)
    return out


def _as_list(by) -> list:
    return [by] if isinstance(by, str) else list(by)


# ---------------------------------------------------------------- 時系列（無声をまたがない）

def voiced_runs(values) -> list[slice]:
    """NaN でない値が連続する区間を、slice の並びで返す。"""
    ok = ~np.isnan(np.asarray(values, float))
    edges = np.diff(np.concatenate([[False], ok, [False]]).astype(int))
    return [slice(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def smooth_runs(values, window: int = 5) -> np.ndarray:
    """連続区間の中だけで移動平均をとる。NaN の位置は NaN のまま。

    区間の端では、区間の中にあるフレームだけで平均する（窓が短くなる）。
    window は奇数。
    """
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd number")
    v = np.asarray(values, float)
    out = np.full(v.shape, np.nan)
    h = window // 2
    for run in voiced_runs(v):
        seg = v[run]
        out[run] = [seg[max(0, i - h):i + h + 1].mean() for i in range(seg.size)]
    return out


def f0_jumps(f0, semitones: float = 6.0) -> np.ndarray:
    """同じ有声区間の中で、直前のフレームから semitones 半音を超えて動いたフレームの番号。

    無声区間をまたぐ比較はしない。旗であって、誤りの判定ではない。
    """
    f0 = np.asarray(f0, float)
    hits = []
    for run in voiced_runs(f0):
        step = 12 * np.abs(np.diff(np.log2(f0[run])))
        hits += list(np.flatnonzero(step > semitones) + run.start + 1)
    return np.array(hits, int)


# ---------------------------------------------------------------- 外れ値の旗

def robust_z(values, min_n: int = 5) -> np.ndarray:
    """中央値と MAD による得点 0.6745 × (x − 中央値) / MAD。

    NaN は NaN のまま返す。値が min_n 個に満たないか MAD が 0 のときは、
    判定できないので全部 NaN にする。
    """
    v = np.asarray(values, float)
    out = np.full(v.shape, np.nan)
    ok = ~np.isnan(v)
    if ok.sum() < min_n:
        return out
    med = np.median(v[ok])
    mad = np.median(np.abs(v[ok] - med))
    if mad == 0:
        return out
    out[ok] = 0.6745 * (v[ok] - med) / mad
    return out


def flag_outliers(df: pd.DataFrame, columns, by=("speaker", "vowel"), threshold: float = 3.5,
                  min_n: int = 5, log: bool = True) -> pd.DataFrame:
    """組ごとに得点を出し、列 <名前>_z と <名前>_check を足した表を返す。

    <名前>_check は "flag"（|z| が threshold を超えた）、"pass"、
    "missing"（値が無い）、"not_checked"（組の値が少ないなどで判定できない）。
    log=True は対数にしてから計算する（周波数は比で比べる）。値は書き換えない。
    """
    out = df.copy()
    keys = _as_list(by)
    for col in _as_list(columns):
        x = np.log(out[col]) if log else out[col].astype(float)
        z = x.groupby([out[k] for k in keys]).transform(lambda s: robust_z(s.to_numpy(), min_n))
        check = np.where(np.abs(z) > threshold, "flag", "pass")
        check = np.where(z.isna(), "not_checked", check)
        out[f"{col}_z"] = z
        out[f"{col}_check"] = np.where(out[col].isna(), "missing", check)
    return out


# ---------------------------------------------------------------- 人の判断

ACTIONS = ("keep", "correct", "exclude")


def apply_decisions(df: pd.DataFrame, decisions: pd.DataFrame, columns, key: str = "token") -> pd.DataFrame:
    """判断の表を測定表に重ねる。元の列は変えず、<名前>_final と use の列を足す。

    decisions の列: key, action（keep・correct・exclude）, reason, reviewer。
    correct の行は、直す列の名前を column に、直した値を new_value に書く。
    理由か確認者が空の行、表に無い key、知らない action は誤りにする。
    """
    out = df.copy()
    for col in _as_list(columns):
        out[f"{col}_final"] = out[col]
    out["use"] = True
    out["decision"] = ""
    index = {k: i for i, k in zip(out.index, out[key])}
    if len(index) != len(out):
        raise ValueError(f"{key!r} is not unique in the measurement table")
    for d in decisions.to_dict("records"):
        if d[key] not in index:
            raise ValueError(f"unknown {key}: {d[key]!r}")
        if d["action"] not in ACTIONS:
            raise ValueError(f"unknown action: {d['action']!r}")
        for field in ("reason", "reviewer"):
            if pd.isna(d[field]) or not str(d[field]).strip():
                raise ValueError(f"{d[key]!r}: {field} is empty")
        i = index[d[key]]
        if d["action"] == "exclude":
            out.loc[i, "use"] = False
        elif d["action"] == "correct":
            if d["column"] not in _as_list(columns):
                raise ValueError(f"{d[key]!r}: column {d['column']!r} cannot be corrected")
            out.loc[i, f"{d['column']}_final"] = float(d["new_value"])
        out.loc[i, "decision"] = f"{d['action']}: {d['reason']} ({d['reviewer']})"
    return out


# ---------------------------------------------------------------- 抜き取り

def sample_for_review(df: pd.DataFrame, by=("speaker", "vowel"), n: int = 3, seed: int = 1,
                      show=("token", "file", "speaker", "vowel")) -> pd.DataFrame:
    """組ごとに n 例（組が n より小さければ全部）を無作為に抜き、順序を混ぜて返す。

    返す表は show の列だけを持つ。自動の測定値は入れない（読む人に見せないため）。
    """
    rng = np.random.default_rng(seed)
    picked = []
    for _, cell in df.groupby(_as_list(by), observed=True):
        k = min(n, len(cell))
        picked += list(rng.choice(cell.index.to_numpy(), size=k, replace=False))
    order = rng.permutation(picked)
    return df.loc[order, list(show)].reset_index(drop=True)


def weighted_rate(df: pd.DataFrame, sample: pd.DataFrame, is_error, by=("speaker", "vowel"),
                  key: str = "token") -> float:
    """層別に抜いた例の誤りから、全体の誤りの割合を推定する（組の大きさで重みを付ける）。

    is_error は sample の行と同じ順の真偽の配列。抜かれていない組があれば誤りにする。
    """
    keys = _as_list(by)
    size = df.groupby(keys, observed=True)[key].size()
    s = df.set_index(key).loc[sample[key], keys].assign(err=np.asarray(is_error, bool))
    rate = s.groupby(keys, observed=True)["err"].mean()
    if len(rate) != len(size):
        raise ValueError("every cell needs at least one sampled token")
    return float((rate.reindex(size.index) * size).sum() / size.sum())


def review_cells(df: pd.DataFrame, sample: pd.DataFrame, is_error, by=("speaker", "vowel"),
                 key: str = "token") -> pd.DataFrame:
    """層（組）ごとの、全体の件数 N・抜いた件数 n・誤り・誤りの割合・全体推定での重みを表にする。

    is_error は sample の行と同じ順の真偽の配列。重みは N_h / N で、weighted_rate と同じ。
    標本の単位（1行 = 1例）と分母（N、n）を、報告にそのまま載せられる。
    """
    keys = _as_list(by)
    size = df.groupby(keys, observed=True)[key].size().rename("N")
    s = df.set_index(key).loc[sample[key], keys].assign(err=np.asarray(is_error, bool))
    g = s.groupby(keys, observed=True)["err"].agg(n="size", errors="sum")
    out = size.to_frame().join(g).fillna({"n": 0, "errors": 0}).astype({"n": int, "errors": int})
    out["rate"] = out.errors / out.n.where(out.n > 0)
    out["weight"] = out.N / out.N.sum()
    return out.reset_index()


def zero_error_upper_bound(cell_sizes, n_per_cell, conf: float = 0.95) -> float:
    """層別に抜いた例に誤りが1つも無かったとき、全体の誤りの割合の上側 conf 限界。

    層 h の誤りの割合を p_h、重みを W_h = N_h / N とする。誤り0件の確率を
    Π (1 − p_h)^{n_h}（復元抽出で近似）と置き、これが 1 − conf 以上になる p_h のうち、
    全体の割合 Σ W_h p_h が最大になるものを返す。層の大きさと抜いた数が層ごとに違うとき、
    単純無作為の 1 − (1 − conf)^{1/n} とは一致しない。層の中の例は独立と仮定する。
    """
    N = np.asarray(cell_sizes, float)
    n = np.broadcast_to(np.asarray(n_per_cell, float), N.shape).astype(float)
    if np.any(N <= 0) or np.any(n < 0) or not 0 < conf < 1:
        raise ValueError("cell sizes must be positive, n non-negative, and 0 < conf < 1")
    w = N / N.sum()
    target = -np.log(1 - conf)            # Σ n_h · (−log(1 − p_h)) = target

    def cost(lam):                        # 1 − p_h = lam · n_h / w_h を [0, 1] に収める
        one_minus_p = np.where(n > 0, np.minimum(1.0, lam * n / w), 0.0)
        p = 1 - one_minus_p
        return float((n * -np.log(np.where(one_minus_p > 0, one_minus_p, 1e-300))).sum()), p

    unsampled = n == 0                    # 1 例も抜かなかった層は、全部が誤りでもよい
    lo, hi = 1e-300, 1e3
    for _ in range(200):                  # cost は lam について単調に減る
        mid = np.sqrt(lo * hi)
        c, _ = cost(mid)
        lo, hi = (mid, hi) if c > target else (lo, mid)
    _, p = cost(np.sqrt(lo * hi))
    p = np.where(unsampled, 1.0, p)
    return float((w * p).sum())


# ---------------------------------------------------------------- 一致度

def paired(left: pd.DataFrame, right: pd.DataFrame, key="token") -> tuple[pd.DataFrame, pd.DataFrame]:
    """2つの表を、行の位置ではなくキーで1対1に対応させる。両方を key の索引にし、同じ順にして返す。

    キーが表の中で重複している、または片方にしか無い例があるときは、黙って合わせず
    ValueError にする。順序の違いは吸収する（left の順に並べ直す）。
    key は列名、または列名のリスト（音源ID・区間ID・測定項目など）。
    """
    keys = _as_list(key)
    for name, t in (("left", left), ("right", right)):
        if t.duplicated(keys).any():
            n = int(t.duplicated(keys, keep=False).sum())
            raise ValueError(f"{name} has {n} rows with duplicated {keys}")
    l, r = left.set_index(keys), right.set_index(keys)
    only_l, only_r = l.index.difference(r.index), r.index.difference(l.index)
    if len(only_l) or len(only_r):
        raise ValueError(f"keys differ: {len(only_l)} only in left (e.g. {list(only_l[:3])}), "
                         f"{len(only_r)} only in right (e.g. {list(only_r[:3])})")
    return l, r.loc[l.index]


def agreement(a, b, unit: str = "raw", gross: float | None = None) -> dict:
    """同じ例を2通りに測った値 a、b の一致度。差は b − a。

    unit="semitone" なら差を半音（12·log2(b/a)）にする。値の有無の一致（both・only_a・
    only_b・neither）と、両方に値がある例の差を分けて返す。gross を渡すと、
    |差| がそれを超える例の数 n_gross も数える。
    loa_low と loa_high は Bland–Altman の一致の限界（平均 ± 1.96 SD）。
    """
    if isinstance(a, pd.Series) and isinstance(b, pd.Series) and not a.index.equals(b.index):
        raise ValueError("a and b are indexed by different keys; align them with paired() first")
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same length")
    na, nb = np.isnan(a), np.isnan(b)
    both = ~na & ~nb
    out = {"n": int(a.size), "both": int(both.sum()), "only_a": int((~na & nb).sum()),
           "only_b": int((na & ~nb).sum()), "neither": int((na & nb).sum())}
    if unit == "semitone":
        d = 12 * np.log2(b[both] / a[both])
    elif unit == "raw":
        d = b[both] - a[both]
    else:
        raise ValueError("unit must be 'raw' or 'semitone'")
    nan = float("nan")
    sd = float(np.std(d, ddof=1)) if d.size > 1 else nan
    mean = float(np.mean(d)) if d.size else nan
    out |= {"mean_diff": mean,
            "median_abs": float(np.median(np.abs(d))) if d.size else nan,
            "p95_abs": float(np.percentile(np.abs(d), 95)) if d.size else nan,
            "max_abs": float(np.max(np.abs(d))) if d.size else nan,
            "loa_low": mean - 1.96 * sd, "loa_high": mean + 1.96 * sd}
    if gross is not None:
        out["n_gross"] = int((np.abs(d) > gross).sum())
    return out
