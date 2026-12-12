"""区間の注記を使う処理: 整合性の検査、区間ごとの要約、2人の注記の比較（第9章）。

- check_textgrid / check_alignment … 重なり・隙間・空ラベル・想定外のラベルなどを列挙する。直さない。
- summarize_interval / interval_table … 時系列の測定値を区間ごとに1つの値にまとめる。
  欠損は NaN。値と一緒に、区間内のフレーム数と値のあるフレームの割合を返す（必須修正 M11）。
- compare_boundaries / compare_points … 2人（または自動と人）の境界の時刻の差を出す。
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from .textgrid import TextGrid, Tier

# ---------------------------------------------------------------- 整合性の検査


@dataclass(frozen=True)
class TierSpec:
    """1つの層に期待すること。"""
    name: str
    kind: str = "IntervalTier"
    labels: frozenset | set | None = None   # 使ってよいラベル。None なら問わない
    allow_empty: bool = True                # 空のラベルを許すか


@dataclass(frozen=True)
class Issue:
    code: str                    # 問題の種類（下の check_textgrid の説明を参照）
    tier: str
    time: float | None           # 問題の場所（秒）。層全体の問題なら None
    detail: str

    def __str__(self) -> str:
        where = "-" if self.time is None else f"{self.time:.3f}"
        return f"{self.code:<12} {self.tier:<8} {where:>7}  {self.detail}"


def check_textgrid(tg: TextGrid, specs=(), duration: float | None = None,
                   min_duration: float = 0.0, tol: float = 1e-6) -> list[Issue]:
    """TextGrid の問題を列挙する。問題が無ければ空のリスト。

    どの層にも調べること:
      tier_range（層の範囲が全体と違う）、duplicate_tier（同じ名前の層）、
      区間層の bad_interval（終了 ≤ 開始）・gap・overlap・short、
      点層の outside（範囲外）・unsorted・duplicate_point、padded（ラベルの前後に空白）
    specs（TierSpec の並び）を渡したときに調べること:
      missing_tier、wrong_kind、empty_label、unknown_label
    duration（音声の長さ、秒）を渡すと、TextGrid の範囲と比べる（audio_mismatch）。
    min_duration（秒）より短い区間は short。tol はこれ以下の時刻の差を同じと見なす幅。
    """
    out: list[Issue] = []
    if duration is not None and (abs(tg.xmin) > tol or abs(tg.xmax - duration) > tol):
        out.append(Issue("audio_mismatch", "-", None,
                         f"TextGrid {tg.xmin:.4f}-{tg.xmax:.4f} s, audio 0-{duration:.4f} s"))
    names = [t.name for t in tg.tiers]
    for name in sorted({n for n in names if names.count(n) > 1}):
        out.append(Issue("duplicate_tier", name, None, f"{names.count(name)} tiers"))
    for t in tg.tiers:
        if abs(t.xmin - tg.xmin) > tol or abs(t.xmax - tg.xmax) > tol:
            out.append(Issue("tier_range", t.name, None, f"{t.xmin:.4f}-{t.xmax:.4f} s"))
        out += _check_points(t, tol) if t.is_point_tier else _check_intervals(t, min_duration, tol)
    for spec in specs:
        out += _check_spec(tg, spec)
    return out


def _label(item) -> str:
    return item.mark if hasattr(item, "mark") else item.text


def _padded(t: Tier, time: float, label: str) -> list[Issue]:
    return [Issue("padded", t.name, time, repr(label))] if label != label.strip() else []


def _check_intervals(t: Tier, min_duration: float, tol: float) -> list[Issue]:
    out, end = [], t.xmin                  # end: ここまで区間で埋まっている
    for it in t.items:
        d = it.xmax - it.xmin
        if d <= tol:
            out.append(Issue("bad_interval", t.name, it.xmin, f"end {it.xmax:.4f} <= start"))
        elif d < min_duration:
            out.append(Issue("short", t.name, it.xmin, f"{d * 1000:.1f} ms {it.text!r}"))
        if it.xmin - end > tol:
            out.append(Issue("gap", t.name, end, f"{(it.xmin - end) * 1000:.1f} ms"))
        elif end - it.xmin > tol:
            out.append(Issue("overlap", t.name, it.xmin, f"{(end - it.xmin) * 1000:.1f} ms"))
        end = it.xmax
        out += _padded(t, it.xmin, it.text)
    if t.xmax - end > tol:
        out.append(Issue("gap", t.name, end, f"{(t.xmax - end) * 1000:.1f} ms"))
    elif end - t.xmax > tol:
        out.append(Issue("overlap", t.name, t.xmax, f"{(end - t.xmax) * 1000:.1f} ms past the end"))
    return out


def _check_points(t: Tier, tol: float) -> list[Issue]:
    out, prev = [], None
    for p in t.items:
        if p.time < t.xmin - tol or p.time > t.xmax + tol:
            out.append(Issue("outside", t.name, p.time, repr(p.mark)))
        if prev is not None:
            if abs(p.time - prev.time) <= tol:
                out.append(Issue("duplicate_point", t.name, p.time, f"{prev.mark!r} and {p.mark!r}"))
            elif p.time < prev.time:
                out.append(Issue("unsorted", t.name, p.time, f"after {prev.time:.4f} s"))
        prev = p
        out += _padded(t, p.time, p.mark)
    return out


def _check_spec(tg: TextGrid, spec: TierSpec) -> list[Issue]:
    found = [t for t in tg.tiers if t.name == spec.name]
    if not found:
        return [Issue("missing_tier", spec.name, None, f"expected {spec.kind}")]
    t = found[0]
    if t.kind != spec.kind:
        return [Issue("wrong_kind", t.name, None, f"{t.kind}, expected {spec.kind}")]
    out = []
    for item in t.items:
        label = _label(item)
        time = item.time if t.is_point_tier else item.xmin
        if label == "":
            if not spec.allow_empty:
                out.append(Issue("empty_label", t.name, time, ""))
        elif spec.labels is not None and label not in spec.labels:
            out.append(Issue("unknown_label", t.name, time, repr(label)))
    return out


def check_alignment(tg: TextGrid, upper: str, lower: str, tol: float = 1e-6) -> list[Issue]:
    """上の層（語など）の境界が、下の層（音素など）の境界にもあるかを調べる。"""
    u, low = tg.tier(upper), tg.tier(lower)
    if u.is_point_tier or low.is_point_tier:
        raise ValueError("check_alignment needs two interval tiers")
    edges = np.array([x for it in low.items for x in (it.xmin, it.xmax)])
    out = []
    for x in sorted({x for it in u.items for x in (it.xmin, it.xmax)}):
        nearest = np.min(np.abs(edges - x)) if edges.size else np.inf
        if nearest > tol:
            out.append(Issue("misaligned", u.name, x,
                             f"nearest {low.name} boundary is {nearest * 1000:.1f} ms away"))
    return out


# ---------------------------------------------------------------- 区間ごとの要約


@dataclass(frozen=True)
class IntervalSummary:
    value: float                 # 要約した値。出せなければ NaN
    n_frames: int                # 区間内のフレーム数
    n_valid: int                 # そのうち値のあるフレーム数（F0 なら有声フレーム）

    @property
    def valid_fraction(self) -> float:
        return self.n_valid / self.n_frames if self.n_frames else float("nan")


def summarize_interval(times, values, xmin: float, xmax: float, how: str = "median",
                       min_valid: float = 0.0) -> IntervalSummary:
    """時系列（times, values）のうち xmin <= t < xmax のフレームを1つの値にまとめる。

    how は "median"、"mean"、"mid"（区間の中点に最も近いフレームの値。欠損なら NaN）。
    欠損は NaN で渡す。値のあるフレームの割合が min_valid より小さければ value は NaN。
    """
    if how not in ("median", "mean", "mid"):
        raise ValueError('how must be "median", "mean" or "mid"')
    times, values = np.asarray(times, float), np.asarray(values, float)
    if times.shape != values.shape:
        raise ValueError("times and values must have the same length")
    inside = (times >= xmin) & (times < xmax)
    t, v = times[inside], values[inside]
    ok = ~np.isnan(v)
    s = IntervalSummary(float("nan"), int(v.size), int(ok.sum()))
    if s.n_valid == 0 or s.valid_fraction < min_valid:
        return s
    if how == "mid":
        value = v[np.argmin(np.abs(t - (xmin + xmax) / 2))]
    else:
        value = np.median(v[ok]) if how == "median" else np.mean(v[ok])
    return IntervalSummary(float(value), s.n_frames, s.n_valid)


def interval_table(tg: TextGrid, tier, measures: dict, labels=None, how: str = "median",
                   min_valid: float = 0.0) -> list[dict]:
    """区間層の1区間を1行にする。

    measures は {列の名前: (times, values)}。labels を指定すればそのラベルの区間だけ、
    指定しなければ空でないラベルの区間すべて。index は Praat と同じ 1 始まりの区間番号。
    """
    t = tg.tier(tier)
    if t.is_point_tier:
        raise ValueError(f"tier {t.name!r} is a point tier; points have no duration")
    rows = []
    for index, it in enumerate(t.items, 1):
        if (it.text == "") if labels is None else (it.text not in labels):
            continue
        row = {"index": index, "label": it.text, "start": it.xmin, "end": it.xmax,
               "duration_ms": (it.xmax - it.xmin) * 1000}
        for name, (times, values) in measures.items():
            s = summarize_interval(times, values, it.xmin, it.xmax, how, min_valid)
            row |= {name: s.value, f"{name}_n": s.n_frames, f"{name}_valid": s.valid_fraction}
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 2人の注記の比較


@dataclass
class Agreement:
    pairs: list                  # (名前, Aの時刻, Bの時刻) の並び
    n_a: int                     # A の境界（または点）の数
    n_b: int

    @property
    def diffs_ms(self) -> np.ndarray:
        return np.array([(b - a) * 1000 for _, a, b in self.pairs], float)

    def summary(self, within=(10.0, 20.0)) -> dict:
        """対応づけられた組の差（B − A、ms）の要約。組が無い項目は NaN。"""
        d = self.diffs_ms
        stat = (lambda f: float(f(d))) if d.size else (lambda f: float("nan"))
        out = {"n_a": self.n_a, "n_b": self.n_b, "n_matched": len(self.pairs),
               "mean_ms": stat(np.mean),
               "median_abs_ms": stat(lambda x: np.median(np.abs(x))),
               "max_abs_ms": stat(lambda x: np.max(np.abs(x)))}
        for w in within:
            out[f"within_{w:g}ms"] = stat(lambda x: np.mean(np.abs(x) <= w + 1e-9))
        return out


def compare_boundaries(a: Tier, b: Tier) -> Agreement:
    """2つの区間層の内部の境界を比べる。

    ラベルの並びを difflib で対応づけ、両方で隣り合う2区間の境界だけを組にする。
    n_a, n_b との差が、組にできなかった境界の数になる。
    """
    if a.is_point_tier or b.is_point_tier:
        raise ValueError("compare_boundaries needs two interval tiers")
    blocks = SequenceMatcher(None, [i.text for i in a.items], [i.text for i in b.items],
                             autojunk=False).get_matching_blocks()
    match = {m.a + k: m.b + k for m in blocks for k in range(m.size)}
    pairs = [(f"{a.items[i].text}|{a.items[i + 1].text}", a.items[i].xmax, b.items[j].xmax)
             for i, j in sorted(match.items()) if match.get(i + 1) == j + 1]
    return Agreement(pairs, max(len(a.items) - 1, 0), max(len(b.items) - 1, 0))


def compare_points(a: Tier, b: Tier, max_diff_ms: float = 50.0) -> Agreement:
    """2つの点層を比べる。同じ mark の点どうしを、近い組から順に1対1で対応づける。"""
    if not (a.is_point_tier and b.is_point_tier):
        raise ValueError("compare_points needs two point tiers")
    near = sorted((abs(p.time - q.time), i, j) for i, p in enumerate(a.items)
                  for j, q in enumerate(b.items) if p.mark == q.mark)
    used_a, used_b, pairs = set(), set(), []
    for d, i, j in near:
        if d * 1000 <= max_diff_ms and i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            pairs.append((a.items[i].mark, a.items[i].time, b.items[j].time))
    return Agreement(sorted(pairs, key=lambda x: x[1]), len(a.items), len(b.items))
