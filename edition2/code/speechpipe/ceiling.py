"""話者（と母音）ごとに、上限周波数（Formant ceiling）を選ぶ。

Escudero et al. (2009) の手続きに倣う。1人の話者の同じ母音の例をまとめて、上限を少しずつ
変えて測り、var(log F1) + var(log F2) が最小になる上限を採る。

原典との違い: 原典は母音中央 40% を1つの分析窓として測る。ここでは To Formant (burg) の
時系列を作り、中央 40% にあるフレームの中央値を例ごとの値にする。

注意: 最小にするのは「ばらつき」であって、誤差ではない。どの例も同じように番号がずれる
上限があれば、ばらつきは小さくなる（experiments/ceiling_selection.py の男声 /i/）。そこで
reference にその母音の代表値を渡し、例の中央値が代表値から大きく離れる上限を候補から外せる
ようにしている。これは原典の手続きに無い、本書で足した歯止めである。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .measure import measure_formants


@dataclass
class CeilingChoice:
    best: float | None           # 選んだ上限（Hz）。どの上限でも欠測があれば None
    at_edge: bool                # 探索範囲の端が選ばれた（範囲を広げて確かめる）
    ceilings: np.ndarray         # 試した上限
    scores: np.ndarray           # 上限ごとの var(log F1)+var(log F2)。欠測があれば inf
    n_missing: np.ndarray        # 上限ごとの、F1 か F2 が測れなかった例の数
    values: np.ndarray           # [上限, 例, 2] の F1・F2（Hz）
    eligible: np.ndarray         # 上限ごとの、候補に残ったか（欠測なし、代表値の範囲内）
    provenance: dict = field(default_factory=dict)

    def near_best(self, tolerance: float = 0.05) -> np.ndarray:
        """点数が最小値の (1+tolerance) 倍以内の、候補に残った上限の並び。

        この並びが広いほど、最小の位置は「たまたま」である。
        """
        if self.best is None:
            return self.ceilings[:0]
        low = self.scores[self.eligible].min()
        return self.ceilings[self.eligible & (self.scores <= low * (1 + tolerance))]

    def values_at(self, ceiling: float) -> np.ndarray:
        """ある上限で測った [例, 2] の F1・F2。"""
        i = int(np.flatnonzero(self.ceilings == float(ceiling))[0])
        return self.values[i]


def ceiling_score(f1f2: np.ndarray) -> float:
    """[例, 2] の F1・F2 から var(log F1) + var(log F2) を出す。欠測があれば inf。

    欠測のある上限を、残りの例だけで評価してはいけない。測れなかった例が抜けるほど、
    ばらつきが小さく見えるからである。
    """
    if np.isnan(f1f2).any():
        return float("inf")
    return float(np.log(f1f2).var(axis=0, ddof=1).sum())


def choose_ceiling(tokens, ceilings, central=(0.3, 0.7), reference=None, max_ratio=1.3,
                   **formant_kwargs) -> CeilingChoice:
    """同じ話者の同じ母音の例から、上限周波数を選ぶ。

    tokens は (WAV のパス, 母音の開始秒, 母音の終了秒) の並び。2例以上が要る。
    ceilings は試す上限（Hz）の並び。残りの引数は measure_formants にそのまま渡す。

    reference に (F1, F2) の代表値を渡すと、例の中央値が代表値の 1/max_ratio 倍から
    max_ratio 倍までに入らない上限を候補から外す。
    """
    tokens = list(tokens)
    ceilings = np.asarray(sorted(float(c) for c in ceilings))
    if len(tokens) < 2:
        raise ValueError("choose_ceiling needs at least 2 tokens of the same vowel")
    if ceilings.size < 1:
        raise ValueError("ceilings is empty")
    values = np.full((ceilings.size, len(tokens), 2), np.nan)
    prov = {}
    for i, c in enumerate(ceilings):
        for j, (wav, start, end) in enumerate(tokens):
            tr = measure_formants(wav, max_formant=c, **formant_kwargs)
            lo, hi = (start + (end - start) * r for r in central)
            values[i, j] = tr.median(1, lo, hi), tr.median(2, lo, hi)
            if not prov:
                prov = {k: v for k, v in tr.provenance.items()
                        if k not in ("audio", "function", "param.max_formant")}
    scores = np.array([ceiling_score(v) for v in values])
    n_missing = np.isnan(values).any(axis=2).sum(axis=1)
    eligible = np.isfinite(scores)
    if reference is not None:
        ratio = np.median(values, axis=1) / np.asarray(reference, float)    # [上限, 2]
        eligible &= ((ratio >= 1 / max_ratio) & (ratio <= max_ratio)).all(axis=1)
    best, at_edge = None, False
    if eligible.any():
        i = int(np.argmin(np.where(eligible, scores, np.inf)))
        best = float(ceilings[i])
        at_edge = ceilings.size > 1 and i in (0, ceilings.size - 1)
    prov = {"function": "choose_ceiling", "criterion": "var(log F1)+var(log F2)",
            "n_tokens": len(tokens), "central": tuple(central),
            "ceiling_min": float(ceilings[0]), "ceiling_max": float(ceilings[-1]),
            "n_ceilings": int(ceilings.size),
            "reference": None if reference is None else tuple(float(x) for x in reference),
            "max_ratio": None if reference is None else float(max_ratio), **prov}
    return CeilingChoice(best, at_edge, ceilings, scores, n_missing, values, eligible, prov)
