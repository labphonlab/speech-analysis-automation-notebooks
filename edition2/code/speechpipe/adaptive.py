"""適応的な手続き（QUEST の小さな実装）と、シミュレーション参加者。

刺激の強さ x は、対数の目盛り（例: 半音の差の log10）で扱う。
閾値 T は「正答率が p_target になる x」である。

心理測定関数の形は、PsychoPy の QuestHandler（Watson と Pelli の QUEST の移植）にそろえた。
    p(x) = delta*gamma + (1-delta) * (1 - (1-gamma) * exp(-10**(beta*(x - T + eps))))
eps は p(T) = p_target になるようにずらす量である。numpy だけに依存する。
同じ計算の JavaScript 版が experiments/adapt_quest.js にある。
"""
from __future__ import annotations

import math

import numpy as np


def _eps(p_target: float, beta: float, delta: float, gamma: float) -> float:
    """x = T のとき正答率が p_target になるためのずれ。"""
    w = (p_target - delta * gamma) / (1 - delta)      # blind でない試行の正答率
    if not gamma < w < 1:
        raise ValueError("p_target は偶然の正答率と上限の間にする")
    return math.log10(-math.log((1 - w) / (1 - gamma))) / beta


def p_correct(x, threshold, *, p_target=0.75, beta=3.5, delta=0.01, gamma=0.5):
    """強さ x の刺激に正答する確率。x と threshold は配列でもよい。"""
    z = np.asarray(x, float) - threshold + _eps(p_target, beta, delta, gamma)
    core = 1 - (1 - gamma) * np.exp(-10 ** np.minimum(beta * z, 20.0))
    return delta * gamma + (1 - delta) * core


class Quest:
    """閾値の事後分布を格子の上で持つ。置き方は事後分布の平均。"""

    def __init__(self, guess: float, guess_sd: float, *, p_target=0.75, beta=3.5,
                 delta=0.01, gamma=0.5, grain=0.01, width=5.0):
        self.model = dict(p_target=p_target, beta=beta, delta=delta, gamma=gamma)
        half = int(math.ceil(width / grain / 2))
        offset = grain * np.arange(-half, half + 1)
        self.candidates = guess + offset                    # 閾値の候補
        self.log_post = -0.5 * (offset / guess_sd) ** 2     # 事前分布（正規）の対数
        self.history: list[tuple[float, int]] = []

    def update(self, x: float, correct) -> None:
        """実際に提示した強さ x と、正誤（1/0）で事後分布を更新する。"""
        p = p_correct(x, self.candidates, **self.model)
        self.log_post = self.log_post + np.log(p if correct else 1 - p)
        self.history.append((float(x), int(bool(correct))))

    def posterior(self) -> np.ndarray:
        w = np.exp(self.log_post - self.log_post.max())
        return w / w.sum()

    def mean(self) -> float:
        return float(np.sum(self.posterior() * self.candidates))

    def sd(self) -> float:
        d = self.candidates - self.mean()
        return float(np.sqrt(np.sum(self.posterior() * d * d)))


def nearest_level(levels, x: float) -> int:
    """用意した段のうち、x にいちばん近い段の番号。"""
    return int(np.argmin(np.abs(np.asarray(levels, float) - x)))


def run_session(quest: Quest, n_trials: int, rng: np.random.Generator, *,
                true_threshold: float, true_model: dict | None = None,
                levels=None, record_presented: bool = True) -> list[dict]:
    """シミュレーション参加者で n_trials 回まわす。

    levels を渡すと、用意した段の中からしか提示できない（事前生成した刺激の状況）。
    record_presented=False は、段に丸めたことを QUEST に伝えない誤りを再現する。
    true_model で、参加者の側の beta や delta を QUEST の仮定と違えられる。
    """
    observer = {**quest.model, **(true_model or {})}
    trials = []
    for n in range(n_trials):
        wanted = quest.mean()
        level = None if levels is None else nearest_level(levels, wanted)
        x = wanted if level is None else float(levels[level])
        correct = bool(rng.random() < p_correct(x, true_threshold, **observer))
        quest.update(x if record_presented else wanted, correct)
        trials.append({"trial": n + 1, "wanted": wanted, "x": x, "level": level,
                       "correct": int(correct), "estimate": quest.mean(), "sd": quest.sd()})
    return trials
