"""QUEST の実装の検証。

期待値は、QUEST の定義（Watson と Pelli 1983 の心理測定関数）と、シミュレーションの
条件から決める。`speechpipe/adaptive.py` に計算させた値を期待値にしない。
心理測定関数は、この中に定義どおり書き直したものと比べる。
"""
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from speechpipe.adaptive import Quest, nearest_level, p_correct, run_session

JS_FILE = Path(__file__).resolve().parents[1] / "experiments" / "adapt_quest.js"
MODEL = dict(p_target=0.75, beta=3.5, delta=0.01, gamma=0.5)


def psychometric(x, threshold, p_target=0.75, beta=3.5, delta=0.01, gamma=0.5):
    """定義どおりに書き直した心理測定関数（検証用。実装とは別に書く）。

    Weibull の形に、偶然の正答率 gamma と当て推量の割合 delta を入れたもの。
    eps は p(threshold) = p_target になるためのずれで、
    1 - (1-gamma) * exp(-10**(beta*eps)) = (p_target - delta*gamma)/(1-delta) を解いて得る。
    """
    w = (p_target - delta * gamma) / (1 - delta)
    eps = math.log10(-math.log((1 - w) / (1 - gamma))) / beta
    z = x - threshold + eps
    return delta * gamma + (1 - delta) * (1 - (1 - gamma) * math.exp(-(10 ** (beta * z))))


# ---------------------------------------------------------------- 心理測定関数

@pytest.mark.parametrize("p_target", [0.6, 0.75, 0.82, 0.9])
def test_at_threshold_the_probability_is_p_target(p_target):
    """x = T での正答率は、定義により p_target そのものである。"""
    model = {**MODEL, "p_target": p_target}
    for threshold in (-1.0, 0.0, 0.7):
        got = p_correct(threshold, threshold, **model)
        assert got == pytest.approx(p_target, abs=1e-12)


def test_limits_are_chance_and_one_minus_delta():
    """弱い刺激では偶然の正答率 gamma、強い刺激では 1 - delta*(1-gamma) に近づく。"""
    assert p_correct(-50.0, 0.0, **MODEL) == pytest.approx(MODEL["gamma"], abs=1e-9)
    ceiling = 1 - MODEL["delta"] * (1 - MODEL["gamma"])
    assert p_correct(50.0, 0.0, **MODEL) == pytest.approx(ceiling, abs=1e-9)


def test_matches_the_definition_written_out_here():
    """実装の値を、この中に別に書いた定義と比べる。"""
    for threshold in (-0.5, 0.0, 0.3):
        for x in np.linspace(threshold - 1.5, threshold + 1.5, 31):
            want = psychometric(float(x), threshold, **MODEL)
            assert p_correct(float(x), threshold, **MODEL) == pytest.approx(want, abs=1e-12)


def test_increases_with_the_strength():
    """強さを上げれば正答率は下がらない。閾値の近くでは必ず上がる。

    離れた所では、浮動小数点の精度のために偶然の正答率と上限で平らになる。
    """
    p = p_correct(np.linspace(-3.0, 3.0, 61), 0.0, **MODEL)
    assert np.all(np.diff(p) >= 0)
    near = p_correct(np.linspace(-0.5, 0.5, 21), 0.0, **MODEL)
    assert np.all(np.diff(near) > 0)


def test_p_target_outside_the_range_is_refused():
    """偶然の正答率以下、または上限以上の p_target は受け付けない。"""
    for bad in (0.5, 0.3, 0.999):
        with pytest.raises(ValueError):
            p_correct(0.0, 0.0, **{**MODEL, "p_target": bad})


# ---------------------------------------------------------------- 事後分布

def test_prior_is_the_normal_given_to_the_constructor():
    """更新の前の事後分布は、指定した平均と SD の正規分布である。"""
    quest = Quest(0.4, 0.5)
    assert quest.mean() == pytest.approx(0.4, abs=1e-6)
    assert quest.sd() == pytest.approx(0.5, rel=0.01)   # 格子の端の切り落とし分だけ小さい
    assert quest.posterior().sum() == pytest.approx(1.0, abs=1e-12)


def test_one_update_is_the_prior_times_the_likelihood():
    """1回の更新の後の平均を、定義から別に計算した値と比べる。"""
    guess, guess_sd, x = 0.0, 0.5, -0.2
    quest = Quest(guess, guess_sd)
    quest.update(x, 1)
    grid = quest.candidates
    prior = np.exp(-0.5 * ((grid - guess) / guess_sd) ** 2)
    like = np.array([psychometric(x, float(t), **MODEL) for t in grid])
    want = float(np.sum(prior * like * grid) / np.sum(prior * like))
    assert quest.mean() == pytest.approx(want, abs=1e-9)


def test_the_order_of_the_trials_does_not_change_the_estimate():
    """尤度の掛け算なので、同じ反応の集まりなら順番によらない。"""
    trials = [(-0.3, 1), (0.1, 0), (-0.3, 0), (0.4, 1), (0.0, 1)]
    a, b = Quest(0.0, 0.5), Quest(0.0, 0.5)
    for x, r in trials:
        a.update(x, r)
    for x, r in reversed(trials):
        b.update(x, r)
    assert a.mean() == pytest.approx(b.mean(), abs=1e-12)
    assert a.sd() == pytest.approx(b.sd(), abs=1e-12)


def test_a_correct_answer_lowers_the_estimate_and_an_error_raises_it():
    """正答は「もっと細かい差でも分かる」、誤答はその逆を意味する。"""
    down, up = Quest(0.0, 0.5), Quest(0.0, 0.5)
    down.update(0.0, 1)
    up.update(0.0, 0)
    assert down.mean() < 0.0 < up.mean()


def test_the_posterior_sd_shrinks_as_trials_accumulate():
    quest = Quest(0.0, 0.5)
    sds = [quest.sd()]
    rng = np.random.default_rng(11)
    for _ in range(40):
        x = quest.mean()
        quest.update(x, int(rng.random() < p_correct(x, -0.3, **MODEL)))
        sds.append(quest.sd())
    assert sds[-1] < sds[0] / 3


def reference_posterior_sd(responses, levels, guess=0.0, guess_sd=0.5, grain=0.01, width=5.0):
    """査読 18 の反例を、Quest クラスを使わずに計算する参照モデル。

    格子・事前分布・心理測定関数（このファイルの `psychometric`）だけで、
    各試行の後の事後 SD を出す。次に出す強さは事後分布の平均を最も近い段に丸めたもの。
    """
    half = int(math.ceil(width / grain / 2))
    grid = guess + grain * np.arange(-half, half + 1)
    logp = -0.5 * ((grid - guess) / guess_sd) ** 2
    sds, xs = [], []
    for correct in responses:
        post = np.exp(logp - logp.max())
        post /= post.sum()
        mean = float((post * grid).sum())
        x = float(levels[int(np.argmin(np.abs(levels - mean)))])
        like = np.array([psychometric(x, float(t), **MODEL) for t in grid])
        logp = logp + np.log(like if correct else 1 - like)
        post = np.exp(logp - logp.max())
        post /= post.sum()
        m = float((post * grid).sum())
        sds.append(float(np.sqrt((post * (grid - m) ** 2).sum())))
        xs.append(x)
    return sds, xs


def test_the_posterior_sd_is_not_monotone_for_a_wrong_wrong_right_right_wrong_wrong_run():
    """誤・誤・正・正・誤・誤 の反応列では、5 試行目から 6 試行目に事後 SD が増える。

    事後 SD が各試行で減るとは限らない。反例を、参照モデル（Quest を使わない計算）と
    Quest の両方で確かめる。本文は全体としては狭まる傾向があるとだけ書く。
    """
    levels = np.log10(np.geomspace(0.05, 4.0, 16))
    responses = [0, 0, 1, 1, 0, 0]
    want, _ = reference_posterior_sd(responses, levels)
    assert want[5] > want[4]                                  # 増える試行がある
    assert want[4] == pytest.approx(0.2244, abs=5e-4) and want[5] == pytest.approx(0.2271, abs=5e-4)
    quest, got = Quest(0.0, 0.5), []
    for r in responses:
        k = nearest_level(levels, quest.mean())
        quest.update(levels[k], r)
        got.append(quest.sd())
    assert got == pytest.approx(want, abs=1e-6)
    assert max(want) > want[-1] and want[-1] < want[0]        # それでも全体では狭まっている


def test_the_posterior_sd_can_grow_even_with_a_fixed_strength():
    """同じ強さを出し続けても、反応の並び方で事後 SD は増える（増減は反応に依存する）。"""
    quest = Quest(0.0, 0.5)
    sds = [quest.sd()]
    for r in (0, 0, 1, 1, 0, 0):
        quest.update(0.0, r)
        sds.append(quest.sd())
    assert any(b > a for a, b in zip(sds, sds[1:]))


def test_the_estimate_stays_inside_the_grid():
    """格子の外に正解があっても、推定値は格子の端を越えない。"""
    quest = Quest(0.0, 0.5, width=5.0)          # 格子は -2.5〜2.5
    for _ in range(60):
        quest.update(quest.mean(), 0)           # ずっと誤答
    assert quest.mean() <= 2.5 + 1e-9
    assert quest.mean() > 1.0                   # 端の方向へは動いている


# ---------------------------------------------------------------- 段への丸め

def test_nearest_level_picks_the_closest_step():
    levels = [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert nearest_level(levels, -0.51) == 1      # -0.5 まで 0.01
    assert nearest_level(levels, -0.3) == 1       # -0.5 まで 0.2、0.0 まで 0.3
    assert nearest_level(levels, -0.24) == 2      # -0.5 まで 0.26、0.0 まで 0.24
    assert nearest_level(levels, -0.25) == 1      # ちょうど真ん中は小さい方の番号
    assert nearest_level(levels, 99.0) == 4
    assert nearest_level(levels, -99.0) == 0


def test_only_prepared_levels_are_presented():
    levels = np.log10(np.geomspace(0.05, 4.0, 16))
    quest = Quest(0.0, 0.5)
    trials = run_session(quest, 30, np.random.default_rng(2),
                         true_threshold=np.log10(0.4), levels=levels)
    assert all(t["x"] in set(levels.tolist()) for t in trials)
    assert all(t["x"] == pytest.approx(levels[t["level"]]) for t in trials)


def test_what_the_quest_is_told_is_the_presented_strength():
    """record_presented=True は丸めた後の強さ、False は丸める前の値を伝える。"""
    levels = np.log10([0.1, 0.4, 1.6])
    for told in (True, False):
        quest = Quest(0.0, 0.5)
        trials = run_session(quest, 10, np.random.default_rng(5),
                             true_threshold=np.log10(0.5), levels=levels,
                             record_presented=told)
        key = "x" if told else "wanted"
        assert [h[0] for h in quest.history] == pytest.approx([t[key] for t in trials])
    # 丸めが実際に起きていること（この段の数なら必ず起きる）
    assert any(t["x"] != t["wanted"] for t in trials)


# ---------------------------------------------------------------- 閾値の回復

LEVELS = np.log10(np.geomspace(0.05, 4.0, 16))


def _errors(true_st, n_trials, n_people, seed=0):
    """正解の閾値を与えて、推定値から引いた誤差（log10 半音）を集める。"""
    rng = np.random.default_rng(seed)
    true = np.log10(true_st)
    err, post_sd = [], []
    for _ in range(n_people):
        quest = Quest(np.log10(1.0), 0.5)
        run_session(quest, n_trials, rng, true_threshold=true, levels=LEVELS)
        err.append(quest.mean() - true)
        post_sd.append(quest.sd())
    return np.array(err), np.array(post_sd)


@pytest.mark.parametrize("true_st", [0.2, 0.5, 2.0])
def test_known_threshold_is_recovered(true_st):
    """正解の分かるシミュレーション参加者で、偏りが事後 SD より小さいことを確かめる。

    期待値は「正解の閾値そのもの」で、許す範囲は QUEST 自身が出す事後 SD から取る。
    1人あたりの誤差は事後 SD の程度、100人の平均の誤差はその 10 分の1の程度である。
    """
    err, post_sd = _errors(true_st, 80, 100)
    assert abs(err.mean()) < post_sd.mean() / 2
    assert np.median(np.abs(err)) < post_sd.mean()
    assert np.all(np.abs(err) < 4 * post_sd.mean())


def test_more_trials_give_a_smaller_error():
    """試行を増やせば誤差は減る。QUEST を使う理由そのものである。"""
    spread = [np.std(_errors(0.5, n, 60)[0]) for n in (20, 40, 80, 160)]
    assert spread == sorted(spread, reverse=True)
    assert spread[-1] < spread[0] / 2


def test_the_posterior_sd_describes_the_real_spread():
    """QUEST の言う事後 SD と、実際のばらつきが同じ桁にあることを確かめる。"""
    err, post_sd = _errors(0.5, 80, 200)
    ratio = np.std(err) / post_sd.mean()
    assert 0.5 < ratio < 2.0


def test_a_threshold_outside_the_prepared_levels_is_visible_in_the_edge_use():
    """段の範囲の外に閾値があると、端の段ばかりが提示される。これが気づく手がかりになる。"""
    rng = np.random.default_rng(7)
    inside, outside = [], []
    for target, bucket in ((0.5, inside), (0.02, outside)):
        for _ in range(20):
            quest = Quest(np.log10(1.0), 0.5)
            trials = run_session(quest, 40, rng, true_threshold=np.log10(target),
                                 levels=LEVELS)
            bucket.append(np.mean([t["level"] in (0, len(LEVELS) - 1) for t in trials]))
    assert np.mean(inside) < 0.05
    assert np.mean(outside) > 0.3


# ---------------------------------------------------------------- 実装の間の一致

@pytest.mark.skipif(shutil.which("node") is None, reason="node が無い")
def test_javascript_gives_the_same_estimate():
    """ブラウザ用の実装（adapt_quest.js）に同じ反応の列を与えて推定値を比べる。"""
    quest = Quest(0.0, 0.5)
    trials = run_session(quest, 40, np.random.default_rng(4),
                         true_threshold=np.log10(0.3), levels=LEVELS)
    script = ("const Q = require(process.argv[1]);"
              "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
              "const q = Q.createQuest(d.guess, d.sd);"
              "console.log(JSON.stringify(d.history.map(([x, r]) => "
              "{ q.update(x, r); return q.mean(); })));")
    done = subprocess.run(["node", "-e", script, str(JS_FILE)],
                          input=json.dumps({"guess": 0.0, "sd": 0.5,
                                            "history": quest.history}),
                          capture_output=True, text=True, check=True)
    other = np.array(json.loads(done.stdout.strip().splitlines()[-1]))
    mine = np.array([t["estimate"] for t in trials])
    assert np.abs(mine - other).max() < 1e-10
