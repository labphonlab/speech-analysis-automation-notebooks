"""VOT（voice onset time）の計算（第1版 §3.8.3 の誤りを直した版。必須修正 M4）。

第1版のコードは、連続する2つの区間の「1つ目の終わり」と「2つ目の始まり」を引いていた。
区間層では隣り合う区間は同じ境界を共有するので、この差は常に 0 になる。
さらに、声帯振動が破裂より前に始まる負の VOT（voicing lead）を表せなかった。

ここでは、破裂（release）と声帯振動開始（voicing onset）を点層の独立した2点として記録し、
VOT = 声帯振動開始の時刻 − 破裂の時刻 とする（Lisker & Abramson 1964 の定義。負の値も取る）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .textgrid import TextGrid, read_textgrid


@dataclass
class VOTToken:
    release: float          # 破裂の時刻（s）
    voicing: float          # 声帯振動開始の時刻（s）
    vot_ms: float           # 符号付き。負＝先行有声
    label: str = ""         # 区間層から引いたトークン名（あれば）


def vot_ms(release: float, voicing: float) -> float:
    """符号付きの VOT（ms）。voicing が release より前なら負になる。"""
    return (voicing - release) * 1000.0


def vot_from_textgrid(tg, point_tier: str = "landmarks", release_mark: str = "rel",
                      voicing_mark: str = "von", token_tier: str | None = None,
                      max_abs_ms: float = 200.0) -> list[VOTToken]:
    """点層から VOT を計算する。

    - 点層 point_tier に、破裂の点（mark = release_mark）と声帯振動開始の点（voicing_mark）を置く。
    - token_tier（区間層）を指定すると、各トークン区間の中の点どうしを組にする。
      指定しないときは、各破裂に、まだ使っていない声帯振動開始の点のうち時間的に最も近いもの
      （|差| ≤ max_abs_ms）を組にする。前後どちらにあってもよい（負の VOT のため）。
    - 組にできない点があれば ValueError を出す（黙って捨てない）。
    """
    if not isinstance(tg, TextGrid):
        tg = read_textgrid(tg)
    tier = tg.tier(point_tier)
    if not tier.is_point_tier:
        raise ValueError(f"tier {point_tier!r} is an {tier.kind}; VOT landmarks must be a point tier (TextTier)")
    rels = sorted(p.time for p in tier.items if p.mark == release_mark)
    vons = sorted(p.time for p in tier.items if p.mark == voicing_mark)

    out: list[VOTToken] = []
    if token_tier is not None:
        for iv in tg.tier(token_tier).items:
            if not iv.text.strip():
                continue
            r = [t for t in rels if iv.xmin <= t < iv.xmax]
            v = [t for t in vons if iv.xmin <= t < iv.xmax]
            if len(r) != 1 or len(v) != 1:
                raise ValueError(f"token {iv.text!r} [{iv.xmin:.3f}, {iv.xmax:.3f}] has "
                                 f"{len(r)} release and {len(v)} voicing points (need 1 each)")
            out.append(VOTToken(r[0], v[0], vot_ms(r[0], v[0]), iv.text))
        return out

    unused = list(vons)
    for r in rels:
        if not unused:
            raise ValueError(f"no voicing-onset point left for release at {r:.4f} s")
        v = min(unused, key=lambda t: abs(t - r))
        if abs(v - r) * 1000 > max_abs_ms:
            raise ValueError(f"nearest voicing onset to release {r:.4f} s is {abs(v - r) * 1000:.1f} ms away")
        unused.remove(v)
        out.append(VOTToken(r, v, vot_ms(r, v)))
    if unused:
        raise ValueError(f"{len(unused)} voicing-onset point(s) without a release: {unused}")
    return out


def vot_table(tg, token_tier: str = "tokens", point_tier: str = "landmarks",
              release_mark: str = "rel", voicing_mark: str = "von") -> tuple[list[dict], list[dict]]:
    """トークンごとの VOT の表と、除外の記録を返す。

    vot_from_textgrid と違い、点が足りないトークンがあっても止まらない。そのトークンは
    理由を付けて除外の記録に入れる。どのトークン区間にも入らない点も記録する。
    """
    if not isinstance(tg, TextGrid):
        tg = read_textgrid(tg)
    tier = tg.tier(point_tier)
    if not tier.is_point_tier:
        raise ValueError(f"tier {point_tier!r} is an {tier.kind}; VOT landmarks must be a point tier (TextTier)")
    pts = [p for p in tier.items if p.mark in (release_mark, voicing_mark)]
    used: set[int] = set()
    rows, excluded = [], []
    for iv in tg.tier(token_tier).items:
        if not iv.text.strip():
            continue
        inside = [(i, p) for i, p in enumerate(pts) if iv.xmin <= p.time < iv.xmax]
        used.update(i for i, _ in inside)
        rel = [p.time for _, p in inside if p.mark == release_mark]
        von = [p.time for _, p in inside if p.mark == voicing_mark]
        base = {"token": iv.text, "start_s": iv.xmin, "end_s": iv.xmax}
        if len(rel) != 1 or len(von) != 1:
            excluded.append({**base, "reason": f"破裂の点 {len(rel)}、声帯振動開始の点 {len(von)}"})
            continue
        rows.append({**base, "release_s": rel[0], "voicing_s": von[0],
                     "vot_ms": vot_ms(rel[0], von[0])})
    for i, p in enumerate(pts):
        if i not in used:
            excluded.append({"token": "", "start_s": p.time, "end_s": p.time,
                             "reason": f"点 {p.mark} がどのトークン区間にも入らない"})
    return rows, excluded


# ---------------------------------------------------------------- 点の候補を出す（人が確かめる前提）

def find_release(samples, fs: float, tmin: float = 0.0, tmax: float | None = None,
                 highpass_hz: float = 3500.0, threshold: float = 0.2) -> float:
    """破裂の点の候補。高域だけを残した波形が、区間内の最大の threshold 倍を初めて超える時刻。

    強い雑音や摩擦音がある区間では、破裂ではない場所を返す。見つからなければ NaN。
    """
    x = np.asarray(samples, float)
    sos = butter(4, highpass_hz, "highpass", fs=fs, output="sos")
    h = np.abs(sosfiltfilt(sos, x))
    i0 = int(round(tmin * fs))
    i1 = x.size if tmax is None else int(round(tmax * fs))
    seg = h[i0:i1]
    if seg.size == 0 or seg.max() == 0:
        return float("nan")
    return (i0 + int(np.argmax(seg > threshold * seg.max()))) / fs


def find_voicing_onset(sound, tmin: float = 0.0, tmax: float | None = None,
                       pitch_floor: float = 75.0, pitch_ceiling: float = 300.0) -> float:
    """声帯振動開始の点の候補。区間内で最初の声門パルス（Praat の PointProcess (cc)）。

    sound は parselmouth.Sound。弱い先行有声は見落とすことがある。パルスが無ければ NaN。
    """
    from parselmouth.praat import call

    pitch = sound.to_pitch_ac(time_step=0.001, pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    pp = call([sound, pitch], "To PointProcess (cc)")
    tmax = sound.xmax if tmax is None else tmax
    for i in range(1, call(pp, "Get number of points") + 1):
        t = call(pp, "Get time from index", i)
        if tmin <= t < tmax:
            return t
    return float("nan")


def prevoicing_check(y, fs: float, release_s: float, dur_s: float = 0.02, guard_s: float = 0.002,
                     pitch_floor: float = 75.0, pitch_ceiling: float = 300.0) -> dict:
    """破裂の直前 dur_s の区間に、周期的な信号があるかを、声門パルスの検出とは別の方法で調べる。

    区間は [release_s − guard_s − dur_s, release_s − guard_s]。検出した破裂の位置は、破裂の
    立ち上がりを数標本含みうるので、guard_s（既定 2 ms）だけ手前で止める。

    完成した波形だけから、区間の RMS と、自己相関（周期 1/pitch_ceiling〜1/pitch_floor の範囲）の
    最大値 r とその遅れ lag_ms を返す。無音なら rms は 0、r は 0。
    find_voicing_onset が先行有声を見つけなかったとき、刺激に先行有声が入っているかどうかを
    独立に確かめるために使う（第15章）。r の目安は呼ぶ側で決める。
    """
    import numpy as np

    y = np.asarray(y, float)
    b = int(round((release_s - guard_s) * fs))
    a = max(0, b - int(round(dur_s * fs)))
    seg = y[a:b] - y[a:b].mean() if b > a else np.zeros(0)
    rms = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
    if rms == 0.0:
        return {"rms": 0.0, "r": 0.0, "lag_ms": 0.0, "n_samples": int(seg.size)}
    ac = np.correlate(seg, seg, "full")[seg.size - 1:]
    ac = ac / ac[0]
    lo, hi = int(fs / pitch_ceiling), min(int(fs / pitch_floor), ac.size - 1)
    k = lo + int(np.argmax(ac[lo:hi]))
    return {"rms": rms, "r": float(ac[k]), "lag_ms": k / fs * 1000, "n_samples": int(seg.size)}
