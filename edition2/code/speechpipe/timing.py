"""時間構造の測定（第8章）: 持続時間・境界の誤差・無音区間・発話速度。

方針:
- 1行1区間（1トークン）の表と、除外した区間と理由の記録を、いつも組で返す。
- 境界の誤差は、符号つきの偏りと絶対誤差を分けて出す。判定できなかった境界は
  分母から外さない（「許容幅の内側」の割合では外側に数える）。
- 無音区間の検出は Praat の To TextGrid (silences) を使い、設定を結果と一緒に残す。
  無音区間は「ポーズ」ではない。どの長さからポーズと呼ぶかは、分析で決める。

末尾の synth_* は、第8章の実験とテストで使う合成音（正解の時刻が分かっている音）を作る。
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field

import numpy as np

from .synth import FS, vowel_like
from .textgrid import TextGrid, read_textgrid


# ---------------------------------------------------------------- 持続時間

def durations(tg, tier: str, targets=None) -> tuple[list[dict], list[dict]]:
    """区間層の持続時間を、1区間1行の表にする。

    targets（ラベルの集合）を指定すると、それ以外のラベルは除外の記録に回す。
    空のラベルの区間も、理由を付けて除外の記録に回す（黙って捨てない）。
    """
    if not isinstance(tg, TextGrid):
        tg = read_textgrid(tg)
    t = tg.tier(tier)
    if t.is_point_tier:
        raise ValueError(f"tier {tier!r} is a point tier; durations need an interval tier")
    rows, excluded = [], []
    for i, iv in enumerate(t.items, 1):
        label = iv.text.strip()
        rec = {"interval": i, "label": label, "start_s": iv.xmin, "end_s": iv.xmax,
               "duration_ms": (iv.xmax - iv.xmin) * 1000.0}
        if not label:
            excluded.append({**rec, "reason": "ラベルが空"})
        elif targets is not None and label not in targets:
            excluded.append({**rec, "reason": "対象外のラベル"})
        else:
            rows.append(rec)
    return rows, excluded


# ---------------------------------------------------------------- 境界の誤差

def boundary_errors(ref_s, est_s, tolerances_ms=(10, 20)) -> dict:
    """基準の境界 ref と、比べる境界 est（秒）の差を要約する。

    符号は est − ref。正なら基準より後ろ（遅い）。est の NaN は「判定できなかった」とし、
    偏りと絶対誤差からは外して n_missing に数える。割合の分母は全境界である。
    """
    ref = np.asarray(ref_s, float)
    est = np.asarray(est_s, float)
    if ref.shape != est.shape or ref.size == 0:
        raise ValueError("ref and est must be non-empty and of the same length")
    if np.isnan(ref).any():
        raise ValueError("reference boundaries must not contain NaN")
    err = (est - ref) * 1000.0
    ok = ~np.isnan(err)
    e = err[ok]
    stat = lambda f: float(f(e)) if e.size else float("nan")  # noqa: E731
    out = {"n": int(ref.size), "n_missing": int((~ok).sum()),
           "mean_signed_ms": stat(np.mean), "median_signed_ms": stat(np.median),
           "median_abs_ms": stat(lambda v: np.median(np.abs(v))),
           "p95_abs_ms": stat(lambda v: np.percentile(np.abs(v), 95))}
    for tol in tolerances_ms:
        inside = int((np.abs(e) <= tol + 1e-9).sum())
        out[f"within_{tol:g}ms_pct"] = 100.0 * inside / ref.size
    return out


# ---------------------------------------------------------------- 無音区間とポーズ

@dataclass
class SilenceResult:
    intervals: list                  # (開始 s, 終了 s, "silent" | "sounding")
    provenance: dict = field(default_factory=dict)

    def silent(self) -> list[tuple[float, float]]:
        return [(a, b) for a, b, lab in self.intervals if lab == "silent"]


def detect_silences(audio, threshold_db: float = -25.0, min_silent: float = 0.1,
                    min_sounding: float = 0.1, pitch_floor: float = 100.0,
                    time_step: float = 0.0) -> SilenceResult:
    """Praat の Sound: To TextGrid (silences)... を呼ぶ（Parselmouth 内蔵の Praat）。

    threshold_db は、録音の中で最も大きい強度からの相対値（負の数）。
    """
    import parselmouth
    from parselmouth.praat import call

    snd = audio if isinstance(audio, parselmouth.Sound) else parselmouth.Sound(str(audio))
    tg = call(snd, "To TextGrid (silences)", pitch_floor, time_step, threshold_db,
              min_silent, min_sounding, "silent", "sounding")
    n = call(tg, "Get number of intervals", 1)
    ivs = [(call(tg, "Get start time of interval", 1, i), call(tg, "Get end time of interval", 1, i),
            call(tg, "Get label of interval", 1, i)) for i in range(1, n + 1)]
    prov = {"function": "detect_silences",
            "engine": f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})",
            "command": "Sound: To TextGrid (silences)",
            "pitch_floor_hz": pitch_floor, "time_step_s": time_step,
            "silence_threshold_db": threshold_db,
            "min_silent_s": min_silent, "min_sounding_s": min_sounding}
    return SilenceResult(ivs, prov)


def pauses(result: SilenceResult, min_pause: float = 0.25) -> list[tuple[float, float]]:
    """無音区間のうち、ファイルの端に接しない、長さ min_pause 秒以上のものを返す。

    先頭と末尾の無音は、録音を始めた時刻と止めた時刻で長さが決まるので数えない。
    """
    if not result.intervals:
        return []
    t0, t1 = result.intervals[0][0], result.intervals[-1][1]
    return [(a, b) for a, b in result.silent()
            if a > t0 + 1e-9 and b < t1 - 1e-9 and b - a >= min_pause - 1e-9]


def rates(n_units: int, start: float, end: float, pause_list) -> dict:
    """発話速度（ポーズを含む時間で割る）と調音速度（ポーズを除いた時間で割る）。"""
    total = end - start
    pause_s = sum(min(b, end) - max(a, start) for a, b in pause_list if b > start and a < end)
    if total <= 0 or total - pause_s <= 0:
        raise ValueError("total time and time without pauses must be positive")
    return {"n_units": n_units, "total_s": total, "pause_s": pause_s,
            "speech_rate": n_units / total, "articulation_rate": n_units / (total - pause_s)}


# ---------------------------------------------------------------- 表の書き出し

def write_table(path, rows: list[dict], provenance: dict) -> None:
    """先頭に来歴（# の行）、続けて1行1区間の表を CSV に書く。NaN は空欄にする。"""
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for k, v in provenance.items():
            w.writerow([f"# {k}", v])
        w.writerow(cols)
        for r in rows:
            cell = [r.get(c, "") for c in cols]
            w.writerow(["" if isinstance(v, float) and np.isnan(v) else
                        (f"{v:.6f}" if isinstance(v, float) else v) for v in cell])


# ---------------------------------------------------------------- 合成音（正解つき）

def _ramped(dur: float, rise: float, fall: float, f0: float, fs: int) -> np.ndarray:
    """立ち上がり rise 秒・立ち下がり fall 秒の直線の包絡を持つ母音。"""
    n = int(round(dur * fs))
    y = vowel_like(np.full(n, f0), fs)
    env = np.ones(n)
    nr, nf = int(round(rise * fs)), int(round(fall * fs))
    env[:nr] = np.linspace(0, 1, nr)
    env[n - nf:] = np.linspace(1, 0, nf)
    return y * env


def _add_noise(x: np.ndarray, speech: np.ndarray, snr_db: float, rng) -> np.ndarray:
    """speech（真偽の配列）の区間の平均パワーに対して snr_db の白色雑音を足す。"""
    p = np.mean(x[speech] ** 2)
    return x + rng.standard_normal(x.size) * np.sqrt(p / 10 ** (snr_db / 10))


def synth_vowel_tokens(n: int = 40, rise: float = 0.01, fall: float = 0.06, snr_db: float = 45.0,
                       gap: float = 0.30, seed: int = 0, fs: int = FS):
    """長さの違う母音 n 個を、無音をはさんで並べる。戻り値は (波形, [(開始, 終了), ...])。"""
    rng = np.random.default_rng(seed)
    parts, truth, pos = [], [], 0
    for _ in range(n):
        dur = float(rng.integers(100, 221)) / 1000.0        # 100〜220 ms
        v = _ramped(dur, rise, fall, 120.0, fs)
        z = np.zeros(int(round(gap * fs)))
        parts += [z, v]
        pos += z.size
        truth.append((pos / fs, (pos + v.size) / fs))
        pos += v.size
    parts.append(np.zeros(int(round(gap * fs))))
    x = np.concatenate(parts)
    speech = np.zeros(x.size, bool)
    for a, b in truth:
        speech[int(round(a * fs)):int(round(b * fs))] = True
    x = _add_noise(x, speech, snr_db, rng)
    return 0.5 * x / np.max(np.abs(x)), truth


# 句ごとの音節数と、句の中の閉鎖（閉鎖の直前の音節番号: 長さ s）、句のあとのポーズ（s）
PHRASES = [(5, {2: 0.07, 4: 0.12}), (4, {2: 0.09}), (6, {1: 0.13, 4: 0.08}),
           (4, {3: 0.11}), (5, {2: 0.10})]
PAUSES = [0.18, 0.35, 0.60, 0.90]


def synth_utterance(snr_db: float = 45.0, seed: int = 0, fs: int = FS, syllable: float = 0.13,
                    edge: float = 0.30):
    """音節に見立てた母音を並べ、閉鎖の無音とポーズをはさんだ「発話」を作る。

    戻り値は (波形, truth)。truth には音節の数、発話の開始・終了、閉鎖とポーズの時刻が入る。
    """
    rng = np.random.default_rng(seed)
    parts, speech_spans, closures, pause_spans = [np.zeros(int(round(edge * fs)))], [], [], []
    pos = parts[0].size
    n_syl = 0

    def silence(dur, store):
        nonlocal pos
        z = np.zeros(int(round(dur * fs)))
        store.append((pos / fs, (pos + z.size) / fs))
        parts.append(z)
        pos += z.size

    for k, (count, gaps) in enumerate(PHRASES):
        for i in range(1, count + 1):
            v = _ramped(syllable, 0.015, 0.025, 120.0, fs)
            speech_spans.append((pos, pos + v.size))
            parts.append(v)
            pos += v.size
            n_syl += 1
            if i in gaps:
                silence(gaps[i], closures)
        if k < len(PAUSES):
            silence(PAUSES[k], pause_spans)
    end = pos / fs
    parts.append(np.zeros(int(round(edge * fs))))
    x = np.concatenate(parts)
    speech = np.zeros(x.size, bool)
    for a, b in speech_spans:
        speech[a:b] = True
    x = _add_noise(x, speech, snr_db, rng)
    truth = {"n_syllables": n_syl, "start": edge, "end": end,
             "closures": closures, "pauses": pause_spans}
    return 0.5 * x / np.max(np.abs(x)), truth
