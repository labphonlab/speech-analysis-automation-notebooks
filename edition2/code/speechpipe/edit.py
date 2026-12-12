"""音声の編集・変換・振幅の調整（第13章）。

方針:
- 元のファイルは書き換えない。出力は別の名前で作り、同じ名前があれば止まる。
- 時刻は Praat の座標（i 番目の標本の中心は (i + 0.5) / fs）で扱う。
- 16 ビットに収まらない値は、黙って切り詰めずに例外にする。
- 加工の内容は、1ファイル1行の台帳に残す。
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

# ITU-R BS.1770-5 Annex 1 の表1・表2（48 kHz の係数）
_STAGE1 = ([1.53512485958697, -2.69169618940638, 1.19839281085285],
           [1.0, -1.69065929318241, 0.73248077421585])
_STAGE2 = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])


class ClippingError(ValueError):
    """書き出す先の形式に収まらない値がある。"""


def read_audio(path):
    """モノラルの WAV を、-1〜+1 の実数の配列と標本化周波数で返す。"""
    x, fs = sf.read(str(path), always_2d=True, dtype="float64")
    if x.shape[1] != 1:
        raise ValueError(f"{Path(path).name}: {x.shape[1]} チャンネルある。使うチャンネルを先に決める")
    return x[:, 0], fs


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------ 切り出し・フェード・連結

@dataclass
class Segment:
    samples: np.ndarray
    first: int          # 元の配列で、最初に含めた標本の番号（0 始まり）
    offset_s: float     # 切り出した音の 0 秒が、元の何秒にあたるか


def extract(x, fs: int, t1: float, t2: float) -> Segment:
    """中心の時刻が t1 以上 t2 以下の標本を取り出す（Praat の Extract part と同じ数え方）。

    境界がちょうど標本の中心に重なると、端の1標本は浮動小数点の丸めで入ったり
    入らなかったりする。式は Praat に合わせて (t - x1) / dx の形で計算する。
    """
    if not 0 <= t1 < t2 <= len(x) / fs + 1e-9:
        raise ValueError(f"区間が音の外にある: {t1}〜{t2} s（長さ {len(x) / fs} s）")
    dx = 1.0 / fs
    i0 = max(0, math.ceil((t1 - 0.5 * dx) / dx))
    i1 = min(len(x), math.floor((t2 - 0.5 * dx) / dx) + 1)
    return Segment(np.array(x[i0:i1], float), i0, i0 / fs)


def snap_to_zero(x, fs: int, t: float, max_shift: float = 0.005) -> float:
    """t に最も近い符号の変わり目（標本と標本の境）の時刻を返す。

    max_shift 秒以内に無ければ NaN を返す（無声の雑音や直流の偏りがある音で起きる）。
    """
    s = np.signbit(np.asarray(x, float))
    edges = np.flatnonzero(s[1:] != s[:-1]) + 1      # x[i-1] と x[i] の符号が違う i
    if edges.size == 0:
        return float("nan")
    cand = edges / fs
    best = cand[np.argmin(np.abs(cand - t))]
    return float(best) if abs(best - t) <= max_shift else float("nan")


def fade(x, fs: int, fade_in: float = 0.005, fade_out: float = 0.005) -> np.ndarray:
    """両端に半周期の余弦の形（raised cosine）の立ち上がりと立ち下がりを掛ける。"""
    y = np.array(x, float)
    n_in, n_out = int(round(fade_in * fs)), int(round(fade_out * fs))
    if n_in + n_out > y.size:
        raise ValueError("フェードの長さの和が、音より長い")
    ramp = lambda n: 0.5 - 0.5 * np.cos(np.pi * (np.arange(n) + 0.5) / n)  # noqa: E731
    if n_in:
        y[:n_in] *= ramp(n_in)
    if n_out:
        y[-n_out:] *= ramp(n_out)[::-1]
    return y


def concatenate(pieces, gap_s: float = 0.0):
    """(ラベル, 配列, 標本化周波数) の並びをつなぐ。

    戻り値は (配列, 標本化周波数, [(開始, 終了, ラベル), ...])。区間は切れ目なく並び、
    間の無音はラベルが空の区間になる。
    """
    rates = {fs for _, _, fs in pieces}
    if len(rates) != 1:
        raise ValueError(f"標本化周波数が混ざっている: {sorted(rates)}")
    fs = rates.pop()
    gap = np.zeros(int(round(gap_s * fs)))
    out, marks, n = [], [], 0
    for k, (label, x, _) in enumerate(pieces):
        if k and gap.size:
            out.append(gap)
            marks.append((n / fs, (n + gap.size) / fs, ""))
            n += gap.size
        out.append(np.asarray(x, float))
        marks.append((n / fs, (n + len(x)) / fs, label))
        n += len(x)
    return np.concatenate(out), fs, marks


# ------------------------------------------------------------ 標本化周波数

def resample(x, fs: int, new_fs: int, precision: int = 50) -> np.ndarray:
    """Praat の Sound: Resample で変換する（下げるときは先に低域通過が掛かる）。"""
    if new_fs == fs:
        return np.array(x, float)
    import parselmouth
    snd = parselmouth.Sound(np.asarray(x, float), sampling_frequency=fs)
    return np.array(snd.resample(new_fs, precision).values[0], float)


# ------------------------------------------------------------ 振幅の指標

def _db(v: float) -> float:
    return 20 * math.log10(v) if v > 0 else float("-inf")


def peak_dbfs(x) -> float:
    return _db(float(np.max(np.abs(x))))


def rms_dbfs(x) -> float:
    """二乗平均の平方根を、フルスケール 1.0 を 0 dB として表す。"""
    return _db(float(np.sqrt(np.mean(np.square(x)))))


def longest_flat_run(x) -> int:
    """絶対値が最大値に等しい標本が、続けていくつ並ぶか。クリッピングの手がかり。"""
    a = np.abs(np.asarray(x, float))
    hit = np.concatenate([[0], (a == a.max()).astype(int), [0]])
    d = np.diff(hit)
    return int(np.max(np.flatnonzero(d == -1) - np.flatnonzero(d == 1)))


@dataclass
class Loudness:
    lufs: float         # 400 ms の区切りが1つも残らなければ NaN
    n_blocks: int       # 区切りの数
    n_used: int         # 2段の閾値を通った数


def loudness(x, fs: int) -> Loudness:
    """ITU-R BS.1770-5 Annex 1 の統合ラウドネス（モノラルかステレオ）。

    x は (n,) か (n, 2)。48 kHz 以外は、48 kHz に変換してから規格の係数を掛ける。
    """
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    if x.shape[1] > 2:
        raise ValueError("3チャンネル以上は扱わない（チャンネルの重みが要る）")
    chans = [resample(c, fs, 48000) for c in x.T]
    y = [lfilter(*_STAGE2, lfilter(*_STAGE1, c)) for c in chans]
    block, step = 19200, 4800                      # 400 ms、75% の重なり
    n = len(y[0])
    count = 0 if n < block else 1 + (n - block) // step
    if count == 0:
        return Loudness(float("nan"), 0, 0)
    z = np.array([sum(np.mean(c[j * step:j * step + block] ** 2) for c in y)
                  for j in range(count)])
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(z)
    over_abs = lk > -70.0
    if not over_abs.any():
        return Loudness(float("nan"), count, 0)
    rel = -0.691 + 10 * np.log10(z[over_abs].mean()) - 10.0
    used = over_abs & (lk > rel)
    return Loudness(float(-0.691 + 10 * np.log10(z[used].mean())), count, int(used.sum()))


def gain_to(x, fs: int, kind: str, target: float, region=None) -> float:
    """目標にそろえるための利得（dB）を返す。kind は "peak"・"rms"・"lufs"。

    region=(t1, t2) を指定すると、その区間で値を測る（利得は全体に掛ける）。
    """
    ref = np.asarray(x, float) if region is None else extract(x, fs, *region).samples
    if kind == "peak":
        now = peak_dbfs(ref)
    elif kind == "rms":
        now = rms_dbfs(ref)
    elif kind == "lufs":
        now = loudness(ref, fs).lufs
    else:
        raise ValueError("kind must be 'peak', 'rms' or 'lufs'")
    if not math.isfinite(now):
        raise ValueError(f"{kind} が測れない（無音か、400 ms より短い）")
    return target - now


# ------------------------------------------------------------ 書き出しと台帳

def to_pcm16(x) -> np.ndarray:
    v = np.round(np.asarray(x, float) * 32768)
    over = int(np.sum((v > 32767) | (v < -32768)))
    if over:
        raise ClippingError(f"{over} 個の標本が 16 ビットの範囲を超える（ピーク {peak_dbfs(x):+.2f} dBFS）")
    return v.astype(np.int16)


def write_wav16(path, x, fs: int) -> None:
    """16 ビットで新しいファイルに書く。既にあるファイルには書かない。"""
    pcm = to_pcm16(x)
    with open(path, "xb") as fh:
        sf.write(fh, pcm, fs, format="WAV", subtype="PCM_16")


def process_file(src, dst, *, span=None, new_fs: int | None = None, fade_s: float | None = None,
                 level=None, region=None) -> dict:
    """切り出し → 標本化周波数 → フェード → 振幅、の順に加工して dst に書き、台帳の1行を返す。

    span=(t1, t2)、level=("rms", -23.0) のように指定する。region は level を測る区間で、
    加工後の時刻で指定する。
    """
    src, dst = Path(src), Path(dst)
    before = sha256_of(src)
    x, fs = read_audio(src)
    steps, offset, fs_out = [], 0.0, fs
    if span is not None:
        seg = extract(x, fs, *span)
        x, offset = seg.samples, seg.offset_s
        steps.append({"op": "extract", "t1": span[0], "t2": span[1], "first_sample": seg.first})
    if new_fs and new_fs != fs:
        import parselmouth
        x, fs_out = resample(x, fs, new_fs), new_fs
        steps.append({"op": "resample", "from": fs, "to": new_fs, "method": "praat",
                      "precision": 50, "praat": parselmouth.PRAAT_VERSION})
    if fade_s:
        x = fade(x, fs_out, fade_s, fade_s)
        steps.append({"op": "fade", "shape": "raised_cosine", "seconds": fade_s})
    if level is not None:
        kind, target = level
        gain = gain_to(x, fs_out, kind, target, region)
        x = x * 10 ** (gain / 20)
        steps.append({"op": "level", "kind": kind, "target": target,
                      "region": region, "gain_db": round(gain, 4)})
    write_wav16(dst, x, fs_out)
    if sha256_of(src) != before:
        raise RuntimeError(f"加工の途中で元のファイルが変わった: {src}")
    y, _ = read_audio(dst)                         # 書いたファイルを読み直して測る
    return {"source": src.name, "source_sha256": before,
            "output": dst.name, "output_sha256": sha256_of(dst),
            "fs_in": fs, "fs_out": fs_out, "offset_s": offset, "n_samples": len(y),
            "duration_s": len(y) / fs_out, "peak_dbfs": peak_dbfs(y), "rms_dbfs": rms_dbfs(y),
            "lufs": loudness(y, fs_out).lufs,
            "steps": json.dumps(steps, ensure_ascii=False)}
