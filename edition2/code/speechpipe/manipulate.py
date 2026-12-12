"""F0・持続時間・フォルマント・強度の操作と、操作後の確認（第14章）。

方針:
- 操作は Praat の Manipulation（overlap-add）と、Praat の命令に任せる。
- 乱数の種を固定する。持続時間を操作すると、無声の部分の作り方に乱数が使われる。
- 黙って狙いどおりにならない指定（元の長さの3倍超、50 Hz 未満の目標、F0 の点が無い）は例外にする。
- 操作の指示と、出力の測定値と、許容範囲による判定を、1ファイル1行の台帳に残す。
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .edit import (ClippingError, gain_to, peak_dbfs, read_audio, rms_dbfs, sha256_of,
                   write_wav16)
from .measure import BackendUnavailable, find_praat, praat_version

MIN_TARGET_F0 = 50.0        # これより低い目標は、本書の確認では元の高さのままになった
MAX_LENGTH_RATIO = 3.0      # 出力は元の長さの3倍で打ち切られる
_SEED = "random_initializeWithSeedUnsafelyButPredictably ({})"
_UNSEED = "random_initializeSafelyAndUnpredictably ()"


# ------------------------------------------------------------ 指示

@dataclass(frozen=True)
class F0Change:
    """F0 の操作。start と end（秒、元の音の時刻）を省くと全体に掛ける。

    kind: "multiply"（value 倍）、"shift_st"（value 半音）、"shift_hz"（value Hz）、
          "flat"（value Hz の一定値にする）
    """
    kind: str
    value: float
    start: float | None = None
    end: float | None = None

    def __post_init__(self):
        if self.kind not in ("multiply", "shift_st", "shift_hz", "flat"):
            raise ValueError(f"F0Change.kind が不明: {self.kind!r}")
        if self.kind in ("multiply", "flat") and self.value <= 0:
            raise ValueError("倍率と一定値は正の値にする")

    def apply(self, f0):
        """元の F0（Hz）に、この操作を掛けた値。NaN は NaN のまま。"""
        f0 = np.asarray(f0, float)
        if self.kind == "multiply":
            return f0 * self.value
        if self.kind == "shift_st":
            return f0 * 2 ** (self.value / 12)
        if self.kind == "shift_hz":
            return f0 + self.value
        return np.where(np.isnan(f0), np.nan, self.value)

    def span(self, duration: float) -> tuple[float, float]:
        return (0.0 if self.start is None else self.start,
                duration if self.end is None else self.end)

    def commands(self, duration: float) -> list[tuple]:
        """PitchTier に掛ける Praat の命令の並び。"""
        t1, t2 = self.span(duration)
        if self.kind == "multiply":
            return [("Multiply frequencies", t1, t2, self.value)]
        if self.kind in ("shift_st", "shift_hz"):
            unit = "semitones" if self.kind == "shift_st" else "Hertz"
            return [("Shift frequencies", t1, t2, self.value, unit)]
        return [("Remove points between", t1, t2), ("Add point", t1, self.value),
                ("Add point", t2, self.value)]


@dataclass(frozen=True)
class DurationChange:
    """持続時間の操作。start〜end（秒、元の音の時刻）を factor 倍にする。省くと全体。"""
    factor: float
    start: float | None = None
    end: float | None = None

    def __post_init__(self):
        if self.factor <= 0:
            raise ValueError("倍率は正の値にする")

    def span(self, duration: float) -> tuple[float, float]:
        return (0.0 if self.start is None else self.start,
                duration if self.end is None else self.end)

    def points(self, duration: float, edge: float = 1e-6) -> list[tuple[float, float]]:
        """DurationTier の点。区間の外は 1 倍にし、境界は段差にする。"""
        t1, t2 = self.span(duration)
        if not 0 <= t1 < t2 <= duration + 1e-9:
            raise ValueError(f"区間が音の外にある: {t1}〜{t2} s（長さ {duration} s）")
        pts = [(t1 - edge, 1.0)] if t1 > edge else []
        pts += [(t1, self.factor), (t2, self.factor)]
        if t2 < duration - edge:
            pts.append((t2 + edge, 1.0))
        return pts


def expected_duration(duration: float, change: DurationChange | None) -> float:
    """指示どおりに伸び縮みしたときの長さ（秒）。"""
    if change is None:
        return duration
    t1, t2 = change.span(duration)
    return duration + (t2 - t1) * (change.factor - 1)


def output_time(t_in, duration: float, change: DurationChange | None):
    """元の音の時刻（TextGrid の境界など）が、出力の何秒にあたるか。"""
    t_in = np.asarray(t_in, float)
    if change is None:
        return t_in
    t1, t2 = change.span(duration)
    k_in = [0.0, t1, t2, duration]
    k_out = [0.0, t1, t1 + (t2 - t1) * change.factor, expected_duration(duration, change)]
    return np.interp(t_in, k_in, k_out)


def source_time(t_out, duration: float, change: DurationChange | None):
    """出力の時刻に対応する、元の音の時刻。"""
    t_out = np.asarray(t_out, float)
    if change is None:
        return t_out
    t1, t2 = change.span(duration)
    k_in = [0.0, t1, t2, duration]
    k_out = [0.0, t1, t1 + (t2 - t1) * change.factor, expected_duration(duration, change)]
    return np.interp(t_out, k_out, k_in)


# ------------------------------------------------------------ 再合成

@dataclass
class Resynthesis:
    samples: np.ndarray
    fs: int
    pitch_source: np.ndarray      # Manipulation が取り出した F0 の点 [(時刻, Hz)]（時刻は元の音）
    pitch_target: np.ndarray      # 操作した後の点。同じ時刻の座標
    provenance: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.samples.size / self.fs


def _points(call, tier) -> np.ndarray:
    n = call(tier, "Get number of points")
    return np.array([(call(tier, "Get time from index", i), call(tier, "Get value at index", i))
                     for i in range(1, n + 1)], float).reshape(-1, 2)


def resynthesize(x, fs: int, f0: F0Change | None = None, duration: DurationChange | None = None,
                 *, pitch_floor: float = 75.0, pitch_ceiling: float = 600.0,
                 time_step: float = 0.01, seed: int | None = 1, backend: str = "parselmouth",
                 praat_path: str | None = None, guard: bool = True) -> Resynthesis:
    """Manipulation の overlap-add で、F0 と持続時間を操作した音を作る。

    guard=False にすると、狙いどおりにならない指定でも例外にせずに作る（挙動の確認用）。
    """
    x = np.asarray(x, float)
    total = x.size / fs
    pts = [] if duration is None else duration.points(total)
    if guard and expected_duration(total, duration) > MAX_LENGTH_RATIO * total + 1e-9:
        raise ValueError("出力が元の長さの3倍を超える。超えた分は打ち切られる")
    cmds = [] if f0 is None else f0.commands(total)
    args = (x, fs, cmds, pts, float(time_step), float(pitch_floor), float(pitch_ceiling), seed)
    if backend == "parselmouth":
        y, src, tgt, engine = _psola_parselmouth(*args)
    elif backend == "praat_cli":
        y, src, tgt, engine = _psola_praat_cli(*args, praat_path)
    else:
        raise ValueError("backend must be 'parselmouth' or 'praat_cli'")
    if guard and f0 is not None:
        t1, t2 = f0.span(total)
        inside = tgt[(tgt[:, 0] >= t1) & (tgt[:, 0] <= t2), 1]
        had = np.any((src[:, 0] >= t1) & (src[:, 0] <= t2))
        if not had:
            raise ValueError("操作する区間に F0 の点が無い。pitch_floor と pitch_ceiling を確かめる")
        if inside.size and inside.min() < MIN_TARGET_F0:
            raise ValueError(f"目標の F0 が {MIN_TARGET_F0:g} Hz を下回る（{inside.min():.1f} Hz）")
    prov = {"function": "resynthesize", "backend": backend, "engine": engine,
            "method": "overlap-add", "pitch_floor": float(pitch_floor),
            "pitch_ceiling": float(pitch_ceiling), "time_step": float(time_step), "seed": seed,
            "f0": None if f0 is None else asdict(f0),
            "duration": None if duration is None else asdict(duration)}
    return Resynthesis(y, fs, src, tgt, prov)


def _psola_parselmouth(x, fs, cmds, pts, time_step, floor, ceiling, seed):
    import parselmouth
    from parselmouth.praat import call, run
    engine = f"parselmouth {parselmouth.__version__} (Praat {parselmouth.PRAAT_VERSION})"
    m = call(parselmouth.Sound(x, fs), "To Manipulation", time_step, floor, ceiling)
    pitch = call(m, "Extract pitch tier")
    src = _points(call, pitch)
    for cmd in cmds:
        call(pitch, *cmd)
    tgt = _points(call, pitch)
    if cmds:
        call([m, pitch], "Replace pitch tier")
    if pts:
        tier = call(m, "Extract duration tier")
        for t, v in pts:
            call(tier, "Add point", t, v)
        call([m, tier], "Replace duration tier")
    if seed is not None:
        run(_SEED.format(int(seed)))
    try:
        y = call(m, "Get resynthesis (overlap-add)").values[0]
    finally:
        if seed is not None:
            run(_UNSEED)
    return np.array(y, float), src, tgt, engine


def _arg(v) -> str:
    return f'"{v}"' if isinstance(v, str) else f"{float(v):.17g}"


def _command_line(cmd) -> str:
    name, *args = cmd
    return f"{name}: " + ", ".join(_arg(a) for a in args)


def _run_script(praat, lines, files, fs):
    """x（FLOAT の WAV）を読んでから lines を実行し、標準出力を返す。"""
    if not praat:
        raise BackendUnavailable("Praat not found. Set PRAAT_PATH or pass praat_path=.")
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "in.wav"
        sf.write(str(wav), files, fs, subtype="DOUBLE")
        script = Path(d) / "manip.praat"
        script.write_text("\n".join(["form manip", "  sentence wav", "endform",
                                     "snd = Read from file: wav$", *lines]) + "\n",
                          encoding="utf-8")
        # Praat 7 はファイルを書くスクリプトを止めるので、結果は標準出力で受け取る
        r = subprocess.run([praat, "--utf8", "--run", "--no-pref-files", str(script), str(wav)],
                           capture_output=True, text=True, encoding="utf-8", timeout=600)
    if r.returncode != 0:
        raise BackendUnavailable(f"Praat failed: {r.stderr.strip()[:400]}")
    return r.stdout


_DUMP_POINTS = ["n = Get number of points",
                "for i to n",
                "  t = Get time from index: i",
                "  v = Get value at index: i",
                '  appendInfoLine: "{tag}", tab$, t, tab$, v',
                "endfor"]
_DUMP_SAMPLES = ["n = Get number of samples",
                 "for i to n",
                 "  v = Get value at sample number: 1, i",
                 '  appendInfoLine: "y", tab$, v',
                 "endfor"]


def _dump(tag):
    return [line.replace("{tag}", tag) for line in _DUMP_POINTS]


def _read_rows(out):
    got = {"src": [], "tgt": [], "y": []}
    for line in out.splitlines():
        tag, *values = line.split("\t")
        if tag in got:
            got[tag].append([float(v) for v in values])
    return got


def _psola_praat_cli(x, fs, cmds, pts, time_step, floor, ceiling, seed, praat_path):
    praat = praat_path or find_praat()
    lines = [f"m = To Manipulation: {time_step}, {floor}, {ceiling}",
             "pitch = Extract pitch tier", *_dump("src"), *map(_command_line, cmds), *_dump("tgt")]
    if cmds:
        lines += ["selectObject: m, pitch", "Replace pitch tier"]
    if pts:
        lines += ["selectObject: m", "dur = Extract duration tier",
                  *[_command_line(("Add point", t, v)) for t, v in pts],
                  "selectObject: m, dur", "Replace duration tier"]
    if seed is not None:
        lines.append(_SEED.format(int(seed)))
    lines += ["selectObject: m", "out = Get resynthesis (overlap-add)", *_DUMP_SAMPLES]
    got = _read_rows(_run_script(praat, lines, x, fs))
    arr = lambda k: np.array(got[k], float).reshape(-1, 2)  # noqa: E731
    return np.array(got["y"], float)[:, 0], arr("src"), arr("tgt"), praat_version(praat)


# ------------------------------------------------------------ フォルマントと強度

def scale_formants(x, fs: int, ratio: float, *, pitch_floor: float = 75.0,
                   pitch_ceiling: float = 600.0, seed: int | None = 1,
                   backend: str = "parselmouth", praat_path: str | None = None) -> np.ndarray:
    """Praat の Sound: Change gender で、すべてのフォルマントを ratio 倍にする。

    F0 の中央値と変化幅、持続時間は変えない指定にする。個々のフォルマントは選べない。
    """
    cmd = ("Change gender", float(pitch_floor), float(pitch_ceiling), float(ratio), 0.0, 1.0, 1.0)
    x = np.asarray(x, float)
    if backend == "praat_cli":
        lines = [_SEED.format(int(seed))] if seed is not None else []
        lines += ["selectObject: snd", "out = " + _command_line(cmd), *_DUMP_SAMPLES]
        got = _read_rows(_run_script(praat_path or find_praat(), lines, x, fs))
        return np.array(got["y"], float)[:, 0]
    if backend != "parselmouth":
        raise ValueError("backend must be 'parselmouth' or 'praat_cli'")
    import parselmouth
    from parselmouth.praat import call, run
    if seed is not None:
        run(_SEED.format(int(seed)))
    try:
        return np.array(call(parselmouth.Sound(x, fs), *cmd).values[0], float)
    finally:
        if seed is not None:
            run(_UNSEED)


def shift_formant(x, fs: int, number: int, shift_hz: float, *, max_formant: float = 5000.0,
                  n_formants: float = 5.0) -> tuple[np.ndarray, int]:
    """LPC で音源とフィルタに分け、number 番目のフォルマントだけを shift_hz 動かす。

    先に 2×max_formant Hz に変換するので、max_formant より上の成分は失われる。
    shift_hz=0 でも元の波形には戻らないので、比べる刺激はすべてこの関数に通す。
    戻り値は (配列, 標本化周波数)。RMS は変換後の元の音にそろえる。母音などの有声の区間に使う。
    """
    import parselmouth
    from parselmouth.praat import call
    new_fs = int(round(2 * max_formant))
    low = call(parselmouth.Sound(np.asarray(x, float), fs), "Resample", new_fs, 50)
    formant = call(low, "To Formant (burg)", 0.005, n_formants, max_formant, 0.025, 50.0)
    lpc = call(low, "To LPC (burg)", int(round(2 * n_formants)), 0.025, 0.005, 50.0)
    source = call([lpc, low], "Filter (inverse)")
    grid = call(formant, "Down to FormantGrid")
    if shift_hz:
        call(grid, "Formula (frequencies)",
             f"if row = {int(number)} then self + ({float(shift_hz)!r}) else self fi")
    y = np.array(call([source, grid], "Filter").values[0], float)
    ref = np.array(low.values[0], float)
    y *= np.sqrt(np.mean(ref ** 2) / np.mean(y ** 2))
    return y, new_fs


def apply_gain_curve(x, fs: int, points) -> np.ndarray:
    """(時刻, dB) の点を直線でつないだ利得を掛ける。ピークの調整はしない。"""
    x = np.asarray(x, float)
    t = (np.arange(x.size) + 0.5) / fs
    pt, db = zip(*points)
    return x * 10 ** (np.interp(t, pt, db) / 20)


# ------------------------------------------------------------ 連続体

def continuum(start: float, end: float, n: int, scale: str = "linear") -> np.ndarray:
    """両端を含む n 段の値。scale="log" は比を一定にする（F0 や倍率向き）。"""
    if n < 2:
        raise ValueError("段の数は2以上にする")
    if scale == "linear":
        return np.linspace(start, end, n)
    if scale == "log":
        return np.geomspace(start, end, n)
    raise ValueError("scale must be 'linear' or 'log'")


# ------------------------------------------------------------ 確認

@dataclass(frozen=True)
class Tolerance:
    """操作の前に決める許容範囲。値は本章の指定で、研究ごとに決め直す。"""
    duration_ms: float = 5.0
    f0_median_st: float = 0.1       # 誤差の絶対値の中央値
    f0_p95_st: float = 0.5          # 誤差の絶対値の95パーセンタイル
    lost_voiced: float = 0.05       # 目標が有声なのに、出力で無声になったフレームの割合


@dataclass
class Check:
    status: str                     # "pass"・"fail"・"unmeasured"
    reasons: list
    duration_error_ms: float
    n_frames: int                   # 目標がある（比べるべき）フレームの数
    lost_voiced: float
    f0_median_st: float             # 誤差（半音）の絶対値の中央値
    f0_p95_st: float
    f0_bias_st: float               # 符号つきの誤差の中央値
    target_hz: float                # 比べたフレームの目標の中央値
    measured_hz: float              # 同じフレームの実測の中央値


def f0_track(x, fs: int, pitch_floor: float = 75.0, pitch_ceiling: float = 600.0):
    """確認用の F0。Praat の raw autocorrelation。無声は NaN。"""
    import parselmouth
    pitch = parselmouth.Sound(np.asarray(x, float), fs).to_pitch_ac(
        pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    f = np.array(pitch.selected_array["frequency"], float)
    f[f == 0] = np.nan
    return np.array(pitch.xs()), f


def reference_at(ref_t, ref_f, t):
    """参照の F0 を時刻 t で読む。両隣が有声なら直線で補間し、無声はまたがない。

    片側だけが有声のときは、近いほうのフレームの値（無声なら NaN）にする。
    フレームの間隔より遠い時刻は NaN。
    """
    ref_t, ref_f, t = (np.asarray(a, float) for a in (ref_t, ref_f, t))
    step = float(np.median(np.diff(ref_t)))
    hi = np.clip(np.searchsorted(ref_t, t), 1, len(ref_t) - 1)
    lo = hi - 1
    near = np.where(t - ref_t[lo] <= ref_t[hi] - t, lo, hi)
    w = np.clip((t - ref_t[lo]) / (ref_t[hi] - ref_t[lo]), 0.0, 1.0)
    linear = ref_f[lo] + w * (ref_f[hi] - ref_f[lo])        # どちらかが NaN なら NaN
    inside = (t >= ref_t[lo]) & (t <= ref_t[hi]) & ~np.isnan(linear)
    value = np.where(inside, linear, ref_f[near])
    return np.where(np.abs(ref_t[near] - t) <= step, value, np.nan)


def verify(output, fs: int, source_duration: float, reference, f0: F0Change | None = None,
           duration: DurationChange | None = None, tol: Tolerance = Tolerance(),
           pitch_floor: float = 75.0, pitch_ceiling: float = 600.0) -> Check:
    """出力を測り直し、指示した値になったかを判定する。

    reference は元の音の F0 (時刻の配列, Hz の配列)。操作に使った点とは別に測るか、
    合成音の正解を渡す。無声は NaN。
    """
    dur_err = (len(output) / fs - expected_duration(source_duration, duration)) * 1000
    reasons = []
    if abs(dur_err) > tol.duration_ms:
        reasons.append(f"長さが {dur_err:+.1f} ms ずれた")
    t, got = f0_track(output, fs, pitch_floor, pitch_ceiling)
    ref_t, ref_f = (np.asarray(a, float) for a in reference)
    t_in = source_time(t, source_duration, duration)
    target = reference_at(ref_t, ref_f, t_in)
    if f0 is not None:
        a, b = f0.span(source_duration)
        target = np.where((t_in >= a) & (t_in <= b), f0.apply(target), target)
    want = ~np.isnan(target)
    both = want & ~np.isnan(got)
    nan = float("nan")
    if not both.any():
        return Check("unmeasured", reasons + ["比べられるフレームが無い"], dur_err,
                     int(want.sum()), nan, nan, nan, nan, nan, nan)
    err = 12 * np.log2(got[both] / target[both])
    lost = float(1 - both.sum() / want.sum())
    med, p95 = float(np.median(np.abs(err))), float(np.percentile(np.abs(err), 95))
    if med > tol.f0_median_st:
        reasons.append(f"F0 の誤差の中央値が {med:.2f} st")
    if p95 > tol.f0_p95_st:
        reasons.append(f"F0 の誤差の95パーセンタイルが {p95:.2f} st")
    if lost > tol.lost_voiced + 1e-9:                   # ちょうど許容値なら合格
        reasons.append(f"有声のはずのフレームの {lost:.0%} が無声")
    return Check("fail" if reasons else "pass", reasons, float(dur_err), int(want.sum()), lost,
                 med, p95, float(np.median(err)), float(np.median(target[both])),
                 float(np.median(got[both])))


# ------------------------------------------------------------ 台帳

def manipulate_file(src, dst, *, f0: F0Change | None = None,
                    duration: DurationChange | None = None, reference=None,
                    tol: Tolerance = Tolerance(), pitch_floor: float = 75.0,
                    pitch_ceiling: float = 600.0, seed: int = 1, backend: str = "parselmouth",
                    praat_path: str | None = None, prior: dict | None = None,
                    level=None) -> dict:
    """src を操作して dst に書き、書いたファイルを測り直して、台帳の1行を返す。

    reference を省くと元の音から測る。prior に前の工程（第13章）の台帳の行を渡すと、
    src がその出力であることを確かめて、操作の記録を引き継ぐ。
    level=("rms", -23.0) を指定すると、操作の後に振幅をそろえる。
    指示が実行できないときは dst を作らず、status="error" の行を返す。
    """
    src, dst = Path(src), Path(dst)
    before = sha256_of(src)
    steps = []
    if prior is not None:
        if prior["output_sha256"] != before:
            raise ValueError(f"{src.name} は、台帳にある前の工程の出力と中身が違う")
        steps = json.loads(prior["steps"])
    x, fs = read_audio(src)
    try:
        res = resynthesize(x, fs, f0, duration, pitch_floor=pitch_floor,
                           pitch_ceiling=pitch_ceiling, seed=seed, backend=backend,
                           praat_path=praat_path)
    except ValueError as e:
        return {"source": src.name, "source_sha256": before, "output": os.path.basename(dst),
                "status": "error", "reasons": str(e)}
    steps.append({"op": "psola", **res.provenance})
    out = res.samples
    if level is not None:
        gain = gain_to(out, fs, level[0], level[1])
        out = out * 10 ** (gain / 20)
        steps.append({"op": "level", "kind": level[0], "target": level[1],
                      "gain_db": round(gain, 4)})
    row = {"source": src.name, "source_sha256": before, "output": os.path.basename(dst),
           "output_sha256": "", "engine": res.provenance["engine"], "seed": seed,
           "fs_out": fs, "n_pitch_points": len(res.pitch_source),
           "expected_duration_s": expected_duration(x.size / fs, duration),
           "steps": json.dumps(steps, ensure_ascii=False)}
    try:
        write_wav16(dst, out, fs)
    except ClippingError as e:
        return {**row, "status": "error", "reasons": str(e)}
    y, _ = read_audio(dst)                              # 書いたファイルを読み直して測る
    # 確認の測定範囲は、指示した値が入るように広げる
    floor, ceiling = pitch_floor, pitch_ceiling
    if f0 is not None:
        goal = res.pitch_target[:, 1]
        floor, ceiling = min(floor, 0.8 * goal.min()), max(ceiling, 1.25 * goal.max())
    if reference is None:
        reference = f0_track(x, fs, pitch_floor, pitch_ceiling)
        source_of_reference = "measured"
    else:
        source_of_reference = "given"
    chk = verify(y, fs, x.size / fs, reference, f0, duration, tol, floor, ceiling)
    return {**row, "output_sha256": sha256_of(dst), "duration_s": len(y) / fs,
            "duration_error_ms": chk.duration_error_ms, "reference": source_of_reference,
            "target_hz": chk.target_hz, "measured_hz": chk.measured_hz,
            "f0_bias_st": chk.f0_bias_st, "f0_median_st": chk.f0_median_st,
            "f0_p95_st": chk.f0_p95_st, "lost_voiced": chk.lost_voiced,
            "peak_dbfs": peak_dbfs(y), "rms_dbfs": rms_dbfs(y), "dc_offset": float(np.mean(y)),
            "status": chk.status, "reasons": "; ".join(chk.reasons)}
