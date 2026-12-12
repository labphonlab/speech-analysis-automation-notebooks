"""第18章: 生成されたコードに起こりうる誤りを、実行して確かめる。

誤りのコードは、この章のために著者が書いた例である。特定の AI の出力ではない。

使い方:  python3 experiments/review_failures.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.measure import find_praat, measure_f0, praat_version  # noqa: E402
from speechpipe.synth import Signal, f0_test_signal, write_wav  # noqa: E402

PRAAT_SCRIPT = '''form f0
  sentence wav
endform
snd = Read from file: wav$
old = To Pitch: 0, 75, 600
selectObject: snd
raw = To Pitch (raw autocorrelation): 0, 75, 600, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14
selectObject: snd
fil = To Pitch (filtered autocorrelation): 0, 50, 800, 15, "no", 0.03, 0.09, 0.5, 0.055, 0.35, 0.14
procedure report: .name$, .obj
  selectObject: .obj
  .n = Get number of frames
  .v = Count voiced frames
  .m = Get quantile: 0, 0, 0.5, "Hertz"
  appendInfoLine: .name$, tab$, .n, tab$, .v, tab$, fixed$(.m, 3)
endproc
@report: "To Pitch", old
@report: "raw autocorrelation", raw
@report: "filtered autocorrelation", fil
'''


def loose_f0(path, **extra):
    """誤りの例: 追加の引数を何でも受け取り、設定に混ぜる。"""
    s = {"pitch_floor": 75.0, "pitch_ceiling": 600.0} | extra
    pitch = parselmouth.Sound(path).to_pitch_ac(pitch_floor=s["pitch_floor"],
                                                pitch_ceiling=s["pitch_ceiling"])
    return s, int((pitch.selected_array["frequency"] > 0).sum())


def head(title):
    print(f"\n=== {title}")


def attempt(label, func):
    try:
        out = func()
    except Exception as e:
        print(f"{label}\n    {type(e).__name__}: {str(e).splitlines()[0]}")
    else:
        print(f"{label}\n    {out}")


def main(folder: Path):
    for kind in ("steady150", "glide", "fall"):
        write_wav(folder / f"{kind}.wav", f0_test_signal(kind))
    snd = parselmouth.Sound(str(folder / "steady150.wav"))

    head("存在しない引数・知らない引数")
    attempt("to_pitch(voicing_threshold=0.5)", lambda: snd.to_pitch(voicing_threshold=0.5))
    attempt("loose_f0(f0_max=100)", lambda: loose_f0(str(folder / "steady150.wav"), f0_max=100))
    attempt("measure_f0(f0_max=100)", lambda: measure_f0(folder / "steady150.wav", f0_max=100))

    head("引数の順")
    print("to_pitch(0.01, 75, 300).ceiling    =", snd.to_pitch(0.01, 75, 300).ceiling)
    print("to_pitch_ac(0.01, 75, 300).ceiling =", snd.to_pitch_ac(0.01, 75, 300).ceiling)

    head("NaN")
    f = np.array([np.nan, 150.0, 151.0, np.nan])
    nan = float("nan")
    print("(f == np.nan).sum()  =", int((f == np.nan).sum()))
    print("np.isnan(f).sum()    =", int(np.isnan(f).sum()))
    print("bool(float('nan'))   =", bool(nan))
    print("max([nan, 1.0])      =", max([nan, 1.0]))
    print("max([1.0, nan])      =", max([1.0, nan]))
    print("np.nan_to_num(f).mean() =", np.nan_to_num(f).mean())
    print("np.nanmean(f)           =", np.nanmean(f))

    head("時間軸: フレームの時刻を作り直す")
    for kind in ("steady150", "glide", "fall"):
        tr = measure_f0(folder / f"{kind}.wav", time_step=0.01, pitch_ceiling=500)
        made = np.arange(tr.f0.size) * 0.01
        meds = [np.nanmedian(tr.f0[(t >= 0.9) & (t < 1.3)]) for t in (tr.times, made)]
        print(f"{kind:10s} 最初の時刻 {tr.times[0]:.3f} s  0.9-1.3 s の中央値 "
              f"{meds[0]:.1f} -> {meds[1]:.1f} Hz")

    head("時間軸: 切り出すと時刻が 0 に戻る")
    for keep in (False, True):
        part = snd.extract_part(0.55, 0.90, preserve_times=keep)
        print(f"preserve_times={keep!s:5s}  xmin={part.xmin:.2f}  xmax={part.xmax:.2f}")

    head("前に 0.5 s の無音を足すと、フレームの位置が動く")
    glide = f0_test_signal("glide")
    for lead in (0.0, 0.5):
        x = np.concatenate([np.zeros(int(lead * glide.fs)), glide.samples])
        write_wav(folder / "lead.wav", Signal(x, glide.fs, np.full(x.size, np.nan)))
        tr = measure_f0(folder / "lead.wav", time_step=0.01, pitch_ceiling=500)
        meds = [np.nanmedian(tr.f0[(tr.times >= a + lead) & (tr.times < b + lead)])
                for a, b in ((0.30, 0.40), (0.90, 1.30))]
        print(f"lead={lead}  最初の時刻 {tr.times[0]:.3f} s  "
              f"フレーム {tr.f0.size}  中央値 {meds[0]:.2f} {meds[1]:.2f} Hz")

    head("版の命令: Parselmouth の中の Praat " + parselmouth.PRAAT_VERSION)
    attempt('call(snd, "To Pitch (raw autocorrelation)", ...)',
            lambda: call(snd, "To Pitch (raw autocorrelation)", 0.0, 75, 600, 15, False,
                         0.03, 0.45, 0.01, 0.35, 0.14))

    praat = find_praat()
    if praat:
        head("版の命令: " + praat_version(praat))
        script = folder / "old.praat"
        script.write_text(PRAAT_SCRIPT, encoding="utf-8")
        for kind in ("steady150", "glide"):
            r = subprocess.run([praat, "--utf8", "--run", str(script), str(folder / f"{kind}.wav")],
                               capture_output=True, text=True, timeout=60, check=True)
            print(f"{kind}（命令、フレーム数、有声フレーム数、中央値 Hz）")
            print("    " + r.stdout.strip().replace("\n", "\n    "))

    head(f"版の変化: pandas {pd.__version__}")
    df = pd.DataFrame({"f0": [120.0, 480.0, 130.0]})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df["f0"][df["f0"] > 400] = np.nan          # 古い書き方
        print("連鎖した代入のあと", df["f0"].tolist(), [type(w.message).__name__ for w in caught])
    df.loc[df["f0"] > 400, "f0"] = np.nan
    print("loc で代入したあと", df["f0"].tolist())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        main(Path(d))
