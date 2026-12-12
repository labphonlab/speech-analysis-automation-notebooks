"""第18章: 誤りをわざと一つずつ入れて、どのテストが落ちるかを調べる（テストの点検）。

review_f0_table.py の関数を差し替えて、tests/ の本章のテストをそのまま呼ぶ。
ファイルは書き換えない。誤りは、この章のために著者が書いた例である。

使い方:  python3 experiments/review_mutants.py
"""
from __future__ import annotations

import inspect
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import parselmouth

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments"), str(ROOT / "tests")]
import review_f0_table as rt  # noqa: E402
import test_regression_example  # noqa: E402
import test_review_f0_table  # noqa: E402
from speechpipe.measure import F0Track  # noqa: E402

track_f0, summarize = rt.track_f0, rt.summarize_interval


def rebuilt_times(wav, s):
    """フレームの時刻を 0 から作り直す。"""
    tr = track_f0(wav, s)
    tr.times = np.arange(tr.f0.size) * s["time_step"]
    return tr


def positional_ceiling(wav, s):
    """3番目の位置引数に上限を渡す（to_pitch_ac では候補の数になる）。"""
    snd = parselmouth.Sound(str(wav))
    pitch = snd.to_pitch_ac(s["time_step"], s["pitch_floor"], int(s["pitch_ceiling"]))
    f0 = pitch.selected_array["frequency"]
    return F0Track(pitch.xs(), np.where(f0 > 0, f0, np.nan), {"engine": "-"})


def zeros_left_in(wav, s):
    """無声を 0 のままにする。"""
    tr = track_f0(wav, s)
    tr.f0 = np.nan_to_num(tr.f0)
    return tr


def zip_by_order(folder):
    """名前順に並べた2つの一覧を、先頭から組にする。"""
    folder = Path(folder)
    wavs, grids = sorted(folder.glob("*.wav")), sorted(folder.glob("*.TextGrid"))
    return [(w.stem, w, g) for w, g in zip(wavs, grids)]


def no_min_voiced(times, values, xmin, xmax, how, min_valid):
    """有声フレームの割合を確かめない。"""
    return summarize(times, values, xmin, xmax, how, 0.0)


def mean_not_median(times, values, xmin, xmax, how, min_valid):
    """中央値の指定を無視して平均する。"""
    return summarize(times, values, xmin, xmax, "mean", min_valid)


MUTANTS = {
    "1 時刻を作り直す": ("track_f0", rebuilt_times),
    "2 上限を位置で渡す": ("track_f0", positional_ceiling),
    "3 無声を 0 のまま": ("track_f0", zeros_left_in),
    "4 名前順に組にする": ("pair_files", zip_by_order),
    "5 有声の割合を見ない": ("summarize_interval", no_min_voiced),
    "6 平均を使う": ("summarize_interval", mean_not_median),
}
TESTS = [f for m in (test_review_f0_table, test_regression_example)
         for name, f in inspect.getmembers(m, inspect.isfunction) if name.startswith("test_")]


@contextmanager
def replaced(name, func):
    original = getattr(rt, name)
    setattr(rt, name, func)
    try:
        yield
    finally:
        setattr(rt, name, original)


def failed_tests():
    out = []
    for test in TESTS:
        with tempfile.TemporaryDirectory() as d:
            try:
                test(Path(d))
            except BaseException as e:   # pytest.fail は Exception の下位ではない
                if isinstance(e, KeyboardInterrupt):
                    raise
                out.append(test.__name__)
    return out


if __name__ == "__main__":
    print(f"テストは {len(TESTS)} 件。誤りが無いときに落ちる数: {len(failed_tests())}")
    for label, (name, func) in MUTANTS.items():
        with replaced(name, func):
            failed = failed_tests()
        print(f"\n{label}: {len(failed)} 件が落ちる")
        for t in failed:
            print("   ", t)
