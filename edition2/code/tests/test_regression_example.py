"""第18章の回帰テストの例（対象は experiments/review_f0_table.py）。

EXPECTED は正解ではなく、下の ENGINE で一度出して中身を確かめた出力である。
このテストは「前と変わった」を知らせるだけで、値が正しいかは判定しない。
期待値を作り直すときは python3 tests/test_regression_example.py の出力を貼り、
変えた理由と日付を書き添える。
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import review_f0_table as rt  # noqa: E402

from speechpipe.synth import f0_test_signal, write_wav  # noqa: E402
from speechpipe.textgrid import Interval, TextGrid, Tier, write_textgrid  # noqa: E402

ENGINE = "parselmouth 0.4.7 (Praat 6.1.38)"
KINDS = ["fall", "glide", "noisy10"]
BOUNDS = [0.0, 0.12, 0.24, 0.30, 0.40, 0.90, 1.30]       # 区間の境界（s）
LABELS = ["", "edge", "", "short", "", "long"]

# 2026-12-11 作成。(ファイル, ラベル): (状態, 有声フレーム数, 中央値 Hz)
EXPECTED = {
    ("fall", "edge"): ("有声の割合が下限未満", 4, None),
    ("fall", "short"): ("ok", 10, 215.8564),
    ("fall", "long"): ("ok", 40, 117.0508),
    ("glide", "edge"): ("有声の割合が下限未満", 3, None),
    ("glide", "short"): ("ok", 10, 114.0579),
    ("glide", "long"): ("ok", 40, 197.7865),
    ("noisy10", "edge"): ("有声の割合が下限未満", 4, None),
    ("noisy10", "short"): ("ok", 10, 149.9834),
    ("noisy10", "long"): ("ok", 40, 149.8434),
}


def current(folder):
    """固定した入力を作り直して、いまのコードの出力を EXPECTED と同じ形にする。"""
    for kind in KINDS:
        sig = f0_test_signal(kind, seed=0)
        write_wav(folder / f"{kind}.wav", sig)
        edges = BOUNDS + [sig.duration]
        items = [Interval(a, b, t) for a, b, t in zip(edges, edges[1:], LABELS + [""])]
        write_textgrid(folder / f"{kind}.TextGrid",
                       TextGrid(0, sig.duration,
                                [Tier("vowel", "IntervalTier", 0, sig.duration, items)]))
    rows, provenance = rt.f0_table(folder)
    table = {(r["file"], r["label"]): (r["status"], r["n_voiced"],
             None if np.isnan(r["f0_median_hz"]) else round(r["f0_median_hz"], 4)) for r in rows}
    return table, provenance


def test_regression(tmp_path):
    got, provenance = current(tmp_path)
    note = f"期待値のエンジン {ENGINE}、いまのエンジン {provenance['engine']}"
    assert got.keys() == EXPECTED.keys(), note
    for key, (status, n_voiced, f0) in EXPECTED.items():
        assert got[key][:2] == (status, n_voiced), f"{key}: {note}"
        want = None if f0 is None else pytest.approx(f0, abs=0.01)
        assert got[key][2] == want, f"{key}: {note}"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        table, provenance = current(Path(d))
    print(provenance["engine"])
    for key, value in table.items():
        print(f"    {key}: {value},")
