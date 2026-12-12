"""整列の評価の道具を、答えの分かっている入力で確かめる（第10章）。音声も MFA も要らない。

使い方:
  python3 experiments/align_eval_check.py
  python3 experiments/align_eval_check.py --mfa /path/to/envs/aligner/bin/mfa --keep /tmp/eval

手で作った「自動の結果」から境界を決めた量だけ動かして「基準」を作り、付属コードが同じ量を
返すかを見る。--mfa を付けると、同じ2つの TextGrid を mfa compare_alignments にも渡す。
"""
import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.align import (boundary_rows, evaluate_boundaries, mfa_env,       # noqa: E402
                              read_mfa_boundaries, shift_boundaries)
from speechpipe.textgrid import Interval, TextGrid, Tier, write_textgrid          # noqa: E402

PHONES = [(0.00, ""), (0.20, "bʲ"), (0.27, "i"), (0.36, "ɾ"), (0.40, "ɯ"), (0.48, ""),
          (0.70, "t"), (0.76, "o"), (0.90, "")]
WORDS = [(0.00, ""), (0.20, "ビル"), (0.48, ""), (0.70, "と"), (0.90, "")]
END = 1.00
SHIFTS = {0.20: -15, 0.36: +10, 0.76: +40}     # 基準 = 自動 + この量（ms）


def tier(name, starts):
    ends = [t for t, _ in starts[1:]] + [END]
    return Tier(name, "IntervalTier", 0.0, END,
                [Interval(a, b, x) for (a, x), b in zip(starts, ends)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mfa", help="mfa の実行ファイル")
    ap.add_argument("--keep", help="TextGrid と MFA の出力を残すフォルダ")
    args = ap.parse_args()
    work = Path(args.keep or tempfile.mkdtemp())

    auto = TextGrid(0.0, END, [tier("words", WORDS), tier("phones", PHONES)])
    ref = shift_boundaries(auto, SHIFTS)
    ref.tier("phones").items[1].text = "b"        # 基準を付けた人は b と書いた、という想定
    for name, tg in (("reference", ref), ("auto", auto)):
        (work / name / "S01").mkdir(parents=True, exist_ok=True)
        write_textgrid(work / name / "S01" / "demo.TextGrid", tg)

    for label, mapping in (("対応表なし", None), ("対応表あり", {"bʲ": "b"})):
        rows = boundary_rows(ref, auto, mapping=mapping)
        print(f"== {label}")
        for r in rows:
            print(f"{r['left'] or '-':>2}|{r['right'] or '-':<2} 基準 {r['ref_s']:.3f}  "
                  f"差（自動−基準） {r['diff_ms']:+6.1f} ms")
        s = evaluate_boundaries(rows)
        print(f"n={s['n']} 対応なし={s['n_missing']} 平均={s['mean_signed_ms']:+.1f} "
              f"絶対値の中央値={s['median_abs_ms']:.1f} 20ms内={s['within_20ms_pct']:.1f}%")

    if not args.mfa:
        return
    (work / "map.yaml").write_text("bʲ: b\n", encoding="utf-8")
    for name, extra in (("plain", []), ("mapped", ["--custom_mapping_path", str(work / "map.yaml")])):
        out = work / f"mfa_{name}"
        subprocess.run([args.mfa, "compare_alignments", str(work / "reference"), str(work / "auto"),
                        str(out), "--clean", "--temporary_directory", str(work / "tmp"), *extra],
                       env=mfa_env(args.mfa, work / "mfa_root"), check=True, capture_output=True)
        with open(out / "alignment_reference_evaluation.csv", encoding="utf-8", newline="") as f:
            u = next(csv.DictReader(f))
        print(f"== mfa compare_alignments ({name})")
        print("reference_phone_count", u["reference_phone_count"],
              " alignment_score", u["alignment_score"], " phone_error_rate", u["phone_error_rate"])
        for r in read_mfa_boundaries(out / "alignment_reference_evaluation_boundaries.csv"):
            if r["diff_ms"]:
                print(f"{r['previous_reference_phone']}|{r['following_reference_phone']} "
                      f"boundary_error {r['boundary_error']}  自動−基準 {r['diff_ms']:+.1f} ms")


if __name__ == "__main__":
    main()
