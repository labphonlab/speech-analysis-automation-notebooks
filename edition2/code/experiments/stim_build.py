"""第15章の刺激セットを作り、台帳・検査の結果・聴き取りの記入表を書き出す。

使い方: edition2/code/ で
  python3 experiments/stim_build.py --out 出力先
  （聴き取りの記入表 出力先/listening/sheet.csv を埋めてから）
  python3 experiments/stim_build.py --out 出力先 --finalize
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import stimuli  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_rows(out):
    """台帳を読み直す。数の列は数に戻す。"""
    with open(out / "ledger.csv", newline="", encoding="utf-8") as fh:
        lines = [ln for ln in fh if not ln.startswith("# ")]
    rows = list(csv.DictReader(lines))
    for r in rows:
        for k in ("value", "measured", "duration_s", "onset_s", "region_t1", "region_t2"):
            r[k] = float(r[k])
        for k in ("step", "n_steps", "fs"):
            r[k] = int(r[k])
        if r.get("n_bursts"):
            r["n_bursts"] = int(r["n_bursts"])
        else:
            r.pop("n_bursts", None)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=str(HERE / "stim_spec.yaml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--finalize", action="store_true", help="記入表を取り込んで刺激リストを書く")
    args = ap.parse_args()
    out = Path(args.out)
    spec = stimuli.load_spec(args.spec)
    if args.finalize:
        rows = load_rows(out)
        if not rows or any(r["spec_fingerprint"] != stimuli.settings_fingerprint(spec) for r in rows):
            raise SystemExit("設定と刺激台帳が一致しません。生成時の --spec を指定してください。")
        problems = stimuli.inspect(rows, out, spec)
        if problems:
            for problem in problems:
                print(*problem, file=sys.stderr)
            raise SystemExit("刺激の再検査が通りません。提示用リストの書き出しを中止します。")
        key = json.loads((out / "listening_key.json").read_text(encoding="utf-8"))
        try:
            rows = stimuli.merge_listening(rows, out / "listening" / "sheet.csv", key)
            n = stimuli.write_stimulus_list(out / "stimuli.csv", rows)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        print(f"{n} 件を stimuli.csv に書いた")
        return
    rows = stimuli.build(spec, out)
    stimuli.write_ledger(out / "ledger.csv", rows, spec)
    problems = stimuli.inspect(rows, out, spec)
    print("id       指定   実測    差    状態   母音RMS  破裂")
    for r in rows:
        print(f"{r['stimulus_id']:<7} {r['value']:7.1f} {r['measured']:7.1f} {r['error']:+6.2f}"
              f"  {r['status']:<5} {r['rms_region_dbfs']:7.2f}  {r.get('n_bursts', '')}")
    print("検査の指摘:", len(problems))
    for p in problems:
        print(" ", *p)
    stimuli.listening_sheet(rows, out, seed=1)


if __name__ == "__main__":
    main()
