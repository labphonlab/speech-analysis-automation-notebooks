"""一括処理を途中で強制終了して再開し、設定や入力を変えたときに何がやり直されるかを調べる（第11章）。

使い方: python3 experiments/batch_resume.py --out results/
        （--keep 実習用のフォルダ を付けると、コーパスと中間結果を残す）

F0 は Praat 本体の filtered autocorrelation で測る（Praat が要る）。
"""
import argparse
import csv
import filecmp
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
from batch_corpus import build_corpus                                           # noqa: E402
from speechpipe.batch import load_config, run_batch                             # noqa: E402

KILL_AFTER = 60          # この件数の F0 が保存されたら、強制終了する
STAGES = ("f0", "intensity", "table")


def write_config(base: dict, path: Path, **changes) -> Path:
    cfg = {k: dict(v) for k, v in base.items()}
    for key, value in changes.items():
        section, name = key.split("__")
        cfg[section][name] = value
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def line(name: str, rep) -> dict:
    row = {"case": name, **{f"{s}_computed": rep.counts[s]["computed"] for s in STAGES},
           **{f"{s}_reused": rep.counts[s]["reused"] for s in STAGES},
           "failed": sum(rep.counts[s]["failed"] for s in STAGES), "rows": rep.n_rows}
    print(f"{name:<28}" + "".join(
        f"  {s}={rep.counts[s]['computed']:>3}/{rep.counts[s]['reused']:>3}" for s in STAGES)
        + f"  rows={rep.n_rows}")
    return row


def kill_midway(config: Path, work: Path) -> int:
    """別のプロセスで回し、F0 の結果が KILL_AFTER 件を超えたところで SIGKILL を送る。"""
    child = subprocess.Popen([sys.executable, str(HERE), "--child", str(config)],
                             start_new_session=True,           # Praat もまとめて止めるため
                             stdout=subprocess.DEVNULL)
    while len(list((work / "f0").glob("*.json"))) < KILL_AFTER:
        if child.poll() is not None:
            raise RuntimeError("終わってしまったので、途中で止められなかった")
        time.sleep(0.01)
    os.killpg(child.pid, signal.SIGKILL)
    child.wait()
    return child.returncode


def main(out: Path, root: Path) -> None:
    config = build_corpus(root)
    base = yaml.safe_load(config.read_text(encoding="utf-8"))
    base["f0"] = {"backend": "praat_cli", "method": "filtered_ac",
                  "pitch_floor": 50, "pitch_ceiling": 500}
    base["run"] = {"workers": 1, "files_per_launch": 20}

    # 1. 止めずに最後まで回したもの（比較の基準）
    ref = write_config(base, root / "ref.yaml", paths__work="work_ref", paths__out="out_ref")
    rows = [line("uninterrupted", run_batch(load_config(ref)))]

    # 2. 途中で強制終了して、再開する
    main_cfg = write_config(base, root / "main.yaml")
    code = kill_midway(main_cfg, root / "work")
    saved = len(list((root / "work" / "f0").glob("*.json")))
    print(f"killed (returncode {code}): saved f0 = {saved}, "
          f"INCOMPLETE = {(root / 'out' / 'INCOMPLETE').exists()}, "
          f"long.csv = {(root / 'out' / 'long.csv').exists()}")
    rows.append(line("resumed", run_batch(load_config(main_cfg))))
    same = filecmp.cmp(root / "out" / "long.csv", root / "out_ref" / "long.csv", shallow=False)
    print(f"long.csv identical to uninterrupted run: {same}")

    # 3. 何も変えずにもう一度
    rows.append(line("no change", run_batch(load_config(main_cfg))))

    # 4. 設定を1つずつ変える（変えた設定は、次の行にも引き継ぐ）
    changes = {}
    for name, change in [
            ("run.files_per_launch=1", {"run__files_per_launch": 1}),
            ("table.min_valid=0.8", {"table__min_valid": 0.8}),
            ("intensity.pitch_floor=75", {"intensity__pitch_floor": 75}),
            ("f0.pitch_floor=75", {"f0__pitch_floor": 75})]:
        changes.update(change)
        cfg = write_config(base, root / "main.yaml", **changes)
        rows.append(line(name, run_batch(load_config(cfg))))

    # 5. 入力を変える
    grid = root / "textgrid" / "s01_001.TextGrid"
    grid.write_text(grid.read_text(encoding="utf-8").replace('"s"', '""'), encoding="utf-8")
    rows.append(line("1 TextGrid edited", run_batch(load_config(cfg))))
    (root / "wav" / "s01_002.wav").write_bytes((root / "wav" / "s01_003.wav").read_bytes())
    (root / "textgrid" / "s01_002.TextGrid").write_bytes(
        (root / "textgrid" / "s01_003.TextGrid").read_bytes())
    rows.append(line("1 recording replaced", run_batch(load_config(cfg))))
    (root / "wav" / "s01_004.wav").unlink()
    rows.append(line("1 wav removed", run_batch(load_config(cfg))))

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "batch_resume.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--keep")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        run_batch(load_config(args.child))
    elif args.keep:
        main(Path(args.out), Path(args.keep).resolve())
    else:
        with tempfile.TemporaryDirectory() as d:
            main(Path(args.out), Path(d).resolve())
