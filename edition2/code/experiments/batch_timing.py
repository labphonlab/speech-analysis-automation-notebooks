"""並列化と Praat の起動回数が、かかる時間をどう変えるかを測る（第11章）。

使い方: python3 experiments/batch_timing.py --out results/ [--repeats 5]

時間は機械とそのときの負荷で変わる。条件は繰り返しの中で交互に回し、中央値を取る。
1. 同じ仕事を、1つの Python の中で順に回す場合と、作業プロセス 2・4・8 個に分ける場合
2. Praat 本体を、1ファイルごとに起動する場合と、1回の起動でまとめて回す場合
3. 棚卸し（ヘッダと長さの確認）と内容のハッシュにかかる時間
"""
import argparse
import csv
import os
import platform
import statistics
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
from batch_corpus import build_corpus                                           # noqa: E402
from speechpipe import batch, measure                                           # noqa: E402
from speechpipe.textgrid import read_textgrid                                   # noqa: E402

WORKERS = [1, 2, 4, 8]          # 1 は作業プロセスを作らない
PER_LAUNCH = [1, 10, 100]


def check(wav: str) -> None:
    batch.check_textgrid(read_textgrid(wav.replace("/wav/", "/textgrid/")
                                          .replace(".wav", ".TextGrid")))


def f0(wav: str) -> None:
    measure.measure_f0(wav)


def formants(wav: str) -> None:
    measure.measure_formants(wav)


def timed(task, files: list, workers: int) -> tuple[float, float]:
    """(経過時間, この Python が使った CPU 時間)。作業プロセスの CPU 時間は含まない。"""
    t0, c0 = time.perf_counter(), time.process_time()
    if workers == 1:
        for f in files:
            task(f)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(task, files))
    return time.perf_counter() - t0, time.process_time() - c0


def main(out: Path, root: Path, repeats: int) -> None:
    build_corpus(root, problems=False)                       # 200 件
    files = [str(p) for p in sorted((root / "wav").glob("*.wav"))]
    times: dict = {}
    load = [os.getloadavg()[0]]

    def add(key, value):
        times.setdefault(key, []).append(value)

    for task in (check, f0, formants):                       # 1回目の読み込みは数えない
        task(files[0])
    for _ in range(repeats):
        for task, n in ((check, 200), (f0, 8), (f0, 200), (formants, 200), (formants, 800)):
            for w in WORKERS:
                wall, cpu = timed(task, (files * 4)[:n], w)   # 800 件は同じ200件を4回
                add(("parallel", task.__name__, n, "workers", w), wall)
                if w == 1:
                    add(("cpu_per_wall", task.__name__, n, "workers", w), cpu / wall)
        for k in PER_LAUNCH:
            t0 = time.perf_counter()
            batch.praat_f0_batch(files[:100], "filtered_ac", files_per_launch=k)
            add(("praat", "filtered_ac", 100, "files_per_launch", k), time.perf_counter() - t0)
        t0 = time.perf_counter()
        for f in files:
            batch._wav_header(Path(f))
        add(("inventory", "wav_header", 200, "-", 1), time.perf_counter() - t0)
        t0 = time.perf_counter()
        for f in files:
            batch.file_hash(f)
        add(("inventory", "sha256", 200, "-", 1), time.perf_counter() - t0)
        load.append(os.getloadavg()[0])

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "batch_timing.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# platform,{platform.platform()}\n# cpu_count,{os.cpu_count()}\n"
                 f"# praat,{measure.praat_version(measure.find_praat())}\n"
                 f"# load_average_1min,{min(load):.1f} - {max(load):.1f}\n")
        w = csv.writer(fh)
        w.writerow(["group", "task", "files", "setting", "value", "median_s", "min_s", "max_s"])
        for key, v in times.items():
            w.writerow([*key, f"{statistics.median(v):.4f}", f"{min(v):.4f}", f"{max(v):.4f}"])
    print((out / "batch_timing.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        main(Path(args.out), Path(d).resolve(), args.repeats)
