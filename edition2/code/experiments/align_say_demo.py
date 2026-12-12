"""音声認識の下書きから強制アライメントまでの手順を、読み上げ音声で動かす（第10章。macOS 専用）。

使い方:
  python3 experiments/align_say_demo.py --work /tmp/align_demo \\
      --mfa /path/to/envs/aligner/bin/mfa \\
      --dictionary ~/Documents/MFA/pretrained_models/dictionary/japanese_mfa.dict \\
      --model ~/Documents/MFA/pretrained_models/acoustic/japanese_mfa.zip \\
      [--whisper ~/.cache/whisper/small.pt] [--repeat 3]

macOS の say で作った合成音声は、手順が動くことを確かめるためのもので、境界の精度の
評価には使えない。出力先は --work だけである。
--repeat を付けると、同じ入力を何回か整列して、境界が回によって動くかを数える
（モデルの設定のままと、dither: 0 の両方。時間を短くするために、使う語だけの辞書を作る）。
"""
import argparse
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.align import (corpus_report, pronunciations, run_align,          # noqa: E402
                              transcribe_draft, unknown_intervals, write_corpus, write_draft)
from speechpipe.intervals import compare_boundaries                               # noqa: E402
from speechpipe.textgrid import read_textgrid                                     # noqa: E402

VOICE = "Kyoko"
ITEMS = [("s1", "ビルと　いいます。", "ビル と いいます"),
         ("s2", "ビールと　いいます。", "ビール と いいます"),
         ("s3", "過去と　いいます。", "過去 と いいます"),
         ("s4", "括弧と　いいます。", "括弧 と いいます"),
         ("s5", "雨の上がった朝、台所の窓を開けると、ひんやりした風が入ってきた。",
          "雨 の 上がった 朝 台所 の 窓 を 開ける と ひんやり した 風 が 入って き た"),
         ("s6", "やかんに水を入れて火にかけ、パンを二枚切る。",
          "やかん に 水 を 入れて 火 に かけ パン を 二 枚 切る")]


def make_audio(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, sentence, _ in ITEMS:
        path = folder / f"{name}.wav"
        subprocess.run(["say", "-v", VOICE, "-o", str(path), "--data-format=LEI16@16000",
                        sentence], check=True)
        if sf.info(path).frames == 0:
            raise SystemExit(
                f"{path.name}: 読み上げ音声が空です。macOSの読み上げが使える環境で、"
                "新しい作業フォルダを指定して実行してください。"
            )
        paths.append(path)
    return paths


def show(textgrid: Path):
    tg = read_textgrid(textgrid)
    for t in tg.tiers:
        print(f"-- {textgrid.stem} {t.name}")
        print("  ".join(f"{i.xmin:.2f}-{i.xmax:.2f} {i.text or '（空）'}" for i in t.items))


def differences(a: Path, b: Path) -> tuple[int, int, float, int]:
    """(動いた境界, 比べた境界, 差の絶対値の最大 ms, 音素の並びが違うファイル)。"""
    moved = total = relabeled = 0
    largest = 0.0
    for name, _, _ in ITEMS:
        ta, tb = (read_textgrid(p / "S01" / f"{name}.TextGrid").tier("phones") for p in (a, b))
        relabeled += [i.text for i in ta.items] != [i.text for i in tb.items]
        d = np.abs(compare_boundaries(ta, tb).diffs_ms)
        moved += int((d > 0.5).sum())
        total += d.size
        largest = max(largest, float(d.max()))
    return moved, total, largest, relabeled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--mfa", required=True)
    ap.add_argument("--dictionary", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--whisper", type=Path)
    ap.add_argument("--repeat", type=int, default=0)
    args = ap.parse_args()
    if platform.system() != "Darwin":
        raise SystemExit("this script needs the macOS 'say' command")
    work = args.work.resolve()
    if (work / "corpus").exists():
        raise SystemExit(f"{work} already has a corpus; give a new --work folder")
    audio = make_audio(work / "say")
    print(f"macOS {platform.mac_ver()[0]}, voice {VOICE}")

    if args.whisper:
        rows, prov = transcribe_draft(audio, args.whisper)
        write_draft(work / "drafts.csv", rows)
        print(prov["engine"], prov["model"], prov["model_sha256"][:12])
        for r in rows:
            print(f"{r['file']}  {r['asr_text']}")

    # words はこのスクリプトが用意した分かち書き。実際の研究では、人が下書きを直して埋める
    rows = [{"speaker": "S01", "audio": str(p), "words": w, "checked": "demo"}
            for p, (_, _, w) in zip(audio, ITEMS)]
    write_corpus(rows, work / "corpus")
    report = corpus_report(work / "corpus", args.dictionary)
    print(f"files={report['files']}  辞書に無い語={list(report['oov'])}")

    (work / "dither0.yaml").write_text("dither: 0\n", encoding="utf-8")
    prov = run_align(args.mfa, work / "corpus", args.dictionary, args.model, work / "aligned",
                     work / "tmp", root=work / "mfa_root", config=work / "dither0.yaml")
    m = prov["model"]
    print(f"MFA {prov['mfa_version']}  model {m['file']} v{m['version']} ({m['train_date']}) "
          f"dither(meta)={m['dither']}  missing={prov['missing']}")
    for name in ("s1", "s5"):
        show(work / "aligned" / "S01" / f"{name}.TextGrid")
    spn = {n: unknown_intervals(work / "aligned" / "S01" / f"{n}.TextGrid") for n, _, _ in ITEMS}
    print("spn:", {n: v for n, v in spn.items() if v})

    if args.repeat > 1:
        words = {w for _, _, text in ITEMS for w in text.split()}
        found = pronunciations(args.dictionary, words)
        small = work / "small.dict"
        small.write_text("".join(f"{w}\t{p}\n" for w, ps in found.items() for p in ps),
                         encoding="utf-8")
        for label, config in (("モデルの設定のまま", None), ("dither: 0", work / "dither0.yaml")):
            runs = []
            for k in range(args.repeat):
                out = work / f"repeat_{'model' if config is None else 'zero'}_{k}"
                run_align(args.mfa, work / "corpus", small, args.model, out, work / "tmp",
                          root=work / "mfa_root", config=config)
                runs.append(out)
            for k, other in enumerate(runs[1:], 2):
                moved, total, largest, relabeled = differences(runs[0], other)
                print(f"{label}: 1回目と{k}回目  動いた境界 {moved}/{total}  最大 {largest:.0f} ms"
                      f"  音素の並びが違うファイル {relabeled}")


if __name__ == "__main__":
    main()
