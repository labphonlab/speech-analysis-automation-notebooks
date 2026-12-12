"""音声の入っていない入力に、音声認識が何を返すかを調べる（第10章）。

使い方: python3 experiments/align_asr_silence.py ~/.cache/whisper/tiny.pt ~/.cache/whisper/small.pt

入力はサンプルがすべて 0 の信号なので、音声を用意しなくても同じ条件を作れる。
モデルは手元の .pt ファイルをパスで指定する（このスクリプトは取得しない）。
"""
import argparse
from pathlib import Path

import numpy as np

SECONDS = [5, 10, 30, 60]
VARIANTS = [("既定", {}),
            ("logprob_threshold=None", {"logprob_threshold": None}),
            ("hallucination_silence_threshold=2",
             {"word_timestamps": True, "hallucination_silence_threshold": 2.0})]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", type=Path)
    args = ap.parse_args()
    import whisper

    print("openai-whisper", whisper.__version__)
    for path in args.models:
        if not path.is_file():
            raise SystemExit(f"model file not found: {path}")
        model = whisper.load_model(str(path), device="cpu")
        for sec in SECONDS:
            r = model.transcribe(np.zeros(16000 * sec, dtype=np.float32), language="ja", fp16=False)
            first = r["segments"][0] if r["segments"] else None
            note = "" if first is None else (f"  segments={len(r['segments'])}"
                                             f" avg_logprob={first['avg_logprob']:.2f}"
                                             f" no_speech_prob={first['no_speech_prob']:.2f}"
                                             f" last_end={r['segments'][-1]['end']:.1f}")
            print(f"{path.stem:<6} {sec:>3} s 既定: {r['text'][:30]!r}{note}")
        for label, options in VARIANTS[1:]:
            r = model.transcribe(np.zeros(16000 * 30, dtype=np.float32), language="ja",
                                 fp16=False, **options)
            print(f"{path.stem:<6}  30 s {label}: {r['text']!r}")
        r = model.transcribe(np.zeros(16000 * 30, dtype=np.float32), fp16=False)   # 言語を指定しない
        print(f"{path.stem:<6}  30 s language 指定なし: {r['language']} {r['text']!r}")


if __name__ == "__main__":
    main()
