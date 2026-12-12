"""ヘッドホン確認の刺激（Woods ら 2017 の逆位相の方式）を作り、数値で確かめる。

  python3 code/experiments/adapt_headphone.py --out web

1試行は3つの 200 Hz の純音で、1つは 6 dB 小さい。同じ大きさの2つのうち1つは、
左右の位相を逆にする。参加者は「いちばん小さい音」を 1・2・3 で答える。
持続時間、立ち上がり、間隔は論文の値、振幅 0.3 と標本化周波数は本書の値。
出力: web/audio/hp*.wav（ステレオ）と web/headphone.js（ファイル名と正解）。
"""
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

FS = 44100
FREQ, DUR, RAMP, GAP = 200.0, 1.0, 0.1, 0.5
AMP = 0.3
KINDS = ("loud", "quiet", "anti")          # 同位相の大きい音、小さい音、逆位相


def tone(amp: float, anti: bool) -> np.ndarray:
    t = np.arange(int(DUR * FS)) / FS
    env = np.ones(t.size)
    n = int(RAMP * FS)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)
    env[:n], env[-n:] = ramp, ramp[::-1]
    y = amp * env * np.sin(2 * np.pi * FREQ * t)
    return np.stack([y, -y if anti else y], axis=1)          # 列は左、右


def trial(order: tuple[str, ...]) -> np.ndarray:
    parts = {"loud": tone(AMP, False), "quiet": tone(AMP / 2, False), "anti": tone(AMP, True)}
    silence = np.zeros((int(GAP * FS), 2))
    return np.concatenate([parts[order[0]], silence, parts[order[1]], silence, parts[order[2]]])


def write_stereo(path: Path, x: np.ndarray) -> None:
    pcm = np.round(x * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes(pcm.tobytes())


def level_db(y: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(y ** 2)))
    return 20 * np.log10(rms) if rms > 0 else float("-inf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    (args.out / "audio").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    items = []
    for k in range(6):
        order = tuple(rng.permutation(KINDS))
        path = args.out / "audio" / f"hp{k + 1}.wav"
        write_stereo(path, trial(order))
        items.append({"file": f"audio/{path.name}", "correct": str(order.index("quiet") + 1)})
    (args.out / "headphone.js").write_text(
        "const HEADPHONE = " + json.dumps(items) + ";\n"
        "if (typeof module !== 'undefined') module.exports = HEADPHONE;\n", encoding="utf-8")

    print("音     左 (dB)  右 (dB)  左右を足して2で割る (dB)")
    for kind in KINDS:
        y = tone(AMP / 2 if kind == "quiet" else AMP, kind == "anti")
        print(f"{kind:5s} {level_db(y[:, 0]):8.1f} {level_db(y[:, 1]):8.1f} "
              f"{level_db(y.mean(axis=1)):8.1f}")
    print("正解の位置:", " ".join(i["correct"] for i in items))


if __name__ == "__main__":
    main()
