"""第11章の実習用の合成コーパスを作る。

使い方: python3 experiments/batch_corpus.py --out 実習用のフォルダ

8話者 × 25ファイル（各 約3秒）の WAV と TextGrid、それに config.yaml を作る。
--clean を付けなければ、一括処理で出会う不備を6件混ぜる（下の add_problems）。
音は合成音で、話者の違いは F0 の高さだけである。乱数の種は固定してある。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.synth import FS, Signal, vowel_like, write_wav                  # noqa: E402
from speechpipe.textgrid import Interval, TextGrid, Tier, write_textgrid       # noqa: E402

VOWELS = {"a": (700, 1200), "i": (300, 2200), "u": (330, 1300),
          "e": (450, 1900), "o": (450, 850)}
CONFIG = """\
paths:
  audio: wav
  textgrid: textgrid
  work: work            # 中間結果（消しても作り直せる）
  out: out              # 表と来歴
files:
  speaker_pattern: "^(?P<speaker>s[0-9]+)_"
  sample_rate: 16000
  channels: 1
f0:
  backend: parselmouth
  method: raw_ac
  pitch_floor: 75
  pitch_ceiling: 500
intensity:
  pitch_floor: 100
table:
  tier: phones
  labels: [a, i, u, e, o]
  how: median
  min_valid: 0.5
run:
  workers: 1
  files_per_launch: 50
"""


def utterance(base_f0: float, rng) -> tuple[np.ndarray, list]:
    """無音をはさんで母音と摩擦音を並べる。戻り値は (波形, [Interval, ...])。"""
    order = list(rng.permutation(list(VOWELS))) + [str(rng.choice(list(VOWELS)))]
    parts, ivs, pos = [], [], 0

    def add(x, label):
        nonlocal pos
        parts.append(x)
        ivs.append(Interval(pos / FS, (pos + x.size) / FS, label))
        pos += x.size

    def silence(dur):
        add(rng.standard_normal(int(dur * FS)) * 1e-3, "")

    silence(0.2)
    for k, v in enumerate(order):
        n = int(rng.uniform(0.2, 0.4) * FS)
        f1, f2 = VOWELS[v]
        f0 = np.linspace(base_f0 * 1.15, base_f0 * 0.9, n)
        y = vowel_like(f0, FS, formants=((f1, 80), (f2, 100), (2800, 150)))
        if v in "iu" and rng.random() < 0.25:             # 無声化した母音に見立てた雑音
            y = rng.standard_normal(n) * 0.05
        ramp = int(0.01 * FS)
        y[:ramp] *= np.linspace(0, 1, ramp)
        y[-ramp:] *= np.linspace(1, 0, ramp)
        add(0.4 * y, v)
        if k % 2 == 1:
            add(rng.standard_normal(int(0.1 * FS)) * 0.04, "s")
        silence(rng.uniform(0.05, 0.15))
    return np.concatenate(parts), ivs


def save(root: Path, stem: str, x: np.ndarray, ivs: list) -> None:
    write_wav(root / "wav" / f"{stem}.wav", Signal(x, FS, np.full(x.size, np.nan)))
    end = x.size / FS
    grid = TextGrid(0.0, end, [Tier("phones", "IntervalTier", 0.0, end, ivs)])
    write_textgrid(root / "textgrid" / f"{stem}.TextGrid", grid)


def add_problems(root: Path) -> None:
    """一括処理で出会う不備を6件作る。"""
    wav, tg = root / "wav", root / "textgrid"
    (tg / "s01_025.TextGrid").unlink()                              # TextGrid が無い
    (tg / "s02_999.TextGrid").write_bytes((tg / "s02_001.TextGrid").read_bytes())   # 音声が無い
    (wav / "s03_001.wav").write_text("not a wav file")              # 読めない
    data = (wav / "s04_002.wav").read_bytes()
    (wav / "s04_002.wav").write_bytes(data[:len(data) // 2])        # 途中で切れている
    path = tg / "s05_003.TextGrid"                                  # ラベルの後ろに空白
    path.write_text(path.read_text(encoding="utf-8").replace('"a"', '"a "'), encoding="utf-8")
    x = vowel_like(np.full(int(0.02 * FS), 120.0))                  # 20 ms しかない
    save(root, "s06_004", 0.4 * x, [Interval(0.0, x.size / FS, "a")])


def build_corpus(root, speakers: int = 8, files: int = 25, problems: bool = True,
                 seed: int = 11) -> Path:
    """root にコーパスと config.yaml を作り、config.yaml のパスを返す。"""
    root = Path(root).resolve()
    (root / "wav").mkdir(parents=True, exist_ok=True)
    (root / "textgrid").mkdir(exist_ok=True)
    for s in range(1, speakers + 1):
        base = 100.0 + 20.0 * ((s - 1) % 8)
        for k in range(1, files + 1):
            rng = np.random.default_rng([seed, s, k])
            save(root, f"s{s:02d}_{k:03d}", *utterance(base, rng))
    if problems:
        add_problems(root)
    config = root / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    return config


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--clean", action="store_true", help="不備を混ぜない")
    args = ap.parse_args()
    print(build_corpus(args.out, problems=not args.clean))
