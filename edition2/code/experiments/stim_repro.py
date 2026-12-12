"""第15章: 同じ設定から同じ音ができるかを、ハッシュ値で確かめる。

使い方: edition2/code/ で python3 experiments/stim_repro.py
刺激セットは一時フォルダに作って消す。Praat 本体が無ければ、その比較は飛ばす。
"""
import copy
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import stimuli  # noqa: E402
from speechpipe.measure import find_praat  # noqa: E402

HERE = Path(__file__).resolve().parent
CHILD = ("import json, sys; sys.path.insert(0, sys.argv[1]); "
         "from speechpipe import stimuli; "
         "print(json.dumps(stimuli.build(stimuli.load_spec(sys.argv[2]), sys.argv[3])))")


def report(label, a, b):
    audio = stimuli.compare_builds(a, b)
    ha = {r["stimulus_id"]: r["output_sha256"] for r in a}
    files = [r["stimulus_id"] for r in b if ha[r["stimulus_id"]] != r["output_sha256"]]
    print(f"{label:<22} 音が違う {len(audio):2d}/{len(a)}  ファイルが違う {len(files):2d}"
          f"  {' '.join(audio[:8])}{' ...' if len(audio) > 8 else ''}")


def wav_header(folder):
    """同じ標本値を 1.1 秒あけて2回書き、ファイルの中身を比べる。"""
    x = 0.3 * np.sin(np.arange(1600) / 10)
    for subtype in ("PCM_16", "FLOAT"):
        sf.write(str(folder / "p.wav"), x, 16000, subtype=subtype)
        time.sleep(1.1)
        sf.write(str(folder / "q.wav"), x, 16000, subtype=subtype)
        same_file = (folder / "p.wav").read_bytes() == (folder / "q.wav").read_bytes()
        same_audio = stimuli.audio_hash(folder / "p.wav") == stimuli.audio_hash(folder / "q.wav")
        print(f"{subtype:<7} ファイルが同じ {same_file}  標本値が同じ {same_audio}")


def main():
    spec_path = HERE / "stim_spec.yaml"
    spec = stimuli.load_spec(spec_path)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        wav_header(d)
        first = stimuli.build(spec, d / "a")
        report("同じプロセスで2回目", first, stimuli.build(spec, d / "b"))
        r = subprocess.run([sys.executable, "-c", CHILD, str(HERE.parent), str(spec_path),
                            str(d / "c")], capture_output=True, text=True, check=True)
        report("別のプロセス", first, json.loads(r.stdout))

        free = copy.deepcopy(spec)
        free["seed"] = None
        report("種を固定しない2回", stimuli.build(free, d / "d"), stimuli.build(free, d / "e"))

        if find_praat():
            other = copy.deepcopy(spec)
            other["backend"] = "praat_cli"
            report("Praat 本体で操作", first, stimuli.build(other, d / "f"))
        print("設定の指紋:", first[0]["spec_fingerprint"])


if __name__ == "__main__":
    main()
