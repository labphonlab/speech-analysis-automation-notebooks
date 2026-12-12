"""付録A の対応表を作る: 同じ命令を Parselmouth と Praat 本体の両方に当て、使えるかを調べる。

本書の各章で使う命令を、Parselmouth 0.4.7（内蔵の Praat 6.1.38）と、コマンドラインで
呼ぶ Praat 本体の両方に当てる。返った値ではなく「通るか／通らないか」を見る。
値そのものの比較は第5〜8章と `experiments/voice_commands.py` にある。

    python3 experiments/appendix_commands.py
    python3 experiments/appendix_commands.py --out results

出力は results/appendix_commands.md（本文に貼る表）。何も残さずに画面だけに出すには --out を省く。
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import parselmouth  # noqa: E402
from parselmouth.praat import call  # noqa: E402

from speechpipe.measure import find_praat  # noqa: E402
from speechpipe.provenance import environment_record  # noqa: E402
from speechpipe.synth import FS, vowel_like, write_wav, Signal  # noqa: E402

# (章, 命令, 引数の文字列, 対象)。対象は "Sound" か "Pitch"。
COMMANDS = [
    ("4", "To Spectrogram", "0.005, 5000, 0.002, 20, \"Gaussian\"", "Sound"),
    ("4", "To Spectrum", "\"yes\"", "Sound"),
    ("4", "Down to Matrix", "", "Sound"),
    ("5", "To Pitch", "0, 75, 600", "Sound"),
    ("5", "To Pitch (ac)", "0, 75, 15, \"no\", 0.03, 0.45, 0.01, 0.35, 0.14, 600", "Sound"),
    ("5", "To Pitch (raw autocorrelation)",
     "0, 75, 600, 15, \"no\", 0.03, 0.45, 0.01, 0.35, 0.14", "Sound"),
    ("5", "To Pitch (filtered autocorrelation)",
     "0, 50, 800, 15, \"no\", 0.03, 0.09, 0.5, 0.055, 0.35, 0.14", "Sound"),
    ("5", "To Pitch (cc)", "0, 75, 15, \"no\", 0.03, 0.45, 0.01, 0.35, 0.14, 600", "Sound"),
    ("5", "To Pitch (raw cross-correlation)",
     "0, 75, 600, 15, \"no\", 0.03, 0.45, 0.01, 0.35, 0.14", "Sound"),
    ("5", "To Pitch (shs)", "0.01, 50, 15, 1250, 15, 0.84, 600, 48", "Sound"),
    ("6", "To Formant (burg)", "0, 5, 5500, 0.025, 50", "Sound"),
    ("6", "To Formant (sl)", "0, 5, 5500, 0.025, 50", "Sound"),
    ("6", "To LPC (burg)", "16, 0.025, 0.005, 50", "Sound"),
    ("6", "To Spectrum (resampled)", "30", "Sound"),
    ("7", "To Intensity", "100, 0, \"yes\"", "Sound"),
    ("7", "To Harmonicity (cc)", "0.01, 75, 0.1, 1", "Sound"),
    ("8", "To TextGrid (silences)", "100, 0, -25, 0.1, 0.1, \"silent\", \"sounding\"", "Sound"),
    ("8", "Get nearest zero crossing", "1, 0.2", "Sound"),
    ("13", "Resample", "16000, 50", "Sound"),
    ("13", "Filter (pass Hann band)", "100, 0, 100", "Sound"),
    ("13", "Reduce noise", "0, 0.1, 0.025, 80, 10000, 40, -20, \"spectral-subtraction\"", "Sound"),
    ("13", "Scale intensity", "70", "Sound"),
    ("14", "To Manipulation", "0.01, 75, 600", "Sound"),
    ("14", "Change gender", "75, 600, 1.2, 0, 1, 1", "Sound"),
    ("5", "Get number of frames", "", "Pitch"),
    ("5", "Get value in frame", "1, \"Hertz\"", "Pitch"),
]

SCRIPT = """form probe
  sentence wav
endform
snd = Read from file: wav$
{select}
nocheck {command}{args}
if numberOfSelected() > 0 or 1 = 1
  appendInfoLine: "done"
endif
"""


def parselmouth_ok(snd, pitch, command: str, args: str, target: str) -> str:
    obj = snd if target == "Sound" else pitch
    try:
        if args:
            call(obj, command, *eval(f"[{args}]"))      # noqa: S307  本書の固定の文字列だけ
        else:
            call(obj, command)
        return "使える"
    except parselmouth.PraatError:
        return "使えない"


def praat_cli_ok(exe: str, wav: Path, command: str, args: str, target: str) -> str:
    import subprocess
    select = "" if target == "Sound" else ("pit = To Pitch: 0, 75, 600\n  selectObject: pit")
    body = SCRIPT.format(select=select, command=command,
                         args=(": " + args) if args else "")
    with tempfile.NamedTemporaryFile("w", suffix=".praat", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(body.replace("nocheck ", ""))
        script = fh.name
    r = subprocess.run([exe, "--utf8", "--no-pref-files", "--no-plugins", "--run",
                        script, str(wav)], capture_output=True, text=True, timeout=120)
    Path(script).unlink(missing_ok=True)
    if r.returncode == 0 and "done" in r.stdout:
        return "使える"
    return "使えない"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    versions = environment_record()
    exe = find_praat()

    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "probe.wav"
        x = 0.5 * vowel_like(np.full(int(0.6 * FS), 120.0), FS)
        write_wav(wav, Signal(x, FS, np.full(x.size, np.nan)))
        snd = parselmouth.Sound(str(wav))
        pitch = call(snd, "To Pitch", 0.0, 75.0, 600.0)
        rows = []
        for chapter, command, argstr, target in COMMANDS:
            a = parselmouth_ok(snd, pitch, command, argstr, target)
            b = praat_cli_ok(exe, wav, command, argstr, target) if exe else "（本体が無い）"
            rows.append((chapter, target, command, a, b))

    lines = [f"Parselmouth {versions.get('pkg.praat-parselmouth')}"
             f"（内蔵 Praat {versions.get('praat.bundled')}） / 本体 {versions.get('praat.cli')}",
             "",
             "| 章 | 対象 | 命令 | Parselmouth | Praat 本体 |",
             "|---|---|---|---|---|"]
    for chapter, target, command, a, b in rows:
        lines.append(f"| {chapter} | {target} | `{command}` | {a} | {b} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "appendix_commands.md").write_text(text + "\n", encoding="utf-8")
        print(f"\n→ {out / 'appendix_commands.md'}")


if __name__ == "__main__":
    main()
