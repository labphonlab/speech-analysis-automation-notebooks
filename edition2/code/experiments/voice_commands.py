"""強度・周期性・声質の命令が、Parselmouth と Praat 本体のどちらで使えるかを実際に試す。

同じ合成音に同じ命令を当て、返った値（または失敗）を並べる。

    python3 experiments/voice_commands.py
    python3 experiments/voice_commands.py --out results
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speechpipe.measure import BackendUnavailable, _run_praat, find_praat  # noqa: E402
from speechpipe.synth import write_wav  # noqa: E402
from speechpipe.voice import perturbed_vowel  # noqa: E402

CG = "To PowerCepstrogram: 60, 0.002, 5000, 50"
TAIL = '60, 330, 0.05, "parabolic", 0.001, 0, "Straight", "Robust"'
TO_CPP = '"parabolic", 0.001, 0, "Straight", "Robust"'
PITCH_CC = 'To Pitch (cc): 0, 75, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, 600'
PERIODS = "0, 0, 0.0001, 0.02, 1.3"
POINTS = ["pitch = " + PITCH_CC, "selectObject: snd, pitch", "points = To PointProcess (cc)"]
CPPOBJ = f'To CPP: 60, 330, 5000, 0.002, 50, "no", 0.01, 0.001, {TO_CPP}'

# （表の見出し, 前準備の行, 値を返す行）。値を返す行が None なら、作れるかどうかだけを見る
CASES = [
    ("Sound: Get intensity (dB)", [], "Get intensity (dB)"),
    ("Intensity: Get mean", ["To Intensity: 100, 0, \"yes\""], 'Get mean: 0, 0, "energy"'),
    ("To Harmonicity (cc) の平均", ["To Harmonicity (cc): 0.01, 75, 0.1, 1.0"], "Get mean: 0, 0"),
    ("To Harmonicity (ac) の平均", ["To Harmonicity (ac): 0.01, 75, 0.1, 4.5"], "Get mean: 0, 0"),
    ("Sound & Pitch: To PointProcess (cc)", POINTS, "Get number of points"),
    ("Get jitter (local)", POINTS, f"Get jitter (local): {PERIODS}"),
    ("Get shimmer (local)", POINTS + ["selectObject: snd, points"],
     f"Get shimmer (local): {PERIODS}, 1.6"),
    ("To PowerCepstrogram → Get CPPS（平滑化あり）", [CG],
     f'Get CPPS: "no", 0.01, 0.001, {TAIL}'),
    ("To PowerCepstrogram → Get CPPS（平滑化なし）", [CG], f'Get CPPS: "no", 0, 0, {TAIL}'),
    ("PowerCepstrogram: Smooth", [CG, "Smooth: 0.02, 0.001"], None),
    ("PowerCepstrum (slice): Get peak prominence", [CG, "To PowerCepstrum (slice): 0.5"],
     'Get peak prominence: 60, 330, "parabolic", 0.001, 0, "Straight", "Robust"'),
    ("Sound: To CPP", [CPPOBJ], None),
    ("PowerCepstrogram: To CPP", [CG, f'To CPP: "no", 0.01, 0.001, 60, 330, {TO_CPP}'], None),
    ("CPP: Get value in frame", [CPPOBJ], "Get value in frame: 100"),
    ("CPP: Get mean", [CPPOBJ], "Get mean: 0, 0"),
    ("To Pitch (filtered autocorrelation)",
     ['To Pitch (filtered autocorrelation): 0, 50, 800, 15, "no", 0.03, 0.09, 0.5, 0.055, 0.35, 0.14'],
     "Count voiced frames"),
    ("To Pitch (raw cross-correlation)",
     ['To Pitch (raw cross-correlation): 0, 75, 600, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14'],
     "Count voiced frames"),
]


def run_praat7(wav, prep, query):
    body = list(prep) + ([f"x = {query}", 'appendInfoLine: "v", tab$, x'] if query
                         else ['appendInfoLine: "v", tab$, "ok"'])
    try:
        out, _ = _run_praat(find_praat(), body, str(wav))
    except BackendUnavailable:
        return "使えない"
    return fmt(out.strip().split("\t")[-1])


def run_parselmouth(wav, prep, query):
    import parselmouth
    from parselmouth.praat import run
    body = ["snd = selected()"] + list(prep) + (
        [f"x = {query}", "writeInfoLine: x"] if query else ['writeInfoLine: "ok"'])
    try:
        _, out = run(parselmouth.Sound(str(wav)), "\n".join(body), capture_output=True)
    except parselmouth.PraatError:
        return "使えない"
    return fmt(out.strip())


def frame_mean(wav, prep):
    """CPP オブジェクトのフレーム値を自分で平均する（Get mean が使えないため）。"""
    body = list(prep) + ["n = Get number of frames", "s = 0", "k = 0",
                         "for i to n", "  v = Get value in frame: i",
                         "  if v <> undefined", "    s = s + v", "    k = k + 1", "  endif",
                         "endfor", 'appendInfoLine: "v", tab$, s / k']
    out, _ = _run_praat(find_praat(), body, str(wav))
    return fmt(out.strip().split("\t")[-1])


def cpp_routes(wav):
    """平滑化した CPPS を、4つの経路で出して比べる（Praat 本体）。"""
    smooth = "0.01, 0.001"
    routes = [
        ("PowerCepstrogram: Get CPPS（0.01 s, 0.001 s）",
         run_praat7(wav, [CG], f'Get CPPS: "no", {smooth}, {TAIL}')),
        ("Sound: To CPP（同じ平滑化）→ フレームの平均", frame_mean(wav, [CPPOBJ])),
        ("PowerCepstrogram: To CPP（同じ平滑化）→ フレームの平均",
         frame_mean(wav, [CG, f'To CPP: "no", {smooth}, 60, 330, {TO_CPP}'])),
        ("PowerCepstrogram: Smooth → To CPP → フレームの平均",
         frame_mean(wav, [CG, "Smooth: 0.01, 0.001", f'To CPP: "no", 0, 0, 60, 330, {TO_CPP}'])),
        ("（参考）Get CPPS、平滑化なし", run_praat7(wav, [CG], f'Get CPPS: "no", 0, 0, {TAIL}')),
    ]
    return ["", "| 経路（Praat 本体） | 値 (dB) |", "|---|---|"] + [f"| {a} | {b} |" for a, b in routes]


def fmt(text):
    if "undefined" in text:
        return "undefined"
    if text == "ok":
        return "作れる"
    v = float(text.split()[0])
    return f"{v:.4g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="Markdown を書くフォルダ")
    args = ap.parse_args()
    import parselmouth
    lines = [f"| 命令 | Parselmouth {parselmouth.__version__}（Praat {parselmouth.PRAAT_VERSION}） "
             "| Praat 本体 |", "|---|---|---|"]
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        write_wav(wav, perturbed_vowel(jitter=0.005, shimmer=0.03, hnr_db=25, seed=1))
        for label, prep, query in CASES:
            lines.append(f"| {label} | {run_parselmouth(wav, prep, query)} "
                         f"| {run_praat7(wav, prep, query)} |")
        lines += cpp_routes(wav)
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        Path(args.out, "voice_commands.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
