"""Builder の実験ファイル（.psyexp）を組み立て、Coder のスクリプトに変換する（第16章）。

  /path/to/psychopy/python code/experiments/psychopy_builder.py --out build

Builder を GUI で触る代わりに、同じ中身をコードで組む。目的は二つある。
1. .psyexp が何を持っているか（部品、繰り返し、乱数の種）を、文字で確かめられるようにする。
2. .psyexp から出てくる Python のスクリプトのどこを読めばよいかを示す。GUI で作った
   .psyexp も、ここと同じ `compileScript` で変換される。

最後に、できたスクリプトの中で提示の時刻と反応に関わる行を抜き出して印字する。
画面を開かないので、実験そのものは走らせない。
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

# 抜き出して見る行の目印
MARKS = (".play(", "callOnFlip", "addData('stim.started'", "addData('resp", "seed=",
         "saveAsWideText", ".rt", "importConditions")


def build(outdir: Path, *, conditions: str = "trial_list.csv", seed: str = "2026",
          start_s: str = "0.5", keys: str = "'f','j'") -> tuple[Path, Path]:
    from psychopy import experiment
    from psychopy.experiment.routines import Routine
    from psychopy.experiment.components.sound import SoundComponent
    from psychopy.experiment.components.keyboard import KeyboardComponent
    from psychopy.experiment.loops import TrialHandler
    from psychopy.scripts import psyexpCompile

    outdir.mkdir(parents=True, exist_ok=True)
    exp = experiment.Experiment()
    exp.setExpName("ident")

    routine = Routine("trial", exp)
    exp.addRoutine("trial", routine)
    routine.append(SoundComponent(
        exp, parentName="trial", name="stim",
        sound="$sound_file",                      # 条件ファイルの列を参照する
        startType="time (s)", startVal=start_s, stopVal="",
        syncScreenRefresh=True))                  # 画面の書き換えに合わせて鳴らす
    routine.append(KeyboardComponent(
        exp, parentName="trial", name="resp", allowedKeys=keys,
        store="last key", forceEndRoutine=True,
        startType="time (s)", startVal=start_s))

    loop = TrialHandler(exp, name="trials", nReps=1, loopType="sequential",
                        conditionsFile=conditions, conditions=[], randomSeed=seed)
    exp.flow.addLoop(loop, startPos=0, endPos=-1)
    exp.flow.addRoutine(routine, 0)

    psyexp = outdir / "ident.psyexp"
    script = outdir / "ident_lastrun.py"
    exp.saveToXML(str(psyexp))
    psyexpCompile.compileScript(infile=str(psyexp), outfile=str(script))
    return psyexp, script


def show(psyexp: Path, script: Path) -> None:
    text = psyexp.read_text(encoding="utf-8")
    print(f"--- {psyexp.name}（{len(text):,} 文字）の繰り返しの設定 ---")
    for line in text.splitlines():
        if "<Param" in line and any(k in line for k in
                                    ("loopType", "conditionsFile", "nReps", "random seed")):
            print(" " + line.strip())
    lines = script.read_text(encoding="utf-8").splitlines()
    print(f"\n--- {script.name}（{len(lines):,} 行）の、時刻と反応に関わる行 ---")
    for i, line in enumerate(lines, 1):
        if any(m in line for m in MARKS) and not line.strip().startswith("#"):
            flat = re.sub(r"\s+", " ", line.strip())
            print(f" {i:>4}  {flat}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="build")
    ap.add_argument("--seed", default="2026", help="空にすると順序が再現できなくなる")
    ap.add_argument("--conditions", default="trial_list.csv")
    a = ap.parse_args()
    psyexp, script = build(Path(a.out), conditions=a.conditions, seed=a.seed)
    show(psyexp, script)


if __name__ == "__main__":
    main()
