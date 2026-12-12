"""同じ反応の列を、3つの実装に与えて推定値を比べる。

  python3 code/experiments/adapt_crosscheck.py --psychopy /path/to/psychopy-env/bin/python

speechpipe/adaptive.py（Python）、experiments/adapt_quest.js（node）、
PsychoPy の QuestHandler（--psychopy で、PsychoPy が入った Python を指定したとき）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from speechpipe.adaptive import Quest, run_session  # noqa: E402

JS = """
const Q = require(process.argv[1]);
const d = JSON.parse(require("fs").readFileSync(0, "utf8"));
const q = Q.createQuest(d.guess, d.sd);
console.log(JSON.stringify(d.history.map(([x, r]) => { q.update(x, r); return q.mean(); })));
"""

PSYCHOPY = """
import json, sys
from psychopy import data, logging
logging.console.setLevel(logging.CRITICAL)
d = json.load(sys.stdin)
h = data.QuestHandler(d["guess"], d["sd"], pThreshold=0.75, nTrials=len(d["history"]),
                      method="mean", beta=3.5, delta=0.01, gamma=0.5, grain=0.01)
out = []
for (x, r), _ in zip(d["history"], h):
    h.addResponse(r, intensity=x)
    out.append(float(h.mean()))
print(json.dumps(out))
"""


def run(command: list[str], payload: str) -> np.ndarray:
    done = subprocess.run(command, input=payload, capture_output=True, text=True, check=True)
    return np.array(json.loads(done.stdout.strip().splitlines()[-1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psychopy", help="PsychoPy が入った Python の実行ファイル")
    ap.add_argument("--sessions", type=int, default=20)
    args = ap.parse_args()
    levels = np.log10(np.geomspace(0.05, 4.0, 16))
    guess, sd = 0.0, 0.5
    rng = np.random.default_rng(0)
    worst = {"JavaScript": 0.0, "PsychoPy": 0.0}
    for _ in range(args.sessions):
        quest = Quest(guess, sd)
        true = float(rng.uniform(np.log10(0.1), np.log10(2.0)))
        trials = run_session(quest, 40, rng, true_threshold=true, levels=levels)
        mine = np.array([t["estimate"] for t in trials])
        payload = json.dumps({"guess": guess, "sd": sd, "history": quest.history})
        if shutil.which("node"):
            other = run(["node", "-e", JS, str(HERE / "adapt_quest.js")], payload)
            worst["JavaScript"] = max(worst["JavaScript"], float(np.abs(mine - other).max()))
        if args.psychopy:
            other = run([args.psychopy, "-B", "-c", PSYCHOPY], payload)
            worst["PsychoPy"] = max(worst["PsychoPy"], float(np.abs(mine - other).max()))
    print(f"{args.sessions} 人 x 40 試行。各試行後の推定値の差の最大（log10 半音）")
    if shutil.which("node"):
        print(f"  JavaScript: {worst['JavaScript']:.1e}")
    if args.psychopy:
        print(f"  PsychoPy QuestHandler: {worst['PsychoPy']:.1e}")


if __name__ == "__main__":
    main()
