"""Coder で書いた2件強制選択の同定課題（第16章）。対面の実験室で使う。

準備（測定の環境の python でよい）:
  python3 code/experiments/psychopy_task.py prepare --stimuli stim/stimuli.csv \
      --out run --reps 6 --seed 2026

実行（PsychoPy の環境の python）:
  /path/to/psychopy/python code/experiments/psychopy_task.py run --dir run \
      --participant p01 --onset-offset-ms 16.7 --onset-basis reported_latency

設計の要点:
- 刺激は実験の前に全部読み込む。試行中に Sound を作らない。
- PTB で、選択肢を出す flip の前に `play(when=win)` で音を予約する。
- 反応時間は画面の書き換えからの時間である。音が耳に届くまでの遅れは
  `--onset-offset-ms` で与え、`rt_from_onset_s` の列に直して残す。測っていなければ 0 と
  `unknown` を書き、補正しない。
- 反応の無い試行も1行残す。行を消さない。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speechpipe.perception import (Assignment, TrialPlan, build_trials,  # noqa: E402
                                   read_stimulus_list, write_trial_list)

RESULT_COLUMNS = ("participant", "trial_index", "block", "stimulus_id", "sound_file",
                  "continuum", "step", "n_steps", "level_value", "measured_value",
                  "key_left", "key_right", "key", "rt_s", "rt_from_onset_s",
                  "rt_basis", "rt_onset_offset_ms", "scheduled_flip_s", "status")


# ---------------------------------------------------------------- 準備

def prepare(stimuli: Path, outdir: Path, *, reps: int, seed: int, n_blocks: int,
            swap: bool) -> int:
    rows = read_stimulus_list(stimuli)
    plan = build_trials(rows, reps=reps, seed=seed, n_blocks=n_blocks,
                        assignment=Assignment(swap=swap))
    outdir.mkdir(parents=True, exist_ok=True)
    n = write_trial_list(outdir / "trial_list.csv", plan)
    (outdir / "stimuli_from.json").write_text(
        json.dumps({"stimulus_list": str(stimuli), "n_stimuli": len(rows)},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return n


def read_trial_list(path) -> TrialPlan:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["trial_index"] = int(r["trial_index"])
        r["block"] = int(r["block"])
        r["step"] = int(r["step"])
    meta = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
    return TrialPlan(rows, meta["seed"], meta["n_blocks"], meta)


# ---------------------------------------------------------------- 実行

def run(folder: Path, *, participant: str, onset_offset_ms: float, onset_basis: str,
        device: str | None, iti_s: float, screen: int) -> Path:
    from psychopy import core, visual
    from psychopy.hardware import keyboard
    from psychopy.hardware.speaker import SpeakerDevice
    from psychopy.sound.backend_ptb import SoundPTB

    plan = read_trial_list(folder / "trial_list.csv")
    sounds_from = Path(json.loads((folder / "stimuli_from.json").read_text())["stimulus_list"])
    speaker = SpeakerDevice(name=device, latencyClass=1) if device else None

    # 刺激は先に全部読み込む
    cache: dict[str, object] = {}
    for row in plan.rows:
        if row["sound_file"] not in cache:
            path = sounds_from.parent / row["sound_file"]
            cache[row["sound_file"]] = SoundPTB(str(path), speaker=speaker)

    out_path = folder / f"{participant}_responses.csv"
    with (visual.Window(fullscr=True, screen=screen, units="height", color="black",
                        waitBlanking=True) as win,
          open(out_path, "w", newline="", encoding="utf-8") as fh):
        text = visual.TextStim(win, text="", height=0.08, color="white")
        kb = keyboard.Keyboard()
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        block = None
        for row in plan.rows:
            if row["block"] != block:
                if block is None:
                    text.text = "音を聞いて、聞こえたほうのキーを押してください。\n始めるにはスペースを押す。"
                else:
                    text.text = "休憩です。\n続けるにはスペースを押す。"
                block = row["block"]
                text.draw()
                win.flip()
                if kb.waitKeys(keyList=["space", "escape"])[0].name == "escape":
                    break
            snd = cache[row["sound_file"]]
            text.text = f"{row['label_left']} ({row['key_left']})".ljust(12) + \
                        f"{row['label_right']} ({row['key_right']})"
            text.draw()
            snd.stop(log=False)
            win.callOnFlip(kb.clearEvents)
            win.callOnFlip(kb.clock.reset)
            snd.play(when=win)                        # 選択肢を出す flip を目標に予約する
            flip = win.flip()
            presses = kb.waitKeys(maxWait=3.0,
                                  keyList=[row["key_left"], row["key_right"], "escape"],
                                  waitRelease=False, clear=False)
            if presses and presses[0].name == "escape":
                status = "aborted"
                key, rt = None, None
            elif presses:
                status, key, rt = "ok", presses[0].name, presses[0].rt
            else:
                status, key, rt = "no_response", None, None
            writer.writerow({
                "participant": participant, **{k: row[k] for k in
                    ("trial_index", "block", "stimulus_id", "sound_file", "continuum",
                     "step", "n_steps", "level_value", "measured_value",
                     "key_left", "key_right")},
                "key": key, "rt_s": "" if rt is None else f"{rt:.6f}",
                "rt_from_onset_s": "" if rt is None else f"{rt - onset_offset_ms / 1000:.6f}",
                "rt_basis": onset_basis, "rt_onset_offset_ms": onset_offset_ms,
                "scheduled_flip_s": f"{flip:.6f}", "status": status})
            fh.flush()
            if status == "aborted":
                snd.stop(log=False)
                break
            win.flip()
            core.wait(iti_s)
        text.text = "終わりです。ありがとうございました。"
        text.draw()
        win.flip()
        core.wait(1.5)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--stimuli", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=6)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n-blocks", type=int, default=1)
    p.add_argument("--swap", action="store_true", help="キーの左右を入れ替える")
    r = sub.add_parser("run")
    r.add_argument("--dir", required=True)
    r.add_argument("--participant", required=True)
    r.add_argument("--onset-offset-ms", type=float, default=0.0)
    r.add_argument("--onset-basis", default="unknown",
                   choices=("measured_loopback", "reported_latency", "unknown"))
    r.add_argument("--device", default=None)
    r.add_argument("--iti", type=float, default=0.8)
    r.add_argument("--screen", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "prepare":
        n = prepare(Path(a.stimuli), Path(a.out), reps=a.reps, seed=a.seed,
                    n_blocks=a.n_blocks, swap=a.swap)
        print(f"{n} 試行の trial_list.csv と trial_list.json を {a.out} に書いた")
    else:
        if a.onset_basis == "unknown" and a.onset_offset_ms:
            ap.error("--onset-basis unknown のときは --onset-offset-ms を 0 にする")
        path = run(Path(a.dir), participant=a.participant,
                   onset_offset_ms=a.onset_offset_ms, onset_basis=a.onset_basis,
                   device=a.device, iti_s=a.iti, screen=a.screen)
        print(f"反応を {path} に書いた")


if __name__ == "__main__":
    main()
