"""F0 エンジン比較の実習（第5章・付録の比較表の元データ）。

条件（検証計画 design/比較実習の検証計画.md の A〜D）:
  A  Praat 6.1.38 本体   raw ac   … PRAAT6_PATH を指定したときだけ（任意）
  B  Parselmouth 0.4.7   raw ac   … 内蔵 Praat 6.1.38
  C  Praat 7 本体（CLI） raw ac
  D  Praat 7 本体（CLI） filtered ac
  （参考）E Parselmouth raw cc

合成音は既知の F0 と有声区間を持つ（speechpipe.synth.f0_test_signal）。
設定は2通り: matched（全条件で floor=50, ceiling=500）と defaults（各命令の既定値）。

使い方:  python3 experiments/f0_engine_comparison.py --out results/
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe.measure import BackendUnavailable, measure_f0  # noqa: E402
from speechpipe.synth import f0_test_signal, write_wav  # noqa: E402

KINDS = ["steady100", "steady150", "steady220", "steady300", "glide", "fall", "low60", "jitter", "noisy10"]
CONDITIONS = [
    ("B", "parselmouth", "raw_ac", None),
    ("C", "praat_cli", "raw_ac", None),
    ("D", "praat_cli", "filtered_ac", None),
    ("E", "parselmouth", "raw_cc", None),
]
if os.environ.get("PRAAT6_PATH"):
    CONDITIONS.insert(0, ("A", "praat_cli", "raw_ac", os.environ["PRAAT6_PATH"]))


def score(track, sig, edge=0.02):
    """フレームごとに正解と比べる。正解の有声区間の端から edge 秒以内のフレームは数えない
    （分析窓が境界をまたぐフレームは、どの方法でも判定が揺れるため）。"""
    t = track.times
    truth = sig.true_f0_at(t)
    tv = ~np.isnan(truth)
    # 境界の近くを除く
    near = np.zeros_like(tv)
    for dt in np.arange(-edge, edge + 1e-9, 1 / sig.fs * 40):
        near |= (~np.isnan(sig.true_f0_at(t + dt))) != tv
    keep = ~near
    mv = track.voiced
    both = keep & tv & mv
    ratio = track.f0[both] / truth[both]
    cents = 1200 * np.log2(ratio)
    gross = np.abs(ratio - 1) > 0.20
    octave = (np.abs(ratio - 2) < 0.2) | (np.abs(ratio - 0.5) < 0.1)
    return {
        "frames_truth_voiced": int((keep & tv).sum()),
        "missing_rate": float((keep & tv & ~mv).sum() / max((keep & tv).sum(), 1)),      # 有声→無声
        "false_voicing_rate": float((keep & ~tv & mv).sum() / max((keep & ~tv).sum(), 1)),  # 無声→有声
        "gross_error_rate": float(gross.mean()) if both.any() else np.nan,
        "octave_error_rate": float(octave.mean()) if both.any() else np.nan,
        "median_abs_cents": float(np.median(np.abs(cents))) if both.any() else np.nan,
        "p95_abs_cents": float(np.percentile(np.abs(cents), 95)) if both.any() else np.nan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in KINDS:
        for seed in range(a.seeds):
            sig = f0_test_signal(kind, seed=seed)
            wav = out / "wav" / f"{kind}_s{seed}.wav"
            write_wav(wav, sig)
            for setting in ("matched", "defaults"):
                for cid, backend, method, praat in CONDITIONS:
                    kw = dict(time_step=0.01)
                    if setting == "matched":
                        kw.update(pitch_floor=50, pitch_ceiling=500)
                    try:
                        tr = measure_f0(wav, backend=backend, method=method, praat_path=praat, **kw)
                    except BackendUnavailable as e:
                        print(f"skip {cid}: {e}", file=sys.stderr)
                        continue
                    rows.append({"kind": kind, "seed": seed, "setting": setting, "condition": cid,
                                 "backend": backend, "method": method, "engine": tr.provenance["engine"],
                                 "elapsed_s": tr.provenance["elapsed_s"],
                                 "floor": tr.provenance["param.pitch_floor"],
                                 "ceiling": tr.provenance["param.pitch_ceiling"], **score(tr, sig)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "f0_engine_comparison_raw.csv", index=False)
    metrics = ["missing_rate", "false_voicing_rate", "gross_error_rate", "octave_error_rate",
               "median_abs_cents", "p95_abs_cents", "elapsed_s"]
    summ = df.groupby(["setting", "kind", "condition"])[metrics].mean().round(4)
    summ.to_csv(out / "f0_engine_comparison_summary.csv")
    engines = df.groupby("condition")["engine"].first()
    with open(out / "f0_engine_comparison_summary.md", "w", encoding="utf-8") as fh:
        fh.write("# F0 エンジン比較（合成音）\n\n")
        for c, e in engines.items():
            fh.write(f"- {c}: {e} / {df[df.condition == c].method.iloc[0]}\n")
        for setting in ("matched", "defaults"):
            fh.write(f"\n## setting = {setting}\n\n")
            t = summ.loc[setting].reset_index()
            fh.write("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n")
            for _, r in t.iterrows():
                fh.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
    print(summ.to_string())


if __name__ == "__main__":
    main()
