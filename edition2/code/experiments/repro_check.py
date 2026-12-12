"""同じ入力から同じ数値が出るかを確かめる（第19章）。

    python3 code/experiments/repro_check.py make --out run_a          # 測定して記録を残す
    python3 code/experiments/repro_check.py make --out run_a --praat  # Praat 本体でも測る
    python3 code/experiments/repro_check.py compare run_a run_b       # 2回の結果を比べる

make は、正解の分かる合成音を作り（--wav を指定すれば、そのフォルダの WAV を使う）、
F0・強度・F1・F2・CPPS を測って values.csv（Praat 本体の値は values_praat.csv）と
manifest.json を書く。値は丸めずに書くので、最後の桁の違いも比較に出る。
compare は、版の違い、入力の違い、値の違いの順に表示する。

値はファイルごとの代表値で、F0 は有声フレーム、フォルマントは無音を含む全フレームの中央値で
ある。照合の練習のための取り方で、研究の測定では区間を指定する（第6章）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from speechpipe.measure import measure_cpp, measure_f0, measure_formants, measure_intensity  # noqa: E402
from speechpipe.provenance import compare_tables, diff_environments, make_manifest  # noqa: E402
from speechpipe.synth import f0_test_signal, static_vowel, write_wav  # noqa: E402
from speechpipe.timing import write_table  # noqa: E402

# 値に影響する設定。ここを変えたら、結果の指紋も変わる
SETTINGS = {
    "f0": {"method": "raw_ac", "pitch_floor": 75.0, "pitch_ceiling": 500.0},
    "intensity": {"pitch_floor": 100.0},
    "formants": {"max_formant": 5500.0, "n_formants": 5.0},
    "cpps": {"pitch_floor": 60.0},
}
SIGNALS = ["steady150", "glide", "fall", "jitter", "noisy10", "low60"]
VOWELS = {  # 合成に使うフォルマント（周波数, 帯域幅）。実測の代表値ではない
    "a": ((750, 80), (1200, 90), (2600, 120)), "i": ((300, 60), (2300, 100), (3000, 150)),
    "u": ((350, 60), (1300, 100), (2400, 150)), "e": ((500, 70), (1900, 100), (2600, 120)),
    "o": ((500, 70), (900, 80), (2600, 120))}
UNITS = {"f0": "Hz", "intensity": "dB", "f1": "Hz", "f2": "Hz", "cpps": "dB"}


def make_signals(folder: Path) -> list[Path]:
    folder.mkdir()
    sigs = {k: f0_test_signal(k) for k in SIGNALS}
    sigs |= {f"vowel_{v}": static_vowel(f) for v, f in VOWELS.items()}
    for name, sig in sigs.items():
        write_wav(folder / f"{name}.wav", sig)
    return sorted(folder.glob("*.wav"))


def measure(wav: Path, backend: str) -> tuple[list[dict], str]:
    f0 = measure_f0(wav, backend=backend, **SETTINGS["f0"])
    it = measure_intensity(wav, backend=backend, **SETTINGS["intensity"])
    fm = measure_formants(wav, backend=backend, **SETTINGS["formants"])
    cpp = measure_cpp(wav, backend=backend, **SETTINGS["cpps"])
    voiced = f0.f0[f0.voiced]
    values = {"f0": np.median(voiced) if voiced.size else np.nan, "intensity": it.mean(),
              "f1": fm.median(1), "f2": fm.median(2), "cpps": cpp.value}
    rows = [{"file": wav.name, "measure": k, "unit": UNITS[k],
             "value": "" if np.isnan(v) else repr(float(v))} for k, v in values.items()]
    return rows, f0.provenance["engine"]


def make(out: Path, wav_dir: Path | None, praat: bool) -> None:
    out.mkdir(parents=True)              # 前の結果に上書きしない
    if wav_dir is None:
        wavs = make_signals(out / "wav")
    else:
        (out / "wav").mkdir()
        wavs = []
        for src in sorted(wav_dir.glob("*.wav")):
            wavs.append(out / "wav" / src.name)
            wavs[-1].write_bytes(src.read_bytes())
    outputs = []
    for backend, name in [("parselmouth", "values.csv")] + [("praat_cli", "values_praat.csv")] * praat:
        rows, engine = [], ""
        for wav in wavs:
            r, engine = measure(wav, backend)
            rows += r
        write_table(out / name, rows, {"engine": engine,
                                       "settings": json.dumps(SETTINGS, sort_keys=True)})
        outputs.append(out / name)
        print(f"{name}: {len(rows)} rows ({engine})")
    manifest = make_manifest(out, wavs, outputs, SETTINGS, code_dir=CODE)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print("settings fingerprint:", manifest["settings_fingerprint"])


def compare(a: Path, b: Path, table: str, table_b: str | None, tol: float) -> bool:
    ma, mb = (json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in (a, b))
    env = diff_environments(ma["environment"], mb["environment"])
    print(f"environment: {len(env)} differences")
    for k, x, y in env:
        print(f"  {k}: {x or '-'} -> {y or '-'}")
    print("settings:", "same" if ma["settings"] == mb["settings"] else "DIFFERENT")
    ha, hb = ({r["path"]: r["sha256"] for r in m["inputs"]} for m in (ma, mb))
    changed = [p for p in sorted(set(ha) | set(hb)) if ha.get(p) != hb.get(p)]
    print(f"inputs: {len(ha)} / {len(hb)} files, {len(changed)} differ")
    res = compare_tables(a / table, b / (table_b or table), ["file", "measure"], tol=tol)
    print(f"rows only in a: {len(res.only_a)}, only in b: {len(res.only_b)}")
    print(f"{'measure':<10}{'n':>4}{'differ':>8}{'missing':>9}{'max abs':>12}")
    for name, g in res.groups.items():
        print(f"{name:<10}{g['n']:>4}{g['differ']:>8}{g['missing_changed']:>9}{g['max_abs']:>12.3g}")
    print("result:", "same" if res.same else "different", f"(tol={tol:g})")
    return res.same


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--wav", type=Path)
    m.add_argument("--praat", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    c.add_argument("--table", default="values.csv")
    c.add_argument("--table-b")
    c.add_argument("--tol", type=float, default=0.0)
    args = ap.parse_args()
    if args.cmd == "make":
        make(args.out, args.wav, args.praat)
        return 0
    return 0 if compare(args.a, args.b, args.table, args.table_b, args.tol) else 1


if __name__ == "__main__":
    sys.exit(main())
