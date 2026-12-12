"""音声認識の下書きと強制アライメント（第10章）。

- 音声認識（Whisper）の書き起こしは下書きである。人が確認した行だけをコーパスに入れる。
- MFA は外部のプログラムとして呼ぶ。命令名と引数は mfa_align_command の1か所にまとめる。
  MFA 4.0 では命令の名前が変わる予定なので、直す場所はここだけになる。
- 整列の評価では、差を「自動 − 基準」（ms）で出す。基準にあって自動に対応の無い境界は NaN で残す。
  MFA の評価の表（boundary_error）は「基準 − 自動」で、符号が逆である。
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import subprocess
import zipfile
from pathlib import Path

from .intervals import compare_boundaries
from .textgrid import TextGrid, read_textgrid
from .timing import boundary_errors


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- 辞書とコーパス

def pronunciations(dictionary, words=None) -> dict[str, list[str]]:
    """MFA の発音辞書（タブ区切り。第1欄が語、最後の欄が音素列）を読む。

    words を指定すると、その語の行だけを返す。
    """
    want = None if words is None else set(words)
    out: dict[str, list[str]] = {}
    with open(dictionary, encoding="utf-8") as f:
        for line in f:
            fields = line.rstrip("\n").split("\t")
            if len(fields) > 1 and (want is None or fields[0] in want):
                out.setdefault(fields[0], []).append(fields[-1])
    return out


def write_corpus(rows, out_dir) -> tuple[list[Path], list[dict]]:
    """確認済みの行から、MFA のコーパス（話者ごとのフォルダに WAV と .lab）を作る。

    rows の各行は speaker・audio（WAV のパス）・words（空白で分かち書きした語）・
    checked（確認した人の記号）を持つ。checked か words が空の行は入れず、理由を付けて返す。
    """
    out_dir = Path(out_dir)
    written, skipped = [], []
    for row in rows:
        words = " ".join(str(row.get("words", "")).split())
        if not str(row.get("checked", "")).strip():
            skipped.append({**row, "reason": "未確認"})
            continue
        if not words:
            skipped.append({**row, "reason": "語が空"})
            continue
        audio = Path(row["audio"])
        folder = out_dir / row["speaker"]
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / audio.name
        if target.exists():
            raise FileExistsError(f"{target} already exists (same file name twice?)")
        target.write_bytes(audio.read_bytes())
        target.with_suffix(".lab").write_text(words + "\n", encoding="utf-8")
        written.append(target)
    return written, skipped


def corpus_report(corpus_dir, dictionary) -> dict:
    """整列の前の点検。辞書に無い語と、WAV と .lab の組の欠けを返す。"""
    corpus_dir = Path(corpus_dir)
    wav = {p.relative_to(corpus_dir).with_suffix("") for p in corpus_dir.rglob("*.wav")}
    lab = {p.relative_to(corpus_dir).with_suffix("") for p in corpus_dir.rglob("*.lab")}
    used: dict[str, list[str]] = {}
    for stem in sorted(lab):
        for word in (corpus_dir / stem).with_suffix(".lab").read_text(encoding="utf-8").split():
            used.setdefault(word, []).append(str(stem))
    known = pronunciations(dictionary, used)
    return {"files": len(wav & lab),
            "wav_without_lab": sorted(map(str, wav - lab)),
            "lab_without_wav": sorted(map(str, lab - wav)),
            "oov": {w: files for w, files in used.items() if w not in known}}


# ---------------------------------------------------------------- MFA

def model_info(model_zip) -> dict:
    """音響モデル（zip）の meta.json から、記録に残す項目を取り出す。展開はしない。"""
    with zipfile.ZipFile(model_zip) as z:
        name = next(n for n in z.namelist() if n.endswith("meta.json"))
        meta = json.loads(z.read(name))
    features = meta.get("features", {})
    return {"file": Path(model_zip).name, "sha256": file_sha256(model_zip),
            "version": meta.get("version"), "architecture": meta.get("architecture"),
            "language": meta.get("language"), "train_date": str(meta.get("train_date", ""))[:10],
            "n_phones": len(meta.get("phones", [])),
            "frame_shift_ms": features.get("frame_shift"), "dither": features.get("dither")}


def mfa_env(mfa, root=None) -> dict:
    """conda 環境を有効にせずに mfa を呼ぶための環境変数。

    mfa は同じ環境の bin にある OpenFst の命令を PATH から探すので、PATH の先頭に足す。
    root を指定すると、MFA の設定と作業ファイルの置き場所（MFA_ROOT_DIR）を変える。
    """
    env = dict(os.environ)
    env["PATH"] = f"{Path(mfa).resolve().parent}{os.pathsep}{env.get('PATH', '')}"
    if root is not None:
        env["MFA_ROOT_DIR"] = str(Path(root).resolve())
    return env


def mfa_align_command(mfa, corpus, dictionary, model, out, temp, *, config=None,
                      reference=None, command="align") -> list[str]:
    """MFA 3.4 系の整列の命令を組み立てる。

    --clean は必ず付ける（付けないと、同じ名前のコーパスの前回の結果が再利用されることがある）。
    --no_tokenization は、自分で分かち書きした .lab をそのまま使う指定。
    """
    cmd = [str(mfa), command, str(corpus), str(dictionary), str(model), str(out),
           "--no_tokenization", "--clean", "--temporary_directory", str(temp)]
    if config is not None:
        cmd += ["--config_path", str(config)]
    if reference is not None:
        cmd += ["--reference_directory", str(reference)]
    return cmd


def run_align(mfa, corpus, dictionary, model, out, temp, *, root=None, config=None,
              reference=None, command="align") -> dict:
    """整列を実行し、何を使ったかと、TextGrid が出なかったファイルを返す。

    パスはすべて絶対パスに直して渡す。MFA 3.4.1 は、--temporary_directory が相対パスだと
    書き出しの段階で失敗する。
    """
    corpus, dictionary, model, out, temp = (Path(p).resolve()
                                            for p in (corpus, dictionary, model, out, temp))
    config = None if config is None else Path(config).resolve()
    reference = None if reference is None else Path(reference).resolve()
    env = mfa_env(mfa, root)
    version = subprocess.run([str(mfa), "version"], env=env, capture_output=True,
                             text=True, check=True).stdout.strip()
    cmd = mfa_align_command(mfa, corpus, dictionary, model, out, temp, config=config,
                            reference=reference, command=command)
    run = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"mfa failed (exit {run.returncode}):\n{run.stderr[-2000:]}")
    missing = [str(p.relative_to(corpus)) for p in sorted(corpus.rglob("*.lab"))
               if not (out / p.relative_to(corpus)).with_suffix(".TextGrid").exists()]
    return {"mfa_version": version, "command": cmd, "model": model_info(model),
            "dictionary_sha256": file_sha256(dictionary),
            "config": None if config is None else Path(config).read_text(encoding="utf-8"),
            "missing": missing}


def unknown_intervals(tg, tier: str = "phones") -> list[tuple[float, float]]:
    """辞書に無い語に当てられる spn の区間（開始, 終了）を返す。"""
    if not isinstance(tg, TextGrid):
        tg = read_textgrid(tg)
    return [(i.xmin, i.xmax) for i in tg.tier(tier).items if i.text == "spn"]


# ---------------------------------------------------------------- 基準との比較

def boundary_rows(reference, auto, tier: str = "phones", mapping=None) -> list[dict]:
    """基準の内部の境界1つを1行にする。diff_ms は 自動 − 基準。対応が無ければ NaN。

    記号の体系が違うときは、mapping（自動の記号 → 基準の記号）を渡す。
    """
    ref = reference if isinstance(reference, TextGrid) else read_textgrid(reference)
    hyp = auto if isinstance(auto, TextGrid) else read_textgrid(auto)
    r, h = ref.tier(tier), hyp.tier(tier)
    if mapping:
        h = copy.deepcopy(h)
        for item in h.items:
            item.text = mapping.get(item.text, item.text)
    matched = {a: b for _, a, b in compare_boundaries(r, h).pairs}
    rows = []
    for left, right in zip(r.items, r.items[1:]):
        t = left.xmax
        est = matched.get(t, float("nan"))
        rows.append({"left": left.text, "right": right.text, "ref_s": t, "auto_s": est,
                     "diff_ms": (est - t) * 1000})
    return rows


def evaluate_boundaries(rows, tolerances_ms=(10, 20)) -> dict:
    """boundary_rows の行を要約する（定義は timing.boundary_errors と同じ）。"""
    return boundary_errors([r["ref_s"] for r in rows], [r["auto_s"] for r in rows], tolerances_ms)


def shift_boundaries(tg: TextGrid, shifts_ms: dict) -> TextGrid:
    """時刻 → ずらす量（ms）に従って、全区間層の境界を動かした写しを返す。

    評価の道具を、答えの分かっている入力で確かめるために使う。区間がつぶれるときは誤りにする。
    """
    out = copy.deepcopy(tg)

    def move(x: float) -> float:
        for t, ms in shifts_ms.items():
            if abs(x - t) < 1e-4:
                return round(x + ms / 1000, 6)
        return x

    for tier in out.tiers:
        if tier.is_point_tier:
            continue
        for item in tier.items:
            item.xmin, item.xmax = move(item.xmin), move(item.xmax)
            if item.xmax <= item.xmin:
                raise ValueError(f"shift collapses an interval near {item.xmin:.3f} s")
    return out


def read_mfa_boundaries(path) -> list[dict]:
    """MFA の *_evaluation_boundaries.csv を読み、diff_ms（自動 − 基準）を足して返す。"""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["diff_ms"] = round((float(row["test_boundary"]) - float(row["reference_boundary"])) * 1000, 3)
    return rows


# ---------------------------------------------------------------- 音声認識の下書き

DRAFT_COLUMNS = ["file", "start_s", "end_s", "asr_text", "avg_logprob", "no_speech_prob",
                 "temperature", "words", "checked"]


def transcribe_draft(audio_paths, model_path, language: str = "ja", **options):
    """手元の Whisper のモデルで下書きを作る。(行の並び, 来歴) を返す。

    model_path は .pt ファイルのパス。名前を渡すと取得が始まることがあるので受け付けない。
    words と checked は空で返す。人が音声を聞いて埋める。区間が1つも出ないファイルも1行残す。
    """
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"model file not found: {model_path}")
    import whisper

    model = whisper.load_model(str(model_path), device="cpu")
    rows = []
    for audio in audio_paths:
        result = model.transcribe(str(audio), language=language, fp16=False, **options)
        base = {"file": Path(audio).name, "words": "", "checked": ""}
        if not result["segments"]:
            rows.append({**base, "start_s": "", "end_s": "", "asr_text": "", "avg_logprob": "",
                         "no_speech_prob": "", "temperature": ""})
        for s in result["segments"]:
            rows.append({**base, "start_s": round(float(s["start"]), 2),
                         "end_s": round(float(s["end"]), 2), "asr_text": s["text"].strip(),
                         "avg_logprob": round(float(s["avg_logprob"]), 2),
                         "no_speech_prob": round(float(s["no_speech_prob"]), 2),
                         "temperature": float(s["temperature"])})
    prov = {"engine": f"openai-whisper {whisper.__version__}", "model": model_path.name,
            "model_sha256": file_sha256(model_path), "language": language, "device": "cpu",
            "options": options}
    return rows, prov


def write_draft(path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DRAFT_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_draft(path, audio_dir, speaker: str) -> list[dict]:
    """人が words と checked を埋めた下書きを、write_corpus に渡す形にする。

    1つのファイルが複数行に分かれていれば、行の順に語をつなぐ。未確認の行が1つでもあれば未確認にする。
    """
    files: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            files.setdefault(row["file"], []).append(row)
    out = []
    for name, group in files.items():
        checked = [g["checked"].strip() for g in group]
        out.append({"speaker": speaker, "audio": str(Path(audio_dir) / name),
                    "words": " ".join(g["words"].strip() for g in group),
                    "checked": checked[0] if all(checked) else ""})
    return out
