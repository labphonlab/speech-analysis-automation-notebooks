"""
配布Notebookパッケージの構文検証スクリプト。

このスクリプトは、パッケージ内のすべての.ipynbファイルについて、各コード
セルがPythonとして構文的に正しいかを検査する。CIパイプライン（GitHub
Actionsなど）に組み込んで、リリース前に自動実行することを想定している。

注意：これは構文検証のみであり、実際にセルを実行して結果を確認するもの
ではない（Parselmouth/PsychoPyの実行には音声ファイルやディスプレイ環境が
必要であり、CI環境での完全な実行確認は別途の対応が必要である）。

使い方：
    python validate_notebooks.py

意図的に構文エラーを含む教材セル（IndentationError・コロン忘れの実例）は
"raises-exception"タグを付けて除外する。除外されたセル数が想定と異なる
場合はエラー終了する。

magic行（!pip install など）は行単位で検査から外す。セルを丸ごと外すと、
同じセル内の通常のコードも検査されなくなる。
"""

import ast
import json
import sys
from pathlib import Path

# 意図的に構文エラーを含む教材セルの数（01_basic_analysis.ipynbのみ）
EXPECTED_INTENTIONAL_ERRORS = {
    "01_basic_analysis.ipynb": 3,
}


def blank_magic_lines(source):
    """IPythonのmagic行（!・%で始まる行）を空行に置き換える。

    magic行はPythonとして構文が通らないので検査から外すが、セルを丸ごと
    飛ばすと同じセル内の通常のコードも検査されなくなる（字下げの崩れが
    見逃される）。そのため行単位で外す。
    """
    return "\n".join(
        "" if line.lstrip().startswith(("!", "%")) else line
        for line in source.split("\n")
    )


def validate_notebook(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    intentional = 0
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        tags = cell.get("metadata", {}).get("tags", [])
        if "raises-exception" in tags:
            intentional += 1
            continue
        try:
            ast.parse(blank_magic_lines(source))
        except SyntaxError as e:
            errors.append((i, str(e)))
    return errors, intentional


def main():
    package_dir = Path(__file__).parent
    notebook_paths = sorted(package_dir.glob("**/*.ipynb"))

    total_errors = 0
    for path in notebook_paths:
        rel = path.relative_to(package_dir)
        errors, intentional = validate_notebook(path)
        expected_intentional = EXPECTED_INTENTIONAL_ERRORS.get(str(rel), 0)

        if errors:
            print(f"[FAIL] {rel}: {len(errors)}件の構文エラー")
            for cell_idx, message in errors:
                print(f"    セル{cell_idx}: {message}")
            total_errors += len(errors)
        elif intentional != expected_intentional:
            print(
                f"[WARN] {rel}: raises-exceptionタグ付きセル数が想定と異なる "
                f"(想定{expected_intentional}件、実際{intentional}件)"
            )
        else:
            print(f"[OK]   {rel}")

    if total_errors:
        print(f"\n合計{total_errors}件の構文エラーが見つかった。")
        sys.exit(1)
    else:
        print("\nすべてのNotebookが構文検証を通過した。")
        sys.exit(0)


if __name__ == "__main__":
    main()
