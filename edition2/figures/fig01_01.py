"""図1.1 研究の流れの6段階と、人が確かめる3つの場所（第1章）。

箱と矢印の図。「人が確かめる場所」は塗りの濃さではなく、二重の枠と下の記号で示す
（紙版は全面グレースケールなので、線の形で区別する。design/図の設計方針.md §2.6）。
使い方: edition2/figures/ で python3 fig01_01.py
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SERIES = Path(os.environ.get("SERIES", "~/Projects/books/_shared/series/onseigaku-library")).expanduser()
sys.path.insert(0, str(SERIES / "assets" / "figstyle"))
import seriesfig as sf  # noqa: E402

sf.setup()
stages = [
    ("1", "収録・\n選択"),
    ("2", "アノテー\nション"),
    ("3", "音響の\n測定"),
    ("4", "品質\n管理"),
    ("5", "統計の\n分析"),
    ("6", "報告"),
]
# 人が確かめる場所: 入口は段階1の出力、中間は段階2の出力、出口は段階4の出力
checks = {0: "入口", 1: "中間", 3: "出口"}
notes = {0: "音量・雑音・\n標本化\n周波数", 1: "境界の\n抜き取り", 3: "分布・欠損の偏り"}

W, H = 0.74, 0.9
gap = 0.46
fig, ax = plt.subplots(figsize=(sf.TEXTWIDTH_IN, 2.5))
ax.set_xlim(-0.2, len(stages) * (W + gap) - gap + 0.2)
ax.set_ylim(-1.75, 1.5)
ax.axis("off")
for i, (num, label) in enumerate(stages):
    x = i * (W + gap)
    face = sf.FILLS[3]["color"]   # 全部 pale。強調は塗りの濃さでなく二重の丸で示す
    ax.add_patch(FancyBboxPatch((x, 0), W, H, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=face, edgecolor=sf.INK, linewidth=1.0))
    ax.text(x + W / 2, H * 0.5, f"{num}\n{label}", ha="center", va="center", fontsize=8, linespacing=1.2)
    if i < len(stages) - 1:
        ax.annotate("", xy=(x + W + gap - 0.02, H / 2), xytext=(x + W + 0.02, H / 2),
                    arrowprops=dict(arrowstyle="-|>", color=sf.INK, linewidth=1.0, mutation_scale=9))
# 人が確かめる場所: 段階の出力（右の矢印）の位置に、二重の枠の丸と、下へ降ろした注記を置く
for i, name in checks.items():
    cx = i * (W + gap) + W + gap / 2
    for r, lw in ((0.17, 1.2), (0.11, 1.2)):
        ax.add_patch(plt.Circle((cx, H / 2), r, facecolor="white", edgecolor=sf.INK, linewidth=lw, zorder=3))
    ax.plot([cx, cx], [H / 2 - 0.17, -0.45], color=sf.INK, linewidth=0.75, linestyle=(0, (2, 2)), zorder=2)
    ax.text(cx, -0.55, name, ha="center", va="top", fontsize=8, fontweight="bold")
    ax.text(cx, -0.95, notes[i], ha="center", va="top", fontsize=7, linespacing=1.15)
# 上の帯: 自動化しやすい段階（3・4）
x0, x1 = 2 * (W + gap), 3 * (W + gap) + W
ax.annotate("", xy=(x1, 1.22), xytext=(x0, 1.22), arrowprops=dict(arrowstyle="<->", color=sf.INK, linewidth=0.9))
ax.text((x0 + x1) / 2, 1.3, "同じ操作を多数のファイルに繰り返す段階", ha="center", va="bottom", fontsize=7)
ax.text(len(stages) * (W + gap) - gap, -1.7, "◎ 二重の丸 = 人が確かめる場所", ha="right", va="bottom", fontsize=7)
sf.save(fig, "fig01_01")
