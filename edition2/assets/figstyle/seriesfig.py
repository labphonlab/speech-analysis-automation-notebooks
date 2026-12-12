"""音声学ライブラリの図の共通部品（matplotlib）。決まりは体裁規程 §4.1、値の正本は palette.json。

使い方（巻の作図スクリプトから）::

    SERIES = Path(os.environ.get("SERIES", "~/Projects/books/_shared/series/onseigaku-library")).expanduser()
    sys.path.insert(0, str(SERIES / "assets" / "figstyle"))
    import seriesfig as sf

    sf.setup()
    ax.plot(x, y1, **sf.line(0), label="条件A")      # 黒・実線・丸
    ax.plot(x, y2, **sf.line(1), label="条件B")      # 青・破線・四角
    ax.bar(x, v, **sf.bar(2))                        # 塗り（明度で区別）
    sf.save(fig, "assets/figures/fig01")             # カラーの PNG と SVG。紙版は組版の後で灰色になる

図は1つだけ作る。電子版はそのまま、紙版は本文 PDF 全体を tools/to_gray_pdf.py で灰色にする。
灰色にした見え方は gray() か tools/figgray.py で確かめる。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

PALETTE = json.loads((Path(__file__).with_name("palette.json")).read_text(encoding="utf-8"))
INK = PALETTE["ink"]
INK_SOFT = PALETTE["ink_soft"]
RULE = PALETTE["rule"]
GRID = PALETTE["grid"]
SERIES = PALETTE["series"]
FILLS = PALETTE["fills"]
TINTS = PALETTE["tints"]
SEQUENTIAL = PALETTE["sequential_cmap"]
SPECTROGRAM = PALETTE["spectrogram_cmap"]

_LINESTYLE = {"solid": "-", "dashed": (0, (5, 2)), "dotted": (0, (1, 1.4)), "dashdot": (0, (5, 1.5, 1, 1.5))}
_MARKER = {"circle": "o", "square": "s", "triangle": "^", "diamond": "D"}

MIN_LINE_PT = 0.75      # KDP の図の線の下限
MIN_TEXT_PT = 7.0       # 刷り上がりの図中文字の下限（巻の規程がより大きければそちら）
TEXTWIDTH_IN = 5.6      # 7×10 判の本文幅

FONTS_JA = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans CJK JP", "IPAexGothic", "Yu Gothic"]


def setup(base_size: float = 9.0) -> None:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    matplotlib.rcParams.update({
        "font.family": [f for f in FONTS_JA if f in have] + ["DejaVu Sans"],
        "font.size": base_size,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "grid.color": GRID,
        "lines.linewidth": 1.6,
        "axes.linewidth": 0.8,
        "hatch.linewidth": 0.8,
        "axes.prop_cycle": matplotlib.cycler(color=[s["color"] for s in SERIES if s["line"]]),
        "image.cmap": SEQUENTIAL,
    })


def line(i: int, marker: bool = True, **kw) -> dict:
    """i 番目（0〜2）の線の系列。色・線種・マーカーを同時に変える。"""
    usable = [s for s in SERIES if s["line"]]
    if i >= len(usable):
        raise ValueError(f"線で分けるのは {len(usable)} 系列まで。直接ラベルか小分け（小さな図を並べる）にする（体裁規程 §4.1）")
    s = usable[i]
    d = {"color": s["color"], "linestyle": _LINESTYLE[s["linestyle"]]}
    if marker:
        d["marker"] = _MARKER[s["marker"]]
    d.update(kw)
    return d


def bar(i: int, **kw) -> dict:
    """i 番目の塗り。4つまでは明度で、5つ目からはハッチも重ねる。"""
    base = FILLS[i % len(FILLS)]
    d = {"color": base["color"], "edgecolor": INK, "linewidth": MIN_LINE_PT}
    if i >= len(FILLS):
        extra = PALETTE["extra_hatches"]
        d["hatch"] = extra[(i // len(FILLS) - 1) % len(extra)]
    d.update(kw)
    return d


def text_on(i: int) -> str:
    """bar(i) の塗りの上に置く文字の色。"""
    return FILLS[i % len(FILLS)]["text"]


def save(fig, stem: str | Path, formats=("png", "svg"), dpi: int = 300, close: bool = True) -> list[Path]:
    """stem.png などを書き出す。PNG は透明度を持たない RGB にする（透明度があると紙版で頁ごと画像化されうる）。"""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in formats:
        p = stem.with_name(f"{stem.name}.{ext}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
        if ext == "png":
            flatten(p)
        out.append(p)
    if close:
        plt.close(fig)
    return out


def flatten(png: str | Path) -> None:
    """PNG の透明部分を白にして RGB で書き直す。"""
    from PIL import Image

    with Image.open(png) as im:
        if im.mode == "RGB":
            return
        dpi = im.info.get("dpi")
        rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    bg.alpha_composite(rgba)
    bg.convert("RGB").save(png, **({"dpi": dpi} if dpi else {}))


def gray(png: str | Path, out: str | Path | None = None):
    """紙版の見え方の確認用。CIE の明度を保った灰色画像（PIL Image）を返し、out があれば保存する。"""
    import numpy as np
    from PIL import Image

    with Image.open(png) as im:
        rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    bg.alpha_composite(rgba)
    a = np.asarray(bg.convert("RGB"), dtype=np.float32) / 255.0
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    y = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    v = np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(y, 1 / 2.4) - 0.055)
    g = Image.fromarray(np.clip(v * 255 + 0.5, 0, 255).astype(np.uint8))
    if out:
        g.save(out)
    return g
