"""TextGrid の読み書き（区間層 IntervalTier と点層 TextTier の両方を扱う）。

第1版の補助関数は、点層（TextTier）を区間層と同じ命令で読もうとして失敗した（必須修正 M10）。
ここでは層の種類を見て読み分ける。対象は Praat のテキスト形式（長い形式と短い形式）で、
バイナリ形式は対象外。外部ライブラリには頼らない。

読み方は Praat の manual「TextGrid file formats」の規則に合わせる。値は、数値・二重引用符で
囲んだ文字列・<exists> のうち、前後が空白か改行で区切られたものだけである。「xmin =」や
「intervals [1]:」は値ではない。語の先頭の ! から行末まではコメントである。

読み込みは中身の整合性（重なりや隙間など）を直さないし、調べもしない。調べるのは
intervals.check_textgrid である。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Interval:
    xmin: float
    xmax: float
    text: str


@dataclass
class Point:
    time: float
    mark: str


@dataclass
class Tier:
    name: str
    kind: str                      # "IntervalTier" または "TextTier"
    xmin: float
    xmax: float
    items: list = field(default_factory=list)   # Interval または Point のリスト

    @property
    def is_point_tier(self) -> bool:
        return self.kind == "TextTier"


@dataclass
class TextGrid:
    xmin: float
    xmax: float
    tiers: list[Tier] = field(default_factory=list)

    def tier(self, key) -> Tier:
        """名前（str）または 0 始まりの番号（int）で層を返す。同じ名前があれば最初の層。"""
        if isinstance(key, int):
            return self.tiers[key]
        for t in self.tiers:
            if t.name == key:
                return t
        raise KeyError(f"tier not found: {key!r} (have {[t.name for t in self.tiers]})")


# ---------------------------------------------------------------- 書き出し

def _q(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def _n(x) -> str:
    # float() を通す。numpy の数値をそのまま repr すると "np.float64(0.5)" になる
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"time must be a finite number, got {x}")
    return repr(x)


def write_textgrid(path, tg: TextGrid, short: bool = False) -> None:
    """テキスト形式（UTF-8、改行は LF）で書く。short=True なら短い形式。"""
    L = ['File type = "ooTextFile"', 'Object class = "TextGrid"', ""]

    def put(depth, name, value, sep=" = "):
        L.append(value if short else f"{'    ' * depth}{name}{sep}{value}")

    def head(depth, text):                 # 長い形式だけにある見出し行
        if not short:
            L.append("    " * depth + text)

    put(0, "xmin", _n(tg.xmin))
    put(0, "xmax", _n(tg.xmax))
    put(0, "tiers?", "<exists>", sep=" ")
    put(0, "size", str(len(tg.tiers)))
    head(0, "item []:")
    for i, t in enumerate(tg.tiers, 1):
        if t.kind not in ("IntervalTier", "TextTier"):
            raise ValueError(f"unknown tier class {t.kind!r}")
        head(1, f"item [{i}]:")
        put(2, "class", _q(t.kind))
        put(2, "name", _q(t.name))
        put(2, "xmin", _n(t.xmin))
        put(2, "xmax", _n(t.xmax))
        if t.kind == "IntervalTier":
            put(2, "intervals: size", str(len(t.items)))
            for j, it in enumerate(t.items, 1):
                head(2, f"intervals [{j}]:")
                put(3, "xmin", _n(it.xmin))
                put(3, "xmax", _n(it.xmax))
                put(3, "text", _q(it.text))
        else:
            put(2, "points: size", str(len(t.items)))
            for j, p in enumerate(t.items, 1):
                head(2, f"points [{j}]:")
                put(3, "number", _n(p.time))
                put(3, "mark", _q(p.mark))
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- 読み込み

# 語の先頭（直前が空白かファイルの頭）でだけ照合する
_TOKEN = re.compile(r'''(?<!\S)(?:
      "(?P<string>(?:[^"]|"")*)"      # 文字列。中の "" は " 1文字
    | (?P<comment>![^\n]*)            # ! から行末まで
    | (?P<word>\S+)                   # 数値、<exists>、または読み飛ばす項目名
    )''', re.VERBOSE)
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _decode(raw: bytes, encoding: str | None) -> str:
    if raw.startswith(b"ooBinaryFile"):
        raise ValueError("binary TextGrid is not supported: save it as a text file in Praat")
    if encoding is None:
        encoding = "utf-16" if raw[:2] in (b"\xfe\xff", b"\xff\xfe") else "utf-8-sig"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        # 8ビットの古い文字コードは、中身から確実には判別できないので推測しない
        raise ValueError(f"file is not valid {encoding}; pass encoding= "
                         "(e.g. 'latin-1' or 'mac_roman') after checking the labels") from None
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _values(text: str):
    for m in _TOKEN.finditer(text):
        if m.group("string") is not None:
            yield "string", m.group("string").replace('""', '"')
        elif (w := m.group("word")) is not None:
            if _NUMBER.fullmatch(w):
                yield "number", float(w)
            elif w in ("<exists>", "<absent>"):
                yield "flag", w


class _Reader:
    """値を順に取り出す。期待した種類と違えば、その場で誤りにする。"""

    def __init__(self, text: str):
        self.values = list(_values(text))
        self.k = 0

    def get(self, kind: str):
        if self.k >= len(self.values):
            raise ValueError("unexpected end of TextGrid file (item counts may be wrong)")
        got, value = self.values[self.k]
        if got != kind:
            raise ValueError(f"expected a {kind}, got {value!r} (value #{self.k + 1})")
        self.k += 1
        return value

    def count(self) -> int:
        x = self.get("number")
        if x < 0 or x != int(x):
            raise ValueError(f"item count must be a non-negative integer, got {x}")
        return int(x)


def read_textgrid(path, encoding: str | None = None) -> TextGrid:
    """テキスト形式（長い形式・短い形式）の TextGrid を読む。

    encoding を指定しなければ、BOM があれば UTF-16、無ければ UTF-8 として読む。
    件数の欄と中身が合わないファイルは ValueError にする（黙って捨てない）。
    """
    r = _Reader(_decode(Path(path).read_bytes(), encoding))
    try:
        header = (r.get("string"), r.get("string"))
    except ValueError:
        header = None
    if header is None or header[0] not in ("ooTextFile", "ooTextFile short") or header[1] != "TextGrid":
        raise ValueError("not a text TextGrid file")
    tg = TextGrid(r.get("number"), r.get("number"))
    if r.get("flag") != "<exists>":
        return tg
    for _ in range(r.count()):
        kind, name = r.get("string"), r.get("string")
        if kind not in ("IntervalTier", "TextTier"):
            raise ValueError(f"unknown tier class {kind!r}")
        tier = Tier(name, kind, r.get("number"), r.get("number"))
        for _ in range(r.count()):
            if kind == "IntervalTier":
                tier.items.append(Interval(r.get("number"), r.get("number"), r.get("string")))
            else:
                tier.items.append(Point(r.get("number"), r.get("string")))
        tg.tiers.append(tier)
    if r.k != len(r.values):
        raise ValueError(f"{len(r.values) - r.k} extra value(s) after the last tier "
                         "(item counts may be wrong)")
    return tg
