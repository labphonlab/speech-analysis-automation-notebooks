"""TextGrid の読み書きの検証（必須修正 M10）。Praat に書かせたファイル・読ませる往復で確かめる。"""
import subprocess

import numpy as np
import pytest

from speechpipe.measure import find_praat
from speechpipe.textgrid import Interval, Point, TextGrid, Tier, read_textgrid, write_textgrid

# 引用符・改行・角括弧・感嘆符・日本語・IPA を含むラベル
LABELS = ['say "a"', "line1\nline2 [3]", "x ! 5 [1]: <exists>", "ɕあ", "é", "", " a "]


def _tricky() -> TextGrid:
    n = len(LABELS)
    ivs = [Interval(i / n, (i + 1) / n, lab) for i, lab in enumerate(LABELS)]
    pts = [Point(0.125, 'p "q"'), Point(0.5, "! 3")]
    return TextGrid(0.0, 1.0, [Tier('ph "1"', "IntervalTier", 0.0, 1.0, ivs),
                               Tier("marks", "TextTier", 0.0, 1.0, pts)])


@pytest.mark.parametrize("short", [False, True])
def test_roundtrip(tmp_path, short):
    path = tmp_path / "a.TextGrid"
    write_textgrid(path, _tricky(), short=short)
    assert read_textgrid(path) == _tricky()


def test_numpy_times_are_written_as_plain_numbers(tmp_path):
    t = np.linspace(0, 1, 3)
    tg = TextGrid(t[0], t[-1], [Tier("p", "IntervalTier", t[0], t[-1],
                                     [Interval(t[0], t[1], "a"), Interval(t[1], t[2], "b")])])
    path = tmp_path / "n.TextGrid"
    write_textgrid(path, tg)
    assert "np." not in path.read_text(encoding="utf-8")
    assert read_textgrid(path).tiers[0].items[1].xmin == 0.5


def test_nan_time_is_rejected(tmp_path):
    tg = TextGrid(0, 1, [Tier("m", "TextTier", 0, 1, [Point(float("nan"), "x")])])
    with pytest.raises(ValueError, match="finite"):
        write_textgrid(tmp_path / "x.TextGrid", tg)


HEAD = 'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'


def test_free_format_and_comments(tmp_path):
    """値は区切られた語だけ。! から行末まではコメント（manual: TextGrid file formats）。"""
    path = tmp_path / "c.TextGrid"
    path.write_text(HEAD + '! 99 "x"\n0 1 <exists> 1 ! 5\nclass [3]: =8 "IntervalTier" "p"\n'
                    '0 1 1 0 1 "lab ! not a comment"\n', encoding="utf-8")
    tg = read_textgrid(path)
    assert (tg.xmin, tg.xmax) == (0, 1)
    assert tg.tiers[0].items == [Interval(0, 1, "lab ! not a comment")]


@pytest.mark.parametrize("enc", ["utf-16", "utf-8-sig"])
def test_bom_encodings_and_crlf(tmp_path, enc):
    path = tmp_path / "e.TextGrid"
    write_textgrid(path, _tricky())
    path.write_bytes(path.read_text(encoding="utf-8").replace("\n", "\r\n").encode(enc))
    assert read_textgrid(path) == _tricky()


def test_eight_bit_encoding_is_not_guessed(tmp_path):
    path = tmp_path / "l.TextGrid"
    body = HEAD + '0 1 <exists> 1 "IntervalTier" "p" 0 1 1 0 1 "é"\n'
    path.write_bytes(body.encode("latin-1"))
    with pytest.raises(ValueError, match="encoding="):
        read_textgrid(path)
    assert read_textgrid(path, encoding="latin-1").tiers[0].items[0].text == "é"


@pytest.mark.parametrize("n", [1, 3])
def test_wrong_item_count_is_an_error(tmp_path, n):
    path = tmp_path / "k.TextGrid"
    path.write_text(HEAD + f'0 1 <exists> 1 "IntervalTier" "p" 0 1 {n} 0 0.5 "a" 0.5 1 "b"\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="item counts"):
        read_textgrid(path)


def test_binary_and_other_files_are_rejected(tmp_path):
    path = tmp_path / "b.TextGrid"
    path.write_bytes(b"ooBinaryFile\x08TextGrid\x00")
    with pytest.raises(ValueError, match="binary"):
        read_textgrid(path)
    path.write_text("time,label\n0,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a text TextGrid"):
        read_textgrid(path)


# ---------------------------------------------------------------- Praat との往復

@pytest.mark.parametrize("short", [False, True])
def test_praat_reads_what_we_write(tmp_path, short):
    """Parselmouth（Praat 6.1.38）が同じ時刻と同じラベルで読むこと。"""
    pytest.importorskip("parselmouth")
    import parselmouth
    from parselmouth.praat import call
    path = tmp_path / "w.TextGrid"
    write_textgrid(path, _tricky(), short=short)
    tg = parselmouth.read(str(path))
    assert call(tg, "Is interval tier", 1) and not call(tg, "Is interval tier", 2)
    got = [call(tg, "Get label of interval", 1, i + 1) for i in range(len(LABELS))]
    assert got == LABELS
    for i, iv in enumerate(_tricky().tiers[0].items, 1):
        assert call(tg, "Get start time of interval", 1, i) == iv.xmin
        assert call(tg, "Get end time of interval", 1, i) == iv.xmax
    for i, pt in enumerate(_tricky().tiers[1].items, 1):
        assert call(tg, "Get time of point", 2, i) == pt.time
        assert call(tg, "Get label of point", 2, i) == pt.mark


def test_point_tier_has_no_intervals():
    """第1版の失敗（M10）: 点層に区間の命令を使うと Praat が誤りにする。"""
    pytest.importorskip("parselmouth")
    from parselmouth import PraatError
    from parselmouth.praat import call
    tg = call("Create TextGrid", 0, 1, "phones marks", "marks")
    with pytest.raises(PraatError, match="interval tier"):
        call(tg, "Get number of intervals", 2)
    assert call(tg, "Get number of points", 2) == 0


@pytest.mark.parametrize("command", ["Save as text file", "Save as short text file"])
def test_read_files_written_by_parselmouth(tmp_path, command):
    """Praat に書かせたファイルを読む。IPA を含むと 6.1.38 は UTF-16 で書く。"""
    pytest.importorskip("parselmouth")
    from parselmouth.praat import call
    tg = call("Create TextGrid", 0, 1, "phones marks", "marks")
    call(tg, "Insert boundary", 1, 0.1 + 0.2)
    call(tg, "Set interval text", 1, 1, 'ɕ "a"')
    call(tg, "Insert point", 2, 0.5, "rel")
    path = tmp_path / "pm.TextGrid"
    call(tg, command, str(path))
    got = read_textgrid(path)
    assert got.tier("phones").items == [Interval(0, 0.1 + 0.2, 'ɕ "a"'), Interval(0.1 + 0.2, 1, "")]
    assert got.tier("marks").items == [Point(0.5, "rel")]


def _praat_resave(tmp_path, command):
    """手元の Praat に読ませて書き直させる。保存が許されない版なら飛ばす。"""
    praat = find_praat()
    if not praat:
        pytest.skip("Praat not found")
    script = tmp_path / "resave.praat"
    script.write_text("form f\n  sentence src\n  sentence dst\nendform\n"
                      f"tg = Read from file: src$\n{command}: dst$\n", encoding="utf-8")
    src, dst = tmp_path / "src.TextGrid", tmp_path / "dst.TextGrid"
    write_textgrid(src, _tricky())
    r = subprocess.run([praat, "--run", "--no-pref-files", str(script), str(src), str(dst)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        if "FULL-TRUST" in r.stderr:
            pytest.skip("this Praat does not allow saving without full trust")
        pytest.fail(r.stderr)
    return dst


@pytest.mark.parametrize("command", ["Save as text file", "Save as short text file"])
def test_roundtrip_through_praat_app(tmp_path, command):
    """こちらで書く → Praat 本体が読んで書き直す → こちらで読む、で中身が変わらないこと。"""
    assert read_textgrid(_praat_resave(tmp_path, command)) == _tricky()
