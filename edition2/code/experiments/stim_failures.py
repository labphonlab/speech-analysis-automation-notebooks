"""第15章の比較: 刺激の作り方を誤ると何が起きるかを、数値で出す。

使い方: edition2/code/ で python3 experiments/stim_failures.py
何もファイルを残さない。
"""
import sys
from pathlib import Path

import numpy as np
import parselmouth

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import edit, stimuli  # noqa: E402
from speechpipe.manipulate import (DurationChange, F0Change, continuum,  # noqa: E402
                                   resynthesize, shift_formant)
from speechpipe.synth import FS, stop_vowel  # noqa: E402
from speechpipe.vot import find_release, find_voicing_onset, prevoicing_check, vot_ms  # noqa: E402


def token(vot):
    sig, truth = stop_vowel(vot)
    return {"x": sig.samples, "fs": sig.fs,
            "release": truth["release"], "voicing": truth["voicing"]}


def measured_vot(y, fs=FS):
    return vot_ms(find_release(y, fs), find_voicing_onset(parselmouth.Sound(y, fs)))


def spacing():
    print("--- 100〜200 ms の5段。等差と等比")
    for scale in ("linear", "log"):
        v = continuum(100, 200, 5, scale)
        print(f"{scale:<7}", v.round(1), " 隣の比", (v[1:] / v[:-1]).round(3))


def vot_methods():
    long, short, lead = token(80), token(0), token(-90)
    print("--- VOT の切り貼り。指定と測定値（ms）")
    print("指定   元の時間で切る  周期の切れ目から  母音の長さを保つ(全長ms)")
    for v in (10, 20, 30, 40, 50, 60):
        a, _ = stimuli.splice_vot(long, short, v, align="none")
        b, _ = stimuli.splice_vot(long, short, v)
        c, _ = stimuli.splice_vot(long, short, v, keep="vowel")
        print(f"{v:>3} {measured_vot(a):12.1f} {measured_vot(b):14.1f}"
              f" {measured_vot(c):14.1f} ({c.size / FS * 1000:.1f})  長さ {b.size / FS * 1000:.1f}")
    print("--- 0 と負の値（先行有声を足す）")
    for v in (0, -20, -40, -60):
        y, _ = stimuli.splice_vot(long, short, v, lead=lead)
        rel = find_release(y, FS)
        chk = prevoicing_check(y, FS, rel, 0.02)        # 声門パルスの検出とは別の方法（自己相関）
        value = measured_vot(y)
        print(f"指定 {v:>4}  測定 {value:7.1f}   破裂前 20 ms: RMS {chk['rms']:.4f}"
              f"  自己相関 r {chk['r']:.2f}（周期 {chk['lag_ms']:.2f} ms）")
        if v < 0 and (not np.isfinite(value) or value >= 0):
            print("  採用保留: 周期性の検査窓から有声開始時刻は確定できない")


def leveling():
    """持続時間の段で、ファイル全体の RMS をそろえた場合と、母音でそろえた場合。"""
    x, _ = stimuli.synth_vowel(120, 120)
    print("--- 持続時間の段と、そろえ方による母音の RMS（目標 -23 dBFS）")
    for ms in (100, 141.4, 200):
        k = (ms / 1000 - 0.04) / 0.16
        y = resynthesize(x, FS, duration=DurationChange(k, 0.12, 0.28)).samples
        whole = y * 10 ** (edit.gain_to(y, FS, "rms", -23.0) / 20)
        part = y * 10 ** (edit.gain_to(y, FS, "rms", -23.0, (0.11, 0.1 + ms / 1000 - 0.01)) / 20)
        vowel = lambda z: edit.rms_dbfs(edit.extract(z, FS, 0.11, 0.1 + ms / 1000 - 0.01).samples)  # noqa: E731,B023
        print(f"{ms:6.1f} ms: 全体でそろえる {vowel(whole):7.2f}   母音でそろえる {vowel(part):7.2f}")


def dc_removal():
    x, _ = stimuli.synth_vowel(125, 115)
    print("--- 直流の偏り（母音の区間の平均値）")
    print("操作    そのまま  全体の平均を引く  高域通過 40 Hz   RMS の差(dB)")
    for st in (0, 4, 12):
        y = resynthesize(x, FS, f0=F0Change("shift_st", st)).samples
        v = lambda z: float(np.mean(edit.extract(z, FS, 0.11, 0.29).samples))  # noqa: E731
        h = stimuli.highpass(y, FS, 40.0)
        d = edit.rms_dbfs(edit.extract(h, FS, 0.11, 0.29).samples) - \
            edit.rms_dbfs(edit.extract(y, FS, 0.11, 0.29).samples)
        print(f"{st:+3d} st {v(y):9.4f} {v(y - y.mean()):12.4f} {v(h):14.4f} {d:+12.2f}")


def bursts():
    """破裂を含む区間まで伸ばすと、破裂が複製される。"""
    sig, truth = stop_vowel(30)
    i = int(truth["release"] * FS)
    burst = sig.samples[i:i + int(0.003 * FS)]
    print("--- VOT 30 ms の音を伸ばしたときの破裂の数")
    for k in (1.0, 1.5, 2.0):
        whole = resynthesize(sig.samples, FS, duration=DurationChange(k)).samples
        part = resynthesize(sig.samples, FS,
                            duration=DurationChange(k, truth["voicing"] + 0.02,
                                                    truth["voicing"] + 0.23)).samples
        print(f"x{k}: 全体 {stimuli.count_bursts(whole, burst, FS)}"
              f"  母音の中だけ {stimuli.count_bursts(part, burst, FS)}")


def edge_frames():
    """母音の両端のフレームは、分析の窓が無音にかかるので、有声の判定が揺れる。"""
    import tempfile

    from speechpipe.manipulate import f0_track

    def frame(y, fs, t0):
        p = parselmouth.Sound(np.asarray(y, float), fs).to_pitch_ac(
            pitch_floor=75.0, pitch_ceiling=400.0)
        i = int(np.argmin(np.abs(np.array(p.xs()) - t0)))
        return p.selected_array["frequency"][i], p.selected_array["strength"][i]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        x, _ = stimuli.synth_vowel(125, 115)            # 母音は 0.10〜0.30 s
        edit.write_wav16(tmp / "rec.wav", x, FS)
        spec = stimuli.load_spec(Path(__file__).resolve().parent / "stim_spec.yaml")
        spec["continua"] = [spec["continua"][0]]        # F0 の段だけ。素材はファイル
        spec["continua"][0]["source"] = {"file": str(tmp / "rec.wav"), "vowel": [0.1, 0.3]}
        rows = stimuli.build(spec, tmp / "out")
        cells = lambda y, fs: "  ".join(  # noqa: E731
            "%6.1f Hz %.2f" % frame(y, fs, t) for t in (0.10, 0.11, 0.12))
        print("--- 母音の端のフレームの F0 と強さ（raw autocorrelation の窓は 3/75 = 40 ms）")
        print("             0.10 s          0.11 s          0.12 s")
        print(f"素材      {cells(x, FS)}")
        for r in rows:
            y, fs = edit.read_audio(tmp / "out" / r["output"])
            print(f"{r['value']:+.0f} st     {cells(y, fs)}")
        t, f0 = f0_track(x, FS)
        n_all = int(np.isfinite(f0).sum())
        n_cut = int(np.isfinite(stimuli.mask_edges((t, f0), [0.1, 0.3])[1]).sum())
        print(f"素材から測った参照の有声フレーム {n_all}（1 つ落ちると {1 / n_all:.1%}）、"
              f"端 20 ms を外すと {n_cut}（{1 / n_cut:.1%}）")
        print("比べたフレーム数", [r["n_frames"] for r in rows],
              " 無声になった割合", [round(r["lost_voiced"], 4) for r in rows],
              " 合否", [r["status"] for r in rows])


def formant_edges():
    """フォルマントの操作を、無音を含むファイル全体に掛けた場合。"""
    x, _ = stimuli.synth_vowel(120, 120, voiced_s=0.3)
    x = edit.to_pcm16(x) / 32768          # 生成の流れと同じく、16 ビットの素材にする
    spec = stimuli.load_spec(Path(__file__).resolve().parent / "stim_spec.yaml")
    edge_max = {**stimuli.CHECKS, **spec.get("checks", {})}["edge_max"]
    print("--- F2 の操作を無音まで通した場合の、両端 5 ms の振幅の最大（元は 0）")
    print(f"              操作の直後   無音の部分   後処理の後（検査の許容 {edge_max}）")
    for hz in (-200, -100, 0, 100, 200):
        y, fs = shift_formant(x, FS, 2, hz)
        n = int(0.005 * fs)
        silent = np.abs(np.r_[y[:int(0.08 * fs)], y[-int(0.08 * fs):]]).max()
        z, fs2, _ = stimuli.finish(y, fs, spec, (0.11, 0.39))
        m = int(0.005 * fs2)
        after = max(np.abs(z[:m]).max(), np.abs(z[-m:]).max())
        print(f"{hz:+4d} Hz: 両端 {max(np.abs(y[:n]).max(), np.abs(y[-n:]).max()):.4f}"
              f"  無音の部分 {silent:.4f}  後処理の後 {after:.4f}"
              f"  {'指摘される' if after > edge_max else '通る'}")


if __name__ == "__main__":
    spacing()
    vot_methods()
    edge_frames()
    leveling()
    dc_removal()
    bursts()
    formant_edges()
