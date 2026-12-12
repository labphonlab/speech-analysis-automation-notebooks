"""振幅の指標、ビット深度、クリッピングを測る（第13章）。

    python3 experiments/edit_level.py          # ffmpeg があれば、LUFS を突き合わせる
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import edit                                    # noqa: E402
from speechpipe.measure import measure_formants                # noqa: E402
from speechpipe.spectral import measure_spectrum_shape         # noqa: E402
from speechpipe.synth import static_vowel                      # noqa: E402
from speechpipe.voice import measure_voice                     # noqa: E402

FS = 16000
MALE_A = ((687, 80), (1283, 90), (2600, 120), (3600, 150), (4500, 200))
FEMALE_I = ((346, 80), (2639, 100), (3300, 130), (4100, 160), (5000, 200))
BACK = ((350, 70), (800, 80), (2500, 120), (3500, 150), (4500, 200))


def stimuli(dur: float = 0.6) -> dict:
    """長さと両端のフェードが同じで、中身の違う4つの音。"""
    n = int(dur * FS)
    white = np.random.default_rng(0).standard_normal(n)
    f = np.fft.rfftfreq(n, 1 / FS)
    s = np.fft.irfft(np.fft.rfft(white) * np.exp(-0.5 * ((f - 5500) / 900) ** 2), n)
    raw = {"男声 a": static_vowel(MALE_A, 120, dur).samples,
           "女声 i": static_vowel(FEMALE_I, 220, dur).samples,
           "低い u": static_vowel(BACK, 80, dur).samples,
           "摩擦音 s": s / np.max(np.abs(s))}
    return {k: edit.fade(v, FS, 0.02, 0.02) for k, v in raw.items()}


def scaled(x, kind, target):
    return x * 10 ** (edit.gain_to(x, FS, kind, target) / 20)


def compare_levels() -> None:
    for kind, target in (("peak", -3.0), ("rms", -23.0), ("lufs", -23.0)):
        print(f"\n## {kind} を {target} にそろえる")
        for name, x in stimuli().items():
            y = scaled(x, kind, target)
            print(f"{name:<6} peak {edit.peak_dbfs(y):7.2f}  rms {edit.rms_dbfs(y):7.2f}"
                  f"  lufs {edit.loudness(y, FS).lufs:7.2f}")


def silence_padding() -> None:
    print("\n## 同じ母音の前後に無音を足す")
    x = stimuli()["男声 a"]
    for pad in (0.0, 0.2, 0.5, 1.0):
        z = np.zeros(int(pad * FS))
        y = np.concatenate([z, x, z])
        r = edit.loudness(y, FS)
        print(f"無音 {pad:.1f} s  rms {edit.rms_dbfs(y):7.2f}  lufs {r.lufs:7.2f}"
              f"  区切り {r.n_blocks}（使用 {r.n_used}）")
    print("\n## 短い音")
    for dur in (0.3, 0.39, 0.4, 0.5):
        r = edit.loudness(stimuli(dur)["男声 a"], FS)
        print(f"長さ {dur} s  lufs {r.lufs:7.2f}  区切り {r.n_blocks}")


def praat_scale_intensity() -> None:
    print("\n## Praat の Scale intensity")
    x = stimuli()["男声 a"]
    snd = parselmouth.Sound(x, FS)
    print("戻り値:", snd.scale_intensity(70.0), " rms", round(edit.rms_dbfs(snd.values[0]), 2),
          "dBFS  peak", round(edit.peak_dbfs(snd.values[0]), 2))
    snd.scale_intensity(90.0)
    print("90 dB にすると peak", round(edit.peak_dbfs(snd.values[0]), 2), "dBFS")


def check_against_standard() -> None:
    print("\n## 規格と照らす")

    def sine(f, dbfs, dur, fs=48000):
        return 10 ** (dbfs / 20) * np.sin(2 * np.pi * f * np.arange(int(round(dur * fs))) / fs)

    print("997 Hz 0 dBFS（1チャンネル）:", round(edit.loudness(sine(997, 0, 5), 48000).lufs, 3))
    cases = {1: [(20, -23)], 2: [(20, -33)], 3: [(10, -36), (60, -23), (10, -36)],
             4: [(10, -72), (10, -36), (60, -23), (10, -36), (10, -72)],
             5: [(20, -26), (20.1, -20), (20, -26)]}
    for k, segs in cases.items():          # EBU Tech 3341 の表1、試験 1〜5
        x = np.concatenate([sine(1000, level, dur) for dur, level in segs])
        st = np.stack([x, x], 1)
        line = f"EBU 試験{k}: {edit.loudness(st, 48000).lufs:.3f}"
        if shutil.which("ffmpeg"):
            with tempfile.TemporaryDirectory() as d:
                sf.write(f"{d}/e.wav", st, 48000, subtype="PCM_24")
                err = subprocess.run(["ffmpeg", "-nostats", "-i", f"{d}/e.wav", "-af", "ebur128",
                                      "-f", "null", "-"], capture_output=True, text=True).stderr
            line += f"  ffmpeg ebur128: {re.findall(r'I:\s+(-?[0-9.]+) LUFS', err)[-1]}"
        print(line)


def bit_depth() -> None:
    print("\n## 小さい音を保存してから大きくする（-40 dB して保存し、読んで +40 dB）")
    x = scaled(stimuli()["男声 a"], "peak", -3.0)
    with tempfile.TemporaryDirectory() as d:
        for sub in ("PCM_16", "PCM_24", "FLOAT"):
            sf.write(f"{d}/{sub}.wav", x / 100, FS, subtype=sub)
            y = sf.read(f"{d}/{sub}.wav")[0] * 100
            snr = 10 * np.log10(np.mean(x ** 2) / np.mean((x - y) ** 2))
            print(f"{sub:<7} S/N {snr:6.1f} dB")


def clipping() -> None:
    print("\n## クリッピングしてから下げた音")
    x = scaled(stimuli()["男声 a"], "peak", 0.0)
    with tempfile.TemporaryDirectory() as d:
        for over in (0, 3, 6, 12):
            g = 10 ** (over / 20)
            y = np.clip(x * g, -1, 1) / g * 10 ** (-6 / 20)       # 最後に 6 dB 下げて隠す
            p = f"{d}/c{over}.wav"
            edit.write_wav16(p, y, FS)
            z = edit.read_audio(p)[0]
            fm = measure_formants(p, max_formant=5000)
            sp = measure_spectrum_shape(p, 0.1, 0.5, band=(50.0, None))
            low = edit.resample(z, FS, 11025)
            print(f"超過 {over:2d} dB  peak {edit.peak_dbfs(z):6.2f}  平らな並び "
                  f"{edit.longest_flat_run(z):3d}（変換後 {edit.longest_flat_run(low):2d}）  "
                  f"F1 {fm.median(1, 0.1, 0.5):6.1f}  F2 {fm.median(2, 0.1, 0.5):7.1f}  "
                  f"重心 {sp.cog_hz:6.1f}  HNR {measure_voice(p, 0.1, 0.5).row()['hnr_db']:5.1f}")


def overshoot() -> None:
    print("\n## ピーク -0.1 dBFS の音を変換する")
    for name, x in stimuli().items():
        y = scaled(x, "peak", -0.1)
        for new_fs in (8000, 11025, 44100):
            z = edit.resample(y, FS, new_fs)
            print(f"{name:<6} → {new_fs:5d} Hz  peak {edit.peak_dbfs(z):6.2f} dBFS")


if __name__ == "__main__":
    compare_levels()
    silence_padding()
    praat_scale_intensity()
    check_against_standard()
    bit_depth()
    clipping()
    overshoot()
