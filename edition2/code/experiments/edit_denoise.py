"""雑音を引くと、測定値はどう変わるか（第13章）。

正解の分かる合成音に白色雑音を足し、スペクトル減算（Praat の Reduce noise）と
高域通過（Filter (pass Hann band)）を掛けて、同じ関数で測り直す。

    python3 experiments/edit_denoise.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speechpipe import edit                                    # noqa: E402
from speechpipe.measure import measure_cpp, measure_formants   # noqa: E402
from speechpipe.spectral import measure_spectrum_shape         # noqa: E402
from speechpipe.synth import static_vowel                      # noqa: E402
from speechpipe.timing import detect_silences                  # noqa: E402
from speechpipe.voice import measure_voice                     # noqa: E402

FS = 16000
MALE_A = ((687, 80), (1283, 90), (2600, 120), (3600, 150), (4500, 200))
V, S = (0.5, 1.1), (1.4, 1.7)          # 母音と摩擦音の区間（秒）


def material(snr_db: float, seed: int = 0):
    """無音 0.5 s、母音（後半は減衰）、無音 0.3 s、摩擦音らしい雑音、無音 0.3 s。"""
    rng = np.random.default_rng(seed)
    vowel = static_vowel(MALE_A, f0=100, dur=0.6, fs=FS).samples
    vowel = vowel * np.concatenate([np.ones(int(0.3 * FS)),
                                    10 ** (-np.linspace(0, 40, int(0.3 * FS)) / 20)])
    white = rng.standard_normal(int(0.3 * FS))
    f = np.fft.rfftfreq(white.size, 1 / FS)
    fric = np.fft.irfft(np.fft.rfft(white) * np.exp(-0.5 * ((f - 5500) / 900) ** 2), white.size)
    fric = edit.fade(0.1 * fric / np.max(np.abs(fric)), FS, 0.02, 0.02)
    z = lambda s: np.zeros(int(round(s * FS)))  # noqa: E731
    clean = np.concatenate([z(0.5), vowel, z(0.3), fric, z(0.3)])
    p_speech = np.mean(vowel[: int(0.3 * FS)] ** 2)
    noise = rng.standard_normal(clean.size) * np.sqrt(p_speech / 10 ** (snr_db / 10))
    return clean, clean + noise


def reduce_noise(x):
    out = call(parselmouth.Sound(x, FS), "Reduce noise", 0.0, 0.45, 0.025, 80.0, 10000.0, 40.0,
               -20.0, "spectral-subtraction")
    return np.array(out.values[0])


def highpass(x):
    out = call(parselmouth.Sound(x, FS), "Filter (pass Hann band)", 100.0, 0.0, 100.0)
    return np.array(out.values[0])


def level_at(x, f, t1, t2):
    """t1〜t2 秒の、周波数 f の成分の振幅（dB）。"""
    seg = edit.extract(x, FS, t1, t2).samples
    w = np.hanning(seg.size)
    c = np.sum(seg * w * np.exp(-2j * np.pi * f * np.arange(seg.size) / FS))
    return 20 * np.log10(2 * abs(c) / w.sum())


def measure(x, d: Path) -> dict:
    p = d / "m.wav"
    p.unlink(missing_ok=True)
    edit.write_wav16(p, x, FS)
    fm = measure_formants(str(p), max_formant=5000)
    vm = measure_voice(str(p), 0.52, 0.78)
    sp = measure_spectrum_shape(str(p), S[0] + 0.05, S[1] - 0.05)
    snd = [(a, b) for a, b, lab in detect_silences(str(p), -25.0, 0.1, 0.05).intervals
           if lab == "sounding" and a < 0.8]
    return {"F1 (Hz)": fm.median(1, 0.52, 0.78), "F2 (Hz)": fm.median(2, 0.52, 0.78),
            "HNR (dB)": vm.row()["hnr_db"],
            "CPPS (dB)": measure_cpp(str(p), 0.52, 0.78).value,
            "H1 100 Hz (dB)": level_at(x, 100, 0.52, 0.78),
            "母音の有音区間 (ms)": (snd[0][1] - snd[0][0]) * 1000 if snd else float("nan"),
            "摩擦音の重心 (Hz)": sp.cog_hz, "摩擦音の標準偏差 (Hz)": sp.sd_hz,
            "無音部の RMS (dBFS)": edit.rms_dbfs(edit.extract(x, FS, 0.15, 0.45).samples)}


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for snr in (20, 30):
            runs = []                              # 雑音の乱数の種を変えて10回
            for seed in range(10):
                clean, noisy = material(snr, seed)
                cols = {"雑音なし": clean, "雑音あり": noisy, "雑音除去": reduce_noise(noisy),
                        "高域通過": highpass(noisy)}
                runs.append({k: measure(v, d) for k, v in cols.items()})
            print(f"\n## SNR {snr} dB（10回の中央値 [最小, 最大]）")
            for key in runs[0]["雑音なし"]:
                print(key)
                for k in cols:
                    v = np.array([r[k][key] for r in runs])
                    print(f"    {k}  {np.median(v):9.1f}  [{v.min():.1f}, {v.max():.1f}]")


if __name__ == "__main__":
    main()
