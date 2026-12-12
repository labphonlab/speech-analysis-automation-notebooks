"""音の提示の時刻を、折り返しの録音で実測する（第16章）。

  /path/to/psychopy/python code/experiments/psychopy_timing.py --device "BlackHole 2ch"
  ...                      --mode scheduled --n 12 --isi 0.4

やっていること: 仮想の折り返しデバイス（macOS の BlackHole、Windows の VB-CABLE など）に
PsychoPy の Sound で短い純音を鳴らし、同じデバイスの入力を psychtoolbox で録る。録れた信号の
中で音が始まった標本の位置から、音が出た時刻を psychtoolbox の時計（GetSecs）に直し、
鳴らすよう指示した時刻と比べる。折り返しは数値のまま通るので、無音は厳密に 0 になり、
立ち上がりの標本を1標本の精度で見つけられる。

測れるのと測れないもの:
- 測れる: 指示した時刻からの遅れ、連続して鳴らしたときの間隔のばらつき、
  標本化周波数の変換、音量の指定が振幅にどう効くか。
- 測れない: D/A 変換器・増幅器・ヘッドホンの遅れ（折り返しはそこを通らない）と、音圧。
  実機の遅れは、マイクかループバックの箱を使って別に測る。音圧は騒音計で測る（校正の節）。

注意: 折り返しデバイスの録音側と、PsychoPy の再生側を同時に開く順序には決まりがある。
本スクリプトは、先に再生の stream を開き、後から録音の stream を開く。逆の順序では、
CoreAudio が2つめの stream を開けず、録音が無音になった（本書の環境）。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

FADE_S = 0.002


def make_beep(path, fs: int, dur: float = 0.100, hz: float = 1000.0, amp: float = 0.5):
    """両端に短いフェードを掛けた純音を書く。端の1標本はちょうど 0 になる。"""
    n = int(round(dur * fs))
    t = (np.arange(n) + 0.5) / fs
    x = amp * np.sin(2 * np.pi * hz * t)
    k = int(round(FADE_S * fs))
    x[:k] *= np.linspace(0.0, 1.0, k)
    x[-k:] *= np.linspace(1.0, 0.0, k)
    sf.write(path, x.astype("float32"), fs)
    return x


def burst_starts(signal: np.ndarray, min_gap_s: float, fs: int) -> np.ndarray:
    """厳密に 0 でない標本のかたまりの、先頭の位置（標本）を返す。"""
    nz = np.flatnonzero(signal != 0.0)
    if nz.size == 0:
        return np.array([], dtype=int)
    gaps = np.flatnonzero(np.diff(nz) > int(min_gap_s * fs))
    return np.r_[nz[0], nz[gaps + 1]]


def run(device: str, *, mode: str = "scheduled", n: int = 12, isi: float = 0.4,
        file_fs: int = 44100, device_fs: int = 44100, latency_class: int = 1,
        volume: float = 1.0, lead: float = 0.3, outdir: Path | None = None) -> dict:
    import psychtoolbox as ptb
    from psychtoolbox import audio
    from psychopy.hardware.speaker import SpeakerDevice
    from psychopy.sound import Sound

    outdir = Path(outdir or ".")
    outdir.mkdir(parents=True, exist_ok=True)
    beep = outdir / "timing_beep.wav"
    make_beep(beep, file_fs)

    speaker = SpeakerDevice(name=device, latencyClass=latency_class)
    sound = Sound(str(beep), speaker=speaker, sampleRate=file_fs, volume=volume)
    index = int(speaker.index) if speaker.index is not None else None

    capture = audio.Stream(device_id=index, mode=2, latency_class=1,
                           freq=device_fs, channels=2)
    capture.get_audio_data(secs_allocate=n * isi + 4.0)
    capture.start(repetitions=0)
    time.sleep(0.4)
    capture_t0 = capture.status["CaptureStartTime"]

    requested, reported = [], []
    t0 = ptb.GetSecs()
    for k in range(n):
        want = t0 + lead + k * isi
        while ptb.GetSecs() < want - 0.12:
            time.sleep(0.004)
        sound.stop(log=False)
        if mode == "scheduled":
            sound.play(when=want, log=False)
        elif mode == "immediate":
            want = ptb.GetSecs()
            sound.play(log=False)
        else:
            raise ValueError("mode は scheduled か immediate")
        while ptb.GetSecs() < want + 0.2:
            time.sleep(0.004)
        status = sound.statusDetailed
        requested.append(want)
        reported.append({"start": status["StartTime"],
                         "predicted_latency_ms": round(status["PredictedLatency"] * 1000, 3),
                         "stream_fs": status["SampleRate"], "xruns": status["XRuns"]})
    time.sleep(0.3)
    capture.stop()
    data = capture.get_audio_data()
    capture.close()

    arr = np.asarray(data[0])
    ch = arr[0] if arr.ndim == 2 and arr.shape[0] == 2 else arr[:, 0]
    wav = outdir / f"timing_{mode}_lc{latency_class}_fs{file_fs}.wav"
    sf.write(wav, ch, device_fs)

    starts = burst_starts(ch, min_gap_s=isi / 2, fs=device_fs)
    # 端の1標本は 0 なので、立ち上がりはその1標本前にある
    onset = capture_t0 + (starts - 1) / device_fs
    out = {"device": device, "device_index": index, "mode": mode,
           "latency_class": latency_class, "file_fs": file_fs, "device_fs": device_fs,
           "volume": volume, "n_requested": n, "n_detected": int(starts.size),
           "sample_ms": round(1000 / device_fs, 4),
           "stream_fs": reported[0]["stream_fs"],
           "predicted_latency_ms": reported[0]["predicted_latency_ms"],
           "xruns": sum(r["xruns"] for r in reported),
           "peak": round(float(np.abs(ch).max()), 6), "capture": str(wav)}
    if starts.size:
        lat = (onset - np.array(requested[:starts.size])) * 1000.0
        trials = wav.with_name(wav.stem + "_trials.csv")
        with open(trials, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["trial", "requested_s", "onset_s", "latency_ms"])
            for i, (rq, on, ms) in enumerate(zip(requested, onset, lat), 1):
                w.writerow([i, f"{rq:.6f}", f"{on:.6f}", f"{ms:.4f}"])
        out["trials"] = str(trials)
        out |= {"latency_mean_ms": round(float(lat.mean()), 4),
                "latency_sd_ms": round(float(lat.std(ddof=1)), 4) if lat.size > 1 else 0.0,
                "latency_min_ms": round(float(lat.min()), 4),
                "latency_max_ms": round(float(lat.max()), 4)}
        if starts.size > 1:
            d = np.diff(starts) / device_fs * 1000.0
            out |= {"isi_mean_ms": round(float(d.mean()), 6),
                    "isi_sd_ms": round(float(d.std(ddof=1)), 6),
                    "isi_range_ms": round(float(d.max() - d.min()), 6)}
        first = ch[starts[0]:starts[0] + int(0.12 * device_fs)]
        nz = np.flatnonzero(first != 0.0)
        seg = first[nz[0]:nz[-1] + 1]
        spectrum = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
        out |= {"burst_len_ms": round(seg.size / device_fs * 1000, 4),
                "burst_peak_hz": round(float(np.argmax(spectrum) * device_fs / seg.size), 1)}
    return out


def load_times(device: str, durations=(0.1, 0.5, 2.0, 10.0), repeats: int = 5) -> list[dict]:
    """WAV を Sound にする時間を、長さごとに測る。1回目は捨てる。"""
    from psychopy.hardware.speaker import SpeakerDevice
    from psychopy.sound import Sound

    speaker = SpeakerDevice(name=device, latencyClass=1)
    rows = []
    for dur in durations:
        path = f"load_{dur}.wav"
        make_beep(path, 44100, dur=dur, hz=440.0, amp=0.4)
        Sound(path, speaker=speaker, sampleRate=44100)
        taken = []
        for _ in range(repeats):
            a = time.perf_counter()
            Sound(path, speaker=speaker, sampleRate=44100)
            taken.append(time.perf_counter() - a)
        rows.append({"dur_s": dur, "median_ms": round(float(np.median(taken)) * 1000, 3),
                     "max_ms": round(max(taken) * 1000, 3)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="BlackHole 2ch", help="折り返しデバイスの名前")
    ap.add_argument("--mode", default="scheduled", choices=("scheduled", "immediate"))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--isi", type=float, default=0.4)
    ap.add_argument("--file-fs", type=int, default=44100)
    ap.add_argument("--device-fs", type=int, default=44100)
    ap.add_argument("--latency-class", type=int, default=1)
    ap.add_argument("--volume", type=float, default=1.0)
    ap.add_argument("--load-times", action="store_true", help="読み込みの時間も測る")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    rec = run(a.device, mode=a.mode, n=a.n, isi=a.isi, file_fs=a.file_fs,
              device_fs=a.device_fs, latency_class=a.latency_class,
              volume=a.volume, outdir=Path(a.out))
    rec["timing_scope"] = {
        "digital_loopback_onset": "measured_in_ptb_clock",
        "acoustic_onset": "unmeasured",
        "sound_pressure": "unmeasured",
        "screen_light_onset": "unmeasured",
        "physical_key_delay": "unmeasured",
    }
    print(json.dumps(rec, ensure_ascii=False, indent=1))
    if rec["n_detected"] != rec["n_requested"]:
        print(f"!! 鳴らした {rec['n_requested']} のうち {rec['n_detected']} しか録れていない")
    if a.load_times:
        print(json.dumps(load_times(a.device), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
