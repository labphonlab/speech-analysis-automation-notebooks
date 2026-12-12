"""PsychoPy の環境を報告する（第16章）。入稿前と実験の前に毎回これを走らせて記録に残す。

  /path/to/psychopy/python code/experiments/psychopy_env.py

出すもの: PsychoPy と psychtoolbox の版、prefs に書かれた音の後端の順、実際に選ばれる後端、
出力に使えるデバイスと、それぞれが報告する出力の遅れ、キーボードの後端。
数値はこの計算機のもので、別の計算機では違う。
"""
from __future__ import annotations

import json
import platform
import sys


def report() -> dict:
    import psychopy
    from psychopy import prefs
    from psychopy.sound import Sound

    out: dict = {
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": sys.version.split()[0],
        "psychopy": psychopy.__version__,
        "prefs_audioLib": list(prefs.hardware["audioLib"]),
        "prefs_audioDevice": list(prefs.hardware["audioDevice"]),
        "prefs_audioDriver": prefs.hardware["audioDriver"],
        "known_backends": sorted(Sound.getBackends()),
    }
    try:
        out["resolved_backend"] = Sound.resolveBackend().__name__
    except Exception as exc:                                   # pragma: no cover
        out["resolved_backend"] = f"{type(exc).__name__}: {exc}"

    try:
        import psychtoolbox
        from psychtoolbox import audio
        out["psychtoolbox"] = psychtoolbox.__version__
        devices = []
        for d in audio.get_devices():
            if d["NrOutputChannels"] < 1:
                continue
            devices.append({"index": int(d["DeviceIndex"]), "name": d["DeviceName"],
                            "api": d["HostAudioAPIName"],
                            "out_channels": int(d["NrOutputChannels"]),
                            "in_channels": int(d["NrInputChannels"]),
                            "default_fs": d["DefaultSampleRate"],
                            "low_out_latency_ms": round(d["LowOutputLatency"] * 1000, 3),
                            "high_out_latency_ms": round(d["HighOutputLatency"] * 1000, 3)})
        out["output_devices"] = devices
    except Exception as exc:                                   # pragma: no cover
        out["psychtoolbox"] = f"{type(exc).__name__}: {exc}"

    try:
        from psychopy.hardware import keyboard
        out["keyboard_havePTB"] = bool(keyboard.havePTB)
    except Exception as exc:                                   # pragma: no cover
        out["keyboard_havePTB"] = f"{type(exc).__name__}: {exc}"
    return out


def main() -> None:
    rec = report()
    print(json.dumps(rec, ensure_ascii=False, indent=1))
    print("\n--- 要点 ---")
    print(f"PsychoPy {rec['psychopy']} / 後端 {rec.get('resolved_backend')}")
    for d in rec.get("output_devices", []):
        print(f"  [{d['index']}] {d['name']}  出力 {d['out_channels']} ch  "
              f"{d['default_fs']:.0f} Hz  遅れ {d['low_out_latency_ms']}–"
              f"{d['high_out_latency_ms']} ms（engine の報告）")
    print("この遅れは engine の報告である。耳に届く時刻は、別に実測する"
          "（experiments/psychopy_timing.py）。")


if __name__ == "__main__":
    main()
