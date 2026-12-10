"""
サンプル音声（合成音）を生成するスクリプト。

このスクリプトが生成するのは、本物の音声録音ではなく、単純な音源フィルタ
モデル（声帯パルス列＋フォルマント共振フィルタ）による合成音である。
Notebookパッケージのコードをエラーなく実行できることを確認するための
プレースホルダーとして用意している。

**重要な注意**：
実際の音声研究・音響分析の学習には、必ず本物の録音音声を使用すること。
ここで生成する合成音は、以下の点で本物の音声と大きく異なる。

- スペクトルの微細構造（声帯振動の非周期性、放射特性など）が単純化されている
- フォルマント帯域幅や振幅関係が実際の発話より単純
- 個人差・調音の連続的変化がない

そのため、この合成音を使った測定結果を実際の研究の参考値として扱っては
ならない。あくまで「コードが動くかどうか」を確認するための道具である。

使い方：
    python generate_sample_audio.py [出力先ディレクトリ]

出力先ディレクトリを省略した場合、このスクリプトと同じ階層に `sample_data/`
フォルダを作成し、そこに書き出す。
"""

import sys
import wave
import struct
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100

# 日本語5母音の目安フォルマント値（成人男性、Peterson & Barney (1952) の
# 測定手法にならった教科書的な目安であり、実測値そのものではない）
VOWEL_FORMANTS = {
    "a": (700, 1200, 2600),
    "i": (300, 2300, 3000),
    "u": (350, 1200, 2500),
    "e": (500, 1800, 2500),
    "o": (500, 900, 2600),
}


def glottal_pulse_train(duration, f0, sample_rate=SAMPLE_RATE):
    """簡易的な声帯パルス列（インパルス列を基にした近似）を生成する。"""
    n_samples = int(duration * sample_rate)
    t = np.arange(n_samples) / sample_rate
    # インパルス列（矩形波の微分に近い簡易近似。倍音を豊富に含む）
    phase = (t * f0) % 1.0
    pulses = np.where(phase < 0.5, 1.0, -1.0)
    return pulses.astype(np.float64)


def formant_resonator(signal, formant_hz, bandwidth_hz, sample_rate=SAMPLE_RATE):
    """1つのフォルマントに対応する2次共振フィルタ（簡易IIR）を適用する。"""
    r = np.exp(-np.pi * bandwidth_hz / sample_rate)
    theta = 2 * np.pi * formant_hz / sample_rate
    a1 = 2 * r * np.cos(theta)
    a2 = -r * r
    out = np.zeros_like(signal)
    for n in range(2, len(signal)):
        out[n] = signal[n] + a1 * out[n - 1] + a2 * out[n - 2]
    return out


def synthesize_vowel(vowel, duration=0.5, f0=110, sample_rate=SAMPLE_RATE):
    """指定した母音に対応する簡易合成音を生成する（成人男性の目安F0・フォルマント）。"""
    f1, f2, f3 = VOWEL_FORMANTS[vowel]
    source = glottal_pulse_train(duration, f0, sample_rate)

    # 各フォルマント共振器を並列に適用して加算する（並列フォルマント合成）。
    # カスケード接続は共振同士が干渉し、測定されるフォルマントが目標値から
    # ずれやすいため、並列合成を採用している。
    signal = np.zeros_like(source)
    for formant_hz in (f1, f2, f3):
        signal += formant_resonator(source, formant_hz, 60, sample_rate)

    # 正規化とフェードイン・フェードアウト（クリック音防止）
    signal = signal / (np.max(np.abs(signal)) + 1e-10) * 0.7
    fade_len = int(0.01 * sample_rate)
    fade = np.linspace(0, 1, fade_len)
    signal[:fade_len] *= fade
    signal[-fade_len:] *= fade[::-1]
    return signal


def save_wav(path, signal, sample_rate=SAMPLE_RATE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    int_signal = np.clip(signal * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(struct.pack(f"<{len(int_signal)}h", *int_signal))
    print(f" 生成: {path}")


def main(out_dir):
    out_dir = Path(out_dir)

    # 基本サンプル（第1〜10章の汎用的な例で使う想定）
    sample = synthesize_vowel("a", duration=0.6, f0=110)
    save_wav(out_dir / "sample.wav", sample)

    # 5母音（フォルマント分析章の例で使う想定）
    for vowel in VOWEL_FORMANTS:
        signal = synthesize_vowel(vowel, duration=0.4, f0=110)
        save_wav(out_dir / f"vowel_{vowel}.wav", signal)

    print(
        "\n合成音の生成が完了した。これらはあくまでコード動作確認用の"
        "プレースホルダーであり、実際の音声研究には本物の録音を使用すること。"
    )


if __name__ == "__main__":
    default_dir = Path(__file__).parent / "sample_data"
    target_dir = sys.argv[1] if len(sys.argv) > 1 else default_dir
    main(target_dir)
