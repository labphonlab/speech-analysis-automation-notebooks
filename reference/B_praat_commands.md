<!-- 『音声分析自動化マニュアル』（音声学ライブラリ 第2巻、語音出版）付録Bの本体。
     紙版では巻末に案内だけを置き、全文はここで配布する。電子版には全文が入っている。
     正本は書籍リポジトリ speech-analysis-automation/reference/。-->

# 付録B　Praatコマンド対照表

## B.1　音声読み込み・保存

| Praat GUI | Parselmouth |
|---|---|
| Open → Read from file... | `parselmouth.Sound('file.wav')` |
| Save → Save as WAV file... | `sound.save('file.wav', 'WAV')` |
| Save → Save as AIFF file... | `sound.save('file.aiff', 'AIFF')` |

## B.2　音声分析

| Praat GUI | Parselmouth |
|---|---|
| Analyze spectrum → To Pitch... | `sound.to_pitch()` |
| Analyze formant → To Formant (burg)... | `sound.to_formant_burg()` |
| Analyze spectrum → To Spectrogram... | `sound.to_spectrogram()` |
| Analyze periodicity → To Intensity... | `sound.to_intensity()` |
| Analyze pulses → To PointProcess (periodic, cc)... | `praat.call([sound, pitch], "To PointProcess (cc)")` |
| Analyze periodicity → To Harmonicity (cc)... | `sound.to_harmonicity_cc()` |

## B.3　音声編集

| Praat GUI | Praat script | Parselmouth |
|---|---|---|
| Edit → Cut | `Extract part...` | `sound.extract_part(from, to)` |
| Convert → Extract one channel | `Extract one channel...` | `sound.extract_channel(1)` |
| Convert → Resample... | `Resample...` | `sound.resample(new_freq)` |
| Modify → Scale peak... | `Scale peak...` | `sound.scale_peak(0.99)` |
| Modify → Scale intensity... | `Scale intensity...` | `sound.scale_intensity(70)` |

## B.4　音声操作（Manipulation）

| Praat GUI | Praat script | Parselmouth |
|---|---|---|
| Manipulate → To Manipulation... | `To Manipulation...` | `praat.call(snd, "To Manipulation", ...)` |
| Edit → Multiply pitches... | `Multiply pitches...` | `multiply_pitch(manip, from, to, factor)`（第12章のヘルパー。Manipulationへの直接呼び出しは不可） |
| Edit → Shift pitches... | `Shift pitches...` | `shift_pitch(manip, from, to, shift)`（第12章のヘルパー。Manipulationへの直接呼び出しは不可） |
| Edit → Add duration point at... | `Add duration point at...` | `add_duration_point(manip, time, rel_dur)`（第13章のヘルパー。Manipulationへの直接呼び出しは不可） |
| Publish → Get resynthesis (overlap-add) | `Get resynthesis (overlap-add)` | `praat.call(manip, "Get resynthesis (overlap-add)")` |

**注**：Praat scriptの列は、Praat script（GUIのメニュー操作をスクリプト化したもの）上でのコマンド名を示す。これらのコマンドはPraat script上ではManipulationオブジェクトに対して直接実行できるが、Parselmouth（`parselmouth.praat.call()`）経由で同じコマンド名をManipulationオブジェクトに渡すと`PraatError`になる。Parselmouthでピッチ・持続時間を操作する場合は、必ず「抽出（Extract pitch/duration tier）→変更→書き戻し（Replace pitch/duration tier）」という3段階の手順を踏む必要があり、上表右列のヘルパー関数はその手順をまとめたものである（詳細は第12章・第13章、および付録A.4.2〜A.4.3参照）。

## B.5　Query（情報取得）

| Praat GUI | Praat script | Parselmouth |
|---|---|---|
| Query → Get mean... (Pitch) | `Get mean...` | `praat.call(pitch, "Get mean", ...)` |
| Query → Get mean... (Formant) | `Get mean...` | `praat.call(formant, "Get mean", ...)` |
| Query → Get value at time... | `Get value at time...` | `praat.call(obj, "Get value at time", ...)` |
| Query → Get standard deviation... | `Get standard deviation...` | `praat.call(pitch, "Get standard deviation", ...)` |
