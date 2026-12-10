<!-- 『音声分析自動化マニュアル』（音声学ライブラリ 第2巻、語音出版）付録Aの本体。
     紙版では巻末に案内だけを置き、全文はここで配布する。電子版には全文が入っている。
     正本は書籍リポジトリ speech-analysis-automation/reference/。-->

# 付録A　Parselmouth主要関数一覧

## A.1　Soundオブジェクト

### A.1.1　音声の読み込み・保存

| 関数 | 説明 | 例 |
|---|---|---|
| `parselmouth.Sound(path)` | 音声ファイルを読み込む | `snd = parselmouth.Sound('audio.wav')` |
| `sound.save(path, format)` | 音声を保存 | `snd.save('output.wav', 'WAV')` |
| `parselmouth.Sound(values, sampling_frequency)` | 配列から音声作成 | `snd = parselmouth.Sound(arr, 44100)` |

### A.1.2　音声の基本情報

| 属性 | 説明 | 例 |
|---|---|---|
| `sound.duration` | 持続時間（秒） | `dur = snd.duration` |
| `sound.sampling_frequency` | サンプリング周波数（Hz） | `fs = snd.sampling_frequency` |
| `sound.n_samples` | サンプル数 | `n = snd.n_samples` |
| `sound.n_channels` | チャンネル数 | `ch = snd.n_channels` |
| `sound.values` | 音声データ（numpy配列） | `data = snd.values` |

### A.1.3　音声の操作

| 関数 | 説明 | Praat GUI対応 |
|---|---|---|
| `sound.extract_part(from_time, to_time)` | 部分抽出 | Select → Extract selection |
| `sound.extract_channel(channel)` | チャンネル抽出 | Convert → Extract one channel |
| `sound.resample(new_frequency)` | リサンプリング | Convert → Resample... |
| `sound.scale_peak(new_peak)` | ピーク正規化（**破壊的**。`sound`自体を書き換え、戻り値は`None`） | Modify → Scale peak... |
| `sound.scale_intensity(new_intensity)` | 音圧正規化（**破壊的**。`sound`自体を書き換え、戻り値は`None`） | Modify → Scale intensity... |

**注意**：`extract_part()`や`resample()`は新しい`Sound`オブジェクトを返すのに対し、`scale_peak()`と`scale_intensity()`は元の`Sound`オブジェクトをその場で書き換え、戻り値は`None`である。`scaled = snd.scale_peak(0.99)`のように代入すると、`scaled`は`None`になってしまう。

**コード例**：
```python
import parselmouth

snd = parselmouth.Sound('input.wav')
part = snd.extract_part(0.5, 1.5)  # 0.5〜1.5秒を抽出（新しいオブジェクトを返す）
resampled = snd.resample(16000)    # 16kHzにリサンプリング（新しいオブジェクトを返す）
snd.scale_peak(0.99)               # ピークを0.99に正規化（sndをその場で書き換える）
```

## A.2　Pitchオブジェクト

### A.2.1　ピッチ抽出

| 関数 | 説明 | パラメータ |
|---|---|---|
| `sound.to_pitch()` | ピッチ抽出（自動） | デフォルト設定 |
| `sound.to_pitch(time_step, pitch_floor, pitch_ceiling)` | ピッチ抽出（詳細） | 時間ステップ、下限、上限 |
| `sound.to_pitch_ac()` | 自己相関法 | 精度重視 |
| `sound.to_pitch_cc()` | 相互相関法 | 速度重視 |

**パラメータの推奨値**：
- `time_step`: 0.01（10ms）
- `pitch_floor`: 75（男性）、100（女性）
- `pitch_ceiling`: 500（男性）、600（女性）

**コード例**：
```python
# デフォルト
pitch = snd.to_pitch()

# カスタム設定
pitch = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
```

### A.2.2　ピッチ情報の取得

| 関数 | 説明 | Praat GUI対応 |
|---|---|---|
| `pitch.selected_array['frequency']` | F0配列取得 | - |
| `pitch.xs()` | 時間配列取得 | - |
| `praat.call(pitch, "Get mean", from, to, unit)` | 平均F0 | Query → Get mean... |
| `praat.call(pitch, "Get minimum", from, to, unit, interpolation)` | 最小F0 | Query → Get minimum... |
| `praat.call(pitch, "Get maximum", from, to, unit, interpolation)` | 最大F0 | Query → Get maximum... |
| `praat.call(pitch, "Get standard deviation", from, to, unit)` | 標準偏差 | Query → Get standard deviation... |

**コード例**：
```python
# F0配列
f0_values = pitch.selected_array['frequency']
times = pitch.xs()

# 統計値
mean_f0 = parselmouth.praat.call(pitch, "Get mean", 0, 0, "Hertz")
sd_f0 = parselmouth.praat.call(pitch, "Get standard deviation", 0, 0, "Hertz")
```

## A.3　Formantオブジェクト

### A.3.1　フォルマント抽出

| 関数 | 説明 | パラメータ |
|---|---|---|
| `sound.to_formant_burg()` | Burg法（推奨） | デフォルト |
| `sound.to_formant_burg(time_step, max_number_of_formants, maximum_formant, window_length, pre_emphasis_from)` | Burg法（詳細） | 各種設定 |

**パラメータの推奨値**：
- `time_step`: 0.01（10ms）
- `max_number_of_formants`: 5
- `maximum_formant`: 5500（男性）、5800（女性）
- `window_length`: 0.025（25ms）
- `pre_emphasis_from`: 50（Hz）

**コード例**：
```python
# デフォルト
formant = snd.to_formant_burg()

# カスタム設定（女性）
formant = snd.to_formant_burg(
    time_step=0.01,
    max_number_of_formants=5,
    maximum_formant=5800
)
```

### A.3.2　フォルマント情報の取得

| 関数 | 説明 | Praat GUI対応 |
|---|---|---|
| `praat.call(formant, "Get mean", formant_number, from, to, unit)` | 平均フォルマント | Query → Get mean... |
| `praat.call(formant, "Get value at time", formant_number, time, unit, interpolation)` | 特定時点の値 | Query → Get value at time... |
| `praat.call(formant, "Get bandwidth at time", formant_number, time, unit, interpolation)` | 帯域幅 | Query → Get bandwidth at time... |

**コード例**：
```python
# F1、F2の平均
f1 = parselmouth.praat.call(formant, "Get mean", 1, 0, 0, "Hertz")
f2 = parselmouth.praat.call(formant, "Get mean", 2, 0, 0, "Hertz")

# 特定時点（0.5秒）のF1
f1_at_0p5 = parselmouth.praat.call(formant, "Get value at time", 1, 0.5, "Hertz", "Linear")
```

## A.4　Manipulationオブジェクト

### A.4.1　Manipulation作成

| 関数 | 説明 | Praat GUI対応 |
|---|---|---|
| `praat.call(sound, "To Manipulation", time_step, pitch_floor, pitch_ceiling)` | Manipulation作成 | Manipulate → To Manipulation... |

### A.4.2　ピッチ操作

**重要**：`"Multiply pitches"`や`"Shift pitches"`は、Praat GUIのメニュー名としては存在するが、Manipulationオブジェクトに対して直接呼び出せるコマンド名ではない。実際には、Manipulationからピッチ曲線（PitchTier）を**抽出**し、抽出したPitchTierに`"Multiply frequencies"`や`"Shift frequencies"`を適用してから、変更後のPitchTierをManipulationに**書き戻す**、という3段階の手順が必要になる。この手順は第12章「ピッチ操作のための補助関数」で`multiply_pitch()`・`shift_pitch()`・`set_pitch_points()`として定義済みなので、以下ではその呼び出し方だけを示す。

| 関数 | 説明 | Praat GUI対応 |
|---|---|---|
| `multiply_pitch(manipulation, from_time, to_time, factor)`（第12章のヘルパー） | ピッチ倍率変更 | Edit → Multiply pitches... |
| `shift_pitch(manipulation, from_time, to_time, shift, unit="Hertz")`（第12章のヘルパー） | ピッチシフト（Hz） | Edit → Shift pitches... |

### A.4.3　持続時間操作

**重要**：`"Add duration point at"`も同様に、Manipulationオブジェクトへ直接呼び出せるコマンドではない。Manipulationから持続時間曲線（DurationTier）を抽出し、`"Add point"`で点を追加してから書き戻す。第13章で定義済みの`add_duration_point()`ヘルパーを使う。

| 関数 | 説明 | Praat GUI対応 |
|---|---|---|
| `add_duration_point(manipulation, time, relative_duration)`（第13章のヘルパー） | 持続時間点追加 | Edit → Add duration point at... |

### A.4.4　再合成

| 関数 | 説明 | Praat GUI対応 |
|---|---|---|
| `praat.call(manipulation, "Get resynthesis (overlap-add)")` | PSOLA再合成 | Publish → Get resynthesis (overlap-add) |

**コード例**（`multiply_pitch()`・`add_duration_point()`は第12章・第13章で定義したヘルパー関数）：
```python
# Manipulation作成
manipulation = parselmouth.praat.call(snd, "To Manipulation", 0.01, 75, 600)

# ピッチを1.2倍（範囲は必ず具体的な時刻で指定する。(0, 0)は「時間範囲全体」の省略記法として機能しない）
multiply_pitch(manipulation, 0, snd.duration, 1.2)

# 持続時間を0.8倍
add_duration_point(manipulation, 0, 0.8)
add_duration_point(manipulation, snd.duration, 0.8)

# 再合成
modified = parselmouth.praat.call(manipulation, "Get resynthesis (overlap-add)")
```

## A.5　TextGridオブジェクト

### A.5.1　TextGrid読み込み

| 関数 | 説明 | 例 |
|---|---|---|
| `parselmouth.read(path)` | TextGrid読み込み | `tg = parselmouth.read('file.TextGrid')` |
| `praat.call(sound, "To TextGrid", tier_names, point_tiers)` | TextGrid作成 | `tg = praat.call(snd, "To TextGrid", "vowels", "")` |

### A.5.2　Tier・Interval操作

**重要**：`tg.get_tier(name)`、`tier[i]`、`len(tier)`、`interval.text`のような添字・属性アクセスは、Parselmouthの`TextGrid`オブジェクトには存在しない。これらはすべて`parselmouth.praat.call()`経由でPraatのコマンドを呼び出す必要がある（第7章「TextGridの利用」参照）。

| Praatコマンド（`praat.call()`経由） | 説明 |
|---|---|
| `call(tg, "Get number of tiers")` | Tier数を取得 |
| `call(tg, "Get tier name", i)` | i番目（1始まり）のTier名を取得 |
| `call(tg, "Is interval tier", i)` | i番目のTierがIntervalTierかどうか |
| `call(tg, "Get number of intervals", i)` | i番目のTierの区間数を取得 |
| `call(tg, "Get label of interval", i, j)` | i番目のTierのj番目（1始まり）の区間のラベル |
| `call(tg, "Get start point", i, j)` | 同区間の開始時刻 |
| `call(tg, "Get end point", i, j)` | 同区間の終了時刻 |
| `call(tg, "Insert interval tier", i, name)` | i番目にIntervalTierを新規挿入 |

第7章では、これらの呼び出しを`for interval in tier:`のようなPythonらしい書き方で扱えるように、`get_tier()`関数と`Tier`・`Interval`クラスを一度だけ定義している。以降の章はすべてこのヘルパーを前提とする。

**コード例**（第7章のヘルパーを使う場合）：
```python
tg = parselmouth.read('audio.TextGrid')
tier = get_tier(tg, 'phones')  # 第7章で定義したヘルパー関数

for interval in tier:
    if interval.text:  # 空でないラベル
        print(f"{interval.text}: {interval.xmin:.3f} - {interval.xmax:.3f}")
```

**コード例**（ヘルパーを使わず直接呼び出す場合）：
```python
from parselmouth.praat import call

tg = parselmouth.read('audio.TextGrid')
tier_number = 1  # 'phones'に対応するTier番号を別途確認しておく
n_intervals = int(call(tg, "Get number of intervals", tier_number))

for i in range(1, n_intervals + 1):
    label = call(tg, "Get label of interval", tier_number, i)
    if label:
        start = call(tg, "Get start point", tier_number, i)
        end = call(tg, "Get end point", tier_number, i)
        print(f"{label}: {start:.3f} - {end:.3f}")
```

## A.6　その他の有用な関数

### A.6.1　Spectrogramオブジェクト

| 関数 | 説明 |
|---|---|
| `sound.to_spectrogram(window_length, maximum_frequency, time_step, frequency_step, window_shape)` | スペクトログラム作成 |
| `praat.call(spectrogram, "To Spectrum", time)` | 特定時点のスペクトル |

### A.6.2　Intensityオブジェクト

| 関数 | 説明 |
|---|---|
| `sound.to_intensity(minimum_pitch, time_step)` | 音圧抽出 |
| `praat.call(intensity, "Get mean", from, to, averaging)` | 平均音圧 |

### A.6.3　PointProcessオブジェクト

| 関数 | 説明 |
|---|---|
| `praat.call([sound, pitch], "To PointProcess (cc)")` | ピッチマーク抽出 |
| `praat.call(pp, "Get jitter (local)", from, to, period_min, period_max, maximum_period_factor)` | ジッター計算 |

**コード例**：
```python
# 音圧抽出
intensity = snd.to_intensity(minimum_pitch=75, time_step=0.01)
mean_intensity = parselmouth.praat.call(intensity, "Get mean", 0, 0, "energy")

# ジッター計算
pitch = snd.to_pitch()
pp = parselmouth.praat.call([snd, pitch], "To PointProcess (cc)")
jitter = parselmouth.praat.call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
```
