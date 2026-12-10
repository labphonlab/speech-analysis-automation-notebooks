<!-- 『音声分析自動化マニュアル』（音声学ライブラリ 第2巻、語音出版）付録Dの本体。
     紙版では巻末に案内だけを置き、全文はここで配布する。電子版には全文が入っている。
     正本は書籍リポジトリ speech-analysis-automation/reference/。-->

# 付録D　トラブルシューティング

## D.1　音声読み込みエラー

### D.1.1　"FileNotFoundError"

**症状**：`FileNotFoundError: [Errno 2] No such file or directory`

**原因**：ファイルパスが間違っている

**解決策**：
```python
import os

# ファイルの存在確認
if os.path.exists('data/audio.wav'):
    snd = parselmouth.Sound('data/audio.wav')
else:
    print("File not found!")
    
# 絶対パスを使用
abs_path = os.path.abspath('data/audio.wav')
snd = parselmouth.Sound(abs_path)
```

### D.1.2　"Error: Cannot read from file"

**症状**：ファイルは存在するが読めない

**原因**：ファイル形式が対応していない、ファイルが破損

**解決策**：
- 対応形式：WAV、AIFF、FLAC、MP3
- ファイルを再エンコード
- 別の音声エディタで開いて確認

## D.2　ピッチ抽出エラー

### D.2.1　"undefined F0"（F0が検出されない）

**症状**：F0がすべてundefined

**原因**：pitch_floor/ceilingの設定が不適切、無声音

**解決策**：
```python
# 範囲を広げる
pitch = snd.to_pitch(pitch_floor=50, pitch_ceiling=800)

# 無声区間をチェック
f0_values = pitch.selected_array['frequency']
voiced_frames = f0_values[f0_values > 0]
print(f"Voiced frames: {len(voiced_frames)} / {len(f0_values)}")
```

### D.2.2　F0が異常値

**症状**：F0が2倍、半分になる（オクターブエラー）

**原因**：pitch_floor/ceilingが狭すぎる、または広すぎる

**解決策**：
```python
# 話者に合わせて調整
# 男性
pitch = snd.to_pitch(pitch_floor=75, pitch_ceiling=500)

# 女性
pitch = snd.to_pitch(pitch_floor=100, pitch_ceiling=600)
```

## D.3　フォルマント抽出エラー

### D.3.1　フォルマントが不自然

**症状**：F1 > F2、または極端な値

**原因**：maximum_formantの設定ミス

**解決策**：
```python
# 段階的にmaximum_formantを調整
for max_f in [4500, 5000, 5500, 6000]:
    formant = snd.to_formant_burg(maximum_formant=max_f)
    f1 = parselmouth.praat.call(formant, "Get mean", 1, 0, 0, "Hertz")
    f2 = parselmouth.praat.call(formant, "Get mean", 2, 0, 0, "Hertz")
    print(f"max_f={max_f}: F1={f1:.0f}, F2={f2:.0f}")
```

### D.3.2　フォルマントが検出されない

**症状**：`--undefined--`

**原因**：無声音、ノイズ

**解決策**：
- TextGridで母音部分のみ分析
- プリエンファシスを調整

## D.4　メモリエラー

### D.4.1　"MemoryError"

**症状**：大量のファイル処理でメモリ不足

**解決策**：
```python
# ファイルごとに処理、メモリ解放
for wav_file in wav_files:
    snd = parselmouth.Sound(str(wav_file))
    # 処理
    result = analyze(snd)
    results.append(result)
    del snd  # メモリ解放
```

## D.5　Colabの問題

### D.5.1　Parselmouthがインストールできない

**症状**：`pip install praat-parselmouth`が失敗

**解決策**：
```python
# Colabで実行
!pip install --upgrade pip
!pip install praat-parselmouth

# バージョン確認
import parselmouth
print(parselmouth.__version__)
```

### D.5.2　Google Driveがマウントできない

**症状**：Driveへのアクセスが拒否される

**解決策**：
```python
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
```

## D.6　PsychoPyの問題

### D.6.1　音声が再生されない

**症状**：PsychoPyで音が出ない

**解決策**：
- 音量確認
- Sound componentの設定確認（soundフィールドが正しいか）
- `setSound()`を使用

```python
# Code component (Begin Routine)
sound_stim.setSound('stimuli/audio.wav')
```

### D.6.2　Code componentでエラー

**症状**："NameError: name 'X' is not defined"

**解決策**：
- 変数はBegin Experimentで初期化
- インデントに注意（PythonはインデントでブロックJudge）
