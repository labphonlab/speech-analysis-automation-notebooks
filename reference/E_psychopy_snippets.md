<!-- 『音声分析自動化マニュアル』（音声学ライブラリ 第2巻、語音出版）付録Eの本体。
     紙版では巻末に案内だけを置き、全文はここで配布する。電子版には全文が入っている。
     正本は書籍リポジトリ speech-analysis-automation/reference/。-->

# 付録E　PsychoPy Code component例集

## E.1　基本的な刺激生成

### E.1.1　ピッチ操作

**Begin Experiment**：
```python
import parselmouth
base_sound = parselmouth.Sound('stimuli/base.wav')
```

**Begin Routine**（`multiply_pitch()`は第12章で定義したヘルパー関数。Begin Experimentで一緒に定義しておく）：
```python
# 条件ファイルからpitch_factorを使用
manipulation = parselmouth.praat.call(base_sound, "To Manipulation", 0.01, 75, 600)
multiply_pitch(manipulation, 0, base_sound.duration, pitch_factor)
modified = parselmouth.praat.call(manipulation, "Get resynthesis (overlap-add)")
modified.save('temp/current.wav', 'WAV')
sound_stim.setSound('temp/current.wav')
```

### E.1.2　持続時間操作

**Begin Routine**（`add_duration_point()`は第13章で定義したヘルパー関数。Begin Experimentで一緒に定義しておく）：
```python
manipulation = parselmouth.praat.call(base_sound, "To Manipulation", 0.01, 75, 600)
add_duration_point(manipulation, 0, duration_factor)
add_duration_point(manipulation, base_sound.duration, duration_factor)
modified = parselmouth.praat.call(manipulation, "Get resynthesis (overlap-add)")
modified.save('temp/current.wav', 'WAV')
sound_stim.setSound('temp/current.wav')
```

## E.2　適応法

### E.2.1　1-down-1-up

**Begin Experiment**：
```python
import random
import numpy as np

random.seed(42)
current_intensity = 0.5
step_size = 0.1
reversals = []
previous_direction = None
```

**End Routine**：
```python
response = key_resp.keys[0]
is_correct = (response == correct_answer)

# 強度調整
if is_correct:
    new_intensity = current_intensity - step_size
    current_direction = 'down'
else:
    new_intensity = current_intensity + step_size
    current_direction = 'up'

# 反転点検出
if previous_direction and previous_direction != current_direction:
    reversals.append(current_intensity)

current_intensity = max(0.01, min(1.0, new_intensity))
previous_direction = current_direction

# 終了条件
if len(reversals) >= 10:
    threshold = np.mean(reversals[-6:])
    thisExp.addData('threshold', threshold)
    continueRoutine = False
    trials.finished = True
```

### E.2.2　2-down-1-up

**Begin Experiment**：
```python
current_intensity = 0.5
step_size = 0.1
correct_streak = 0
reversals = []
previous_direction = None
```

**End Routine**：
```python
response = key_resp.keys[0]
is_correct = (response == correct_answer)

# 2連続正解で下げる
if is_correct:
    correct_streak += 1
    if correct_streak >= 2:
        new_intensity = current_intensity - step_size
        current_direction = 'down'
        correct_streak = 0
    else:
        new_intensity = current_intensity
        current_direction = None
else:
    new_intensity = current_intensity + step_size
    current_direction = 'up'
    correct_streak = 0

# 反転点検出
if previous_direction and current_direction and previous_direction != current_direction:
    reversals.append(current_intensity)

if current_direction:
    current_intensity = max(0.01, min(1.0, new_intensity))
    previous_direction = current_direction

# データ記録
trials.addData('intensity', current_intensity)
trials.addData('n_reversals', len(reversals))
```

## E.3　ランダム化

### E.3.1　刺激順序のランダム化

**Begin Experiment**：
```python
import random

stimuli = ['stim1.wav', 'stim2.wav', 'stim3.wav', 'stim4.wav']
random.shuffle(stimuli)
stim_index = 0
```

**Begin Routine**：
```python
sound_stim.setSound('stimuli/' + stimuli[stim_index])
stim_index += 1
```

### E.3.2　条件のカウンターバランス

**Begin Experiment**：
```python
participant_id = int(expInfo['participant'])

# 偶数・奇数で条件を入れ替え
if participant_id % 2 == 0:
    condition_order = ['A', 'B']
else:
    condition_order = ['B', 'A']

thisExp.addData('condition_order', condition_order)
```

## E.4　反応時間の処理

### E.4.1　反応時間の記録

**End Routine**：
```python
if key_resp.keys:
    response = key_resp.keys[0]
    rt = key_resp.rt[0]
    
    trials.addData('response', response)
    trials.addData('rt', rt)
    
    # 反応時間の妥当性チェック
    if rt < 0.1:
        print(f"Warning: Very fast RT ({rt:.3f}s)")
    elif rt > 5.0:
        print(f"Warning: Very slow RT ({rt:.3f}s)")
```

### E.4.2　タイムアウト

**Each Frame**：
```python
# 3秒でタイムアウト
if t > 3.0 and not key_resp.keys:
    continueRoutine = False
    trials.addData('timeout', True)
```

## E.5　フィードバック

### E.5.1　正誤フィードバック

**End Routine**：
```python
response = key_resp.keys[0]
is_correct = (response == correct_answer)

if is_correct:
    feedback_text = "正解！"
    feedback_color = 'green'
else:
    feedback_text = "不正解"
    feedback_color = 'red'

# 次のRoutineで表示
thisExp.addData('feedback_text', feedback_text)
thisExp.addData('feedback_color', feedback_color)
```

### E.5.2　累積正答率の表示

**Begin Experiment**：
```python
correct_count = 0
trial_count = 0
```

**End Routine**：
```python
trial_count += 1
if is_correct:
    correct_count += 1

accuracy = correct_count / trial_count
feedback_text = f"正答率: {accuracy:.0%} ({correct_count}/{trial_count})"
```

## E.6　データ記録

### E.6.1　詳細なログ

**End Routine**：
```python
# すべての情報を記録
trials.addData('stimulus', current_stimulus)
trials.addData('pitch_factor', pitch_factor)
trials.addData('duration_factor', duration_factor)
trials.addData('response', response)
trials.addData('rt', rt)
trials.addData('is_correct', is_correct)
trials.addData('trial_type', trial_type)
trials.addData('block_number', block_number)
```

### E.6.2　カスタムログファイル

**Begin Experiment**：
```python
import datetime

log_file = f"logs/{expInfo['participant']}_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"
with open(log_file, 'w') as f:
    f.write("Trial,Stimulus,Response,RT,Correct\n")
```

**End Routine**：
```python
with open(log_file, 'a') as f:
    f.write(f"{trials.thisN},{current_stimulus},{response},{rt},{is_correct}\n")
```

## E.7　複雑な実験デザイン

### E.7.1　ブロック設計

**Begin Experiment**：
```python
n_blocks = 4
trials_per_block = 20
current_block = 0
block_trial_count = 0
```

**End Routine**：
```python
block_trial_count += 1

if block_trial_count >= trials_per_block:
    current_block += 1
    block_trial_count = 0
    
    # 休憩を促す
    if current_block < n_blocks:
        # 休憩Routineへ
        continueRoutine = False
        break_routine.started = True
```

### E.7.2　練習試行

**Begin Experiment**：
```python
is_practice = True
practice_trials = 10
trial_count = 0
```

**End Routine**：
```python
trial_count += 1

if is_practice and trial_count >= practice_trials:
    is_practice = False
    trial_count = 0
    # 本試行開始のメッセージ
```
