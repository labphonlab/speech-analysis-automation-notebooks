# make_sample_data.praat — 第2巻の実習用サンプル音声を作る
#
# 『音声分析自動化マニュアル』サポートデータ
# Copyright (c) 2026 Takeshi Ishihara
# Released under CC BY 4.0.
#
# 実話者の録音は使わない。KlattGrid合成なので、ライセンス上の制約なしに
# 自由に配布・改変できる。乱数を使わないので、誰が実行しても同じ音になる。
#
# Notebookが読み込むファイル名に合わせて生成する。
# 生成物の一覧と目標値は data/targets.csv に記録する。

form サンプルデータの作成
  sentence Outdir
endform

if outdir$ = ""
  outdir$ = defaultDirectory$ + "/../data"
endif
createDirectory: outdir$
createDirectory: outdir$ + "/batch"

# 日本語5母音のフォルマント目標値（成人男性のおおよその値）
vowels$# = {"a", "i", "u", "e", "o"}
f1_# = {800, 300, 350, 500, 500}
f2_# = {1200, 2300, 1200, 1900, 900}
f3_# = {2500, 3000, 2300, 2600, 2400}

writeFileLine: outdir$ + "/targets.csv",
... "file,vowel,f0_target,f1_target,f2_target,f3_target,duration_s"

procedure make_vowel: .path$, .vowel_i, .f0, .dur, .scale
  .f1 = f1_# [.vowel_i] * .scale
  .f2 = f2_# [.vowel_i] * .scale
  .f3 = f3_# [.vowel_i] * .scale
  .kg = Create KlattGrid from vowel: "v", .dur, .f0,
  ... .f1, 50, .f2, 70, .f3, 100, .f3 + 500, 0.05, 1000
  .snd = To Sound
  Save as WAV file: .path$
  removeObject: .snd, .kg
  .name$ = right$(.path$, length(.path$) - rindex(.path$, "/"))
  appendFileLine: outdir$ + "/targets.csv", .name$, ",", vowels$# [.vowel_i], ",",
  ... .f0, ",", fixed$(.f1, 0), ",", fixed$(.f2, 0), ",", fixed$(.f3, 0), ",", fixed$(.dur, 3)
endproc

# --- 個別の母音ファイル（01_basic_analysis が読む）------------------
for v from 1 to 5
  @make_vowel: outdir$ + "/vowel_" + vowels$# [v] + ".wav", v, 120, 0.4, 1.0
endfor

# --- 発話らしいファイル sample.wav ---------------------------------
# 5母音を短い無音でつないで1つの発話にする。TextGridの練習に使えるよう、
# 区間の境界が明確になる構成にしてある。
gap = 0.08
vdur = 0.22
ids# = zero# (11)
n_obj = 0
for v from 1 to 5
  @make_vowel: outdir$ + "/_tmp.wav", v, 120, vdur, 1.0
  snd = Read from file: outdir$ + "/_tmp.wav"
  n_obj = n_obj + 1
  ids# [n_obj] = snd
  if v < 5
    sil = Create Sound from formula: "sil", 1, 0, gap, 44100, "0"
    n_obj = n_obj + 1
    ids# [n_obj] = sil
  endif
endfor
selectObject: ids# [1]
for k from 2 to n_obj
  plusObject: ids# [k]
endfor
Concatenate
utt = selected("Sound")
Save as WAV file: outdir$ + "/sample.wav"
Save as WAV file: outdir$ + "/sample_vowel.wav"
Save as WAV file: outdir$ + "/speaker_M01.wav"
Save as WAV file: outdir$ + "/spk01_utterance1.wav"
for k from 1 to n_obj
  removeObject: ids# [k]
endfor
deleteFile: outdir$ + "/_tmp.wav"

# --- sample.TextGrid ------------------------------------------------
# 層1 = phone（母音記号と無音）、層2 = word。
# Notebookは層1の母音ラベルで区間を絞る。ラベルは a i u e o とする。
selectObject: utt
total = Get total duration
tg = To TextGrid: "phone word", ""
# 母音の開始と終了に境界を置く。0 と末尾には既に境界があるので入れない。
t = 0
for v from 1 to 5
  if t > 0 and t < total
    selectObject: tg
    Insert boundary: 1, t
  endif
  t = t + vdur
  if t > 0 and t < total
    selectObject: tg
    Insert boundary: 1, t
  endif
  if v < 5
    t = t + gap
  endif
endfor
# ラベルを入れる。母音区間と無音区間が交互に並ぶ。
selectObject: tg
n_int = Get number of intervals: 1
vi = 0
for i from 1 to n_int
  dur_i = Get end time of interval: 1, i
  st_i = Get start time of interval: 1, i
  if dur_i - st_i > gap * 1.5
    vi = vi + 1
    if vi <= 5
      Set interval text: 1, i, vowels$# [vi]
    endif
  else
    Set interval text: 1, i, "sil"
  endif
endfor
# 層2は2語に分ける
Insert boundary: 2, vdur * 2 + gap * 2
Set interval text: 2, 1, "word1"
Set interval text: 2, 2, "word2"
Save as text file: outdir$ + "/sample.TextGrid"
removeObject: tg, utt

# --- 再合成・連結の練習用 -------------------------------------------
@make_vowel: outdir$ + "/sound1.wav", 1, 110, 0.3, 1.0
@make_vowel: outdir$ + "/sound2.wav", 3, 150, 0.3, 1.0
@make_vowel: outdir$ + "/sample1.wav", 1, 110, 0.4, 1.0
@make_vowel: outdir$ + "/sample2.wav", 2, 130, 0.4, 1.0
@make_vowel: outdir$ + "/sample3.wav", 5, 100, 0.4, 1.0

# --- 刺激生成の練習用 -----------------------------------------------
@make_vowel: outdir$ + "/target.wav", 1, 120, 0.25, 1.0
@make_vowel: outdir$ + "/carrier_before.wav", 4, 120, 0.30, 1.0
@make_vowel: outdir$ + "/carrier_after.wav", 5, 120, 0.30, 1.0
@make_vowel: outdir$ + "/sample_ba.wav", 1, 115, 0.35, 1.0

# --- バッチ処理の練習用（20ファイル・3話者分）------------------------
scales# = {1.00, 1.18, 1.08}
f0s# = {110, 190, 145}
cnt = 0
for s from 1 to 3
  for v from 1 to 5
    for rep from 1 to 2
      if cnt < 20
        cnt = cnt + 1
        nm$ = "spk" + string$(s) + "_" + vowels$# [v] + "_r" + string$(rep) + ".wav"
        @make_vowel: outdir$ + "/batch/" + nm$, v, f0s# [s], 0.35, scales# [s]
      endif
    endfor
  endfor
endfor

appendInfoLine: "サンプルデータを作成: ", outdir$
appendInfoLine: "個別母音 5 / 発話 4 / 再合成用 5 / 刺激用 4 / バッチ ", cnt
