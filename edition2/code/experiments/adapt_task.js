// 課題の進行のうち、画面と音に触れない部分。jsPsych なしで確かめられる。
(function (root) {
  "use strict";
  const Q = typeof require === "function" ? require("./adapt_quest.js") : root.AdaptQuest;

  // stimuli は adapt_stimuli.py が書く STIMULI。random は 0〜1 の乱数を返す関数
  function createTask(stimuli, { nTrials, guess, guessSd, random = Math.random }) {
    const quest = Q.createQuest(guess, guessSd);
    let current = null;
    let n = 0;

    function next() {
      if (current) return current;               // 答えが来るまで同じ試行を返す
      const wanted = quest.mean();
      const level = Q.nearestLevel(stimuli.levels, wanted);
      const order = random() < 0.5 ? "up" : "down";
      current = { trial: n + 1, level, order, wanted,
                  x: stimuli.levels[level],              // 実際に提示する強さ
                  file: stimuli.pairs[level][order],
                  correctKey: order === "up" ? "j" : "f" };  // f=前が高い、j=後が高い
      return current;
    }

    function record(key) {
      if (!current) throw new Error("next() の前に record() が呼ばれた");
      const correct = key === current.correctKey ? 1 : 0;
      quest.update(current.x, correct);          // 丸めた後の強さを伝える
      n += 1;
      const row = Object.assign({}, current,
        { correct, estimate: quest.mean(), estimateSd: quest.sd() });
      current = null;
      return row;
    }

    return { next, record, done: () => n >= nTrials, quest };
  }

  // ヘッドホン確認の正答数
  function headphoneScore(items, keys) {
    return items.filter((item, i) => keys[i] === item.correct).length;
  }

  // 参加者の環境の記録。取れない項目は null にする
  function collectEnvironment(win, audioContext, version) {
    const nav = win.navigator || {};
    const screen = win.screen || {};
    const audio = audioContext || {};
    return {
      recorded_at: new Date().toISOString(),
      experiment_version: version,
      user_agent: nav.userAgent ?? null,
      language: nav.language ?? null,
      screen_width: screen.width ?? null,
      screen_height: screen.height ?? null,
      pixel_ratio: win.devicePixelRatio ?? null,
      audio_sample_rate: audio.sampleRate ?? null,
      audio_base_latency_s: audio.baseLatency ?? null,
      audio_output_latency_s: audio.outputLatency ?? null,
    };
  }

  const api = { createTask, headphoneScore, collectEnvironment };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.AdaptTask = api;
})(typeof window !== "undefined" ? window : this);
