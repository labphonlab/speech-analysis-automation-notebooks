// QUEST の小さな実装（speechpipe/adaptive.py と同じ計算）。
// ブラウザでは <script> で読み込み、node では require できる。
(function (root) {
  "use strict";

  function createQuest(guess, guessSd, options = {}) {
    const m = Object.assign({ pTarget: 0.75, beta: 3.5, delta: 0.01, gamma: 0.5,
                              grain: 0.01, width: 5.0 }, options);
    const w = (m.pTarget - m.delta * m.gamma) / (1 - m.delta);
    if (!(w > m.gamma && w < 1)) throw new Error("pTarget は偶然の正答率と上限の間にする");
    const eps = Math.log10(-Math.log((1 - w) / (1 - m.gamma))) / m.beta;

    const pCorrect = (x, threshold) => {
      const z = x - threshold + eps;
      const core = 1 - (1 - m.gamma) * Math.exp(-(10 ** Math.min(m.beta * z, 20)));
      return m.delta * m.gamma + (1 - m.delta) * core;
    };

    const half = Math.ceil(m.width / m.grain / 2);
    const candidates = [];
    const logPost = [];                                  // 事前分布（正規）の対数
    for (let i = -half; i <= half; i++) {
      const offset = m.grain * i;
      candidates.push(guess + offset);
      logPost.push(-0.5 * (offset / guessSd) ** 2);
    }

    function posterior() {
      const max = Math.max(...logPost);
      const p = logPost.map((v) => Math.exp(v - max));
      const sum = p.reduce((a, b) => a + b, 0);
      return p.map((v) => v / sum);
    }
    const mean = () => posterior().reduce((a, p, i) => a + p * candidates[i], 0);
    const sd = () => {
      const mu = mean();
      return Math.sqrt(posterior().reduce((a, p, i) => a + p * (candidates[i] - mu) ** 2, 0));
    };
    // x は実際に提示した強さ。correct は 1/0
    function update(x, correct) {
      candidates.forEach((t, i) => {
        const p = pCorrect(x, t);
        logPost[i] += Math.log(correct ? p : 1 - p);
      });
    }
    return { update, mean, sd, pCorrect };
  }

  // 用意した段のうち、x にいちばん近い段の番号
  function nearestLevel(levels, x) {
    let best = 0;
    levels.forEach((v, i) => { if (Math.abs(v - x) < Math.abs(levels[best] - x)) best = i; });
    return best;
  }

  const api = { createQuest, nearestLevel };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.AdaptQuest = api;
})(typeof window !== "undefined" ? window : this);
