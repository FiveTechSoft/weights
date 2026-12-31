// Nucleo musica viva WSP-Lang: misma logica que experiment.py.
// Ley oculta dada, valores descubiertos viviendo frases; pesos
// reescritos tras cada frase con ridge cerrado, sin gradientes.
"use strict";
const EMOTIONS = ["alegre", "triste", "calmo", "tenso"];
const LAW_INTERVAL = [[1,1,2,1,0],[-1,-1,-2,-1,0],[0,1,1,-1,0],[2,2,-2,2,-2]];
const LAW_REST = [[0,0,1,0],[0,1,0,1],[1,0,1,0],[0,0,1,0]];
const LAW_LONG = [[0,0,1,0],[1,1,0,1],[1,0,1,0],[0,1,0,0]];
const LAW_TEMPO = [132, 72, 84, 150];
const NOISE = 0.10, LAMBDA = 1.0;

function mulberry32(seed) {
  let state = seed >>> 0;
  return function () {
    state = (state + 0x6D2B79F5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1) >>> 0;
    t ^= (t + (Math.imul(t ^ (t >>> 7), t | 61) >>> 0)) >>> 0;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function livePhrase(emotion, length, rnd) {
  let degree = 7, prev = 0; const steps = [];
  for (let pos = 0; pos < length; pos++) {
    let interval = LAW_INTERVAL[emotion][prev + 2];
    if (rnd() < NOISE) interval = Math.floor(rnd() * 5) - 2;
    let rest = LAW_REST[emotion][pos % 4];
    if (rnd() < NOISE) rest = 1 - rest;
    let long = LAW_LONG[emotion][pos % 4];
    if (rnd() < NOISE) long = 1 - long;
    const tempo = LAW_TEMPO[emotion] + (rnd() * 4 - 2);
    steps.push({emotion, prev, pos, degree, interval, rest, long, tempo});
    degree = Math.max(0, Math.min(13, degree + interval));
    prev = interval;
  }
  return steps;
}

function solve(A, B) {
  const n = A.length, m = B[0].length;
  const M = A.map((row, i) => row.slice().concat(B[i].slice()));
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    const d = M[c][c] || 1e-12;
    M[c] = M[c].map(v => v / d);
    for (let r = 0; r < n; r++) {
      if (r !== c && M[r][c]) {
        const f = M[r][c];
        M[r] = M[r].map((v, k) => v - f * M[c][k]);
      }
    }
  }
  return M.map(row => row.slice(n, n + m));
}

const zeros = (n, m) => Array.from({length: n}, () => Array(m).fill(0));

class Learner {
  constructor() {
    this.xtxI = zeros(20, 20); this.xtyI = zeros(20, 5);
    this.xtxP = zeros(16, 16); this.xtyP = zeros(16, 1); this.xtyD = zeros(16, 1);
    this.tempoSum = [0,0,0,0]; this.tempoN = [0,0,0,0];
    this.pauseBias = 0; this.tempoOffset = 0;
    this.wI = zeros(20, 5); this.wP = zeros(16, 1); this.wD = zeros(16, 1);
    this.phrasesLived = 0;
  }
  live(steps) {
    for (const s of steps) {
      const fi = s.emotion * 5 + (s.prev + 2);
      this.xtxI[fi][fi] += 1; this.xtyI[fi][s.interval + 2] += 1;
      const fp = s.emotion * 4 + (s.pos % 4);
      this.xtxP[fp][fp] += 1; this.xtyP[fp][0] += s.rest; this.xtyD[fp][0] += s.long;
      this.tempoSum[s.emotion] += s.tempo; this.tempoN[s.emotion] += 1;
    }
    this.phrasesLived += 1;
    this.rewrite();
  }
  rewrite() {
    const ridge = (xtx, xty) => solve(
      xtx.map((row, i) => row.map((v, j) => v + (i === j ? LAMBDA : 0))), xty);
    this.wI = ridge(this.xtxI, this.xtyI);
    this.wP = ridge(this.xtxP, this.xtyP);
    this.wD = ridge(this.xtxP, this.xtyD);
  }
  predictInterval(emotion, prev) {
    const w = this.wI[emotion * 5 + (prev + 2)];
    let best = 0; for (let k = 1; k < 5; k++) if (w[k] > w[best]) best = k;
    return best - 2;
  }
  restProb(emotion, pos) { return this.wP[emotion * 4 + (pos % 4)][0] + this.pauseBias; }
  longProb(emotion, pos) { return this.wD[emotion * 4 + (pos % 4)][0]; }
  tempo(emotion) {
    const base = this.tempoN[emotion] ? this.tempoSum[emotion] / this.tempoN[emotion] : 100;
    return base + this.tempoOffset;
  }
  generate(emotion, length) {
    let degree = 7, prev = 0; const notes = [];
    for (let pos = 0; pos < length; pos++) {
      let interval = this.predictInterval(emotion, prev);
      if (degree + interval > 13 || degree + interval < 0) interval = -interval;
      notes.push({degree, interval,
        rest: this.restProb(emotion, pos) > 0.5 ? 1 : 0,
        long: this.longProb(emotion, pos) > 0.5 ? 1 : 0});
      degree = Math.max(0, Math.min(13, degree + interval));
      prev = interval;
    }
    return notes;
  }
  flatWeights() {
    const flat = [];
    this.wI.forEach(r => r.forEach(v => flat.push(v)));
    this.wP.forEach(r => flat.push(r[0]));
    this.wD.forEach(r => flat.push(r[0]));
    for (let e = 0; e < 4; e++) flat.push(this.tempo(e));
    flat.push(this.pauseBias, this.tempoOffset);
    return flat;
  }
}

function evaluate(learner, seed0, perEmotion, length = 16) {
  const rnd = mulberry32(seed0);
  let hitI = 0, hitP = 0, hitD = 0, total = 0;
  for (let e = 0; e < 4; e++) for (let i = 0; i < perEmotion; i++) {
    for (const s of livePhrase(e, length, rnd)) {
      total++;
      if (learner.predictInterval(e, s.prev) === s.interval) hitI++;
      if ((learner.restProb(e, s.pos) > 0.5 ? 1 : 0) === s.rest) hitP++;
      if ((learner.longProb(e, s.pos) > 0.5 ? 1 : 0) === s.long) hitD++;
    }
  }
  return {interval: hitI / total, rest: hitP / total, long: hitD / total, steps: total};
}

function trainCurriculum(totalPhrases = 200, batch = 25) {
  const learner = new Learner(); const rnd = mulberry32(1234);
  const unlocked = [0]; const history = []; let lived = 0;
  while (lived < totalPhrases) {
    for (let i = 0; i < batch; i++) {
      learner.live(livePhrase(lived % 4, 16, rnd)); lived++;
    }
    const val = evaluate(learner, 5000, 25);
    history.push({lived, valInterval: val.interval, stage: unlocked[unlocked.length - 1]});
    if (val.interval >= 0.70 && unlocked[unlocked.length - 1] < 3)
      unlocked.push(unlocked[unlocked.length - 1] + 1);
  }
  return {learner, unlocked, history};
}

if (typeof module !== "undefined") {
  module.exports = {EMOTIONS, mulberry32, livePhrase, Learner, evaluate, trainCurriculum};
}
