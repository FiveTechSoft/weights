"use strict";
// Extrae el nucleo de cada pagina (CORE-BEGIN/END) y lo ejecuta
// en node: lo que se ve es lo que se mide.
const fs = require("fs"), crypto = require("crypto"), path = require("path");
const here = __dirname, pagesDir = path.join(here, "parche/docs/libro");
function coreOf(file) {
  const html = fs.readFileSync(path.join(pagesDir, file), "utf8");
  const m = html.match(/\/\/CORE-BEGIN\n([\s\S]*?)\n\/\/CORE-END/);
  if (!m) throw new Error("sin nucleo " + file);
  const mod = { exports: {} };
  new Function("module", "exports", m[1])(mod, mod.exports);
  return { html, core: mod.exports,
           hash: crypto.createHash("sha256").update(m[1]).digest("hex").slice(0, 12) };
}
function dist(a, b) { return Math.hypot(...a.map((x, i) => x - b[i])); }
const R = {};

// Ajedrez: 12 partidas self-play selladas, 0 ilegales, pesos cambian
{
  const { html, core, hash } = coreOf("ajedrez-3d.html");
  const L = core.makeLearner(), w0 = L.w.slice(); let plies = 0;
  for (let i = 0; i < 12; i++) {
    const g = core.selfPlayGame(L, core.mulberry32(91000 + i), () => plies++);
  }
  const score = core.matchScore({ kind: "weights", w: L.w },
                                { kind: "weights", w: w0 }, 20, 92000);
  R.ajedrez = { hash, bytes_pagina: html.length, partidas: 12, jugadas: plies,
    ilegales: core.illegal, dist_pesos: +dist(w0, L.w).toFixed(4),
    sellado_vs_cero_pct: score, artefacto_bytes: 16 };
}
// Go: 12 partidas, 0 ilegales, pesos cambian
{
  const { html, core, hash } = coreOf("go-3d.html");
  const L = core.makeGoLearner(), w0 = L.w.slice(); let ill = 0, moves = 0;
  for (let i = 0; i < 12; i++) {
    const g = core.gplay(L.w, 93000 + i); ill += g.illegal;
    moves += g.frames.length; L.learn(g);
  }
  R.go = { hash, bytes_pagina: html.length, partidas: 12, jugadas: moves,
    ilegales: ill, dist_pesos: +dist(w0, L.w).toFixed(4), artefacto_bytes: 12 };
}
// Rubik: 20 mezclas selladas de 8 giros
{
  const { html, core, hash } = coreOf("rubik-3d.html");
  const L = core.makeRubikLearner(), w0 = L.w.slice(); let ok = 0;
  for (let i = 0; i < 20; i++) {
    const s = core.scramble(94000 + i, 8);
    const sol = core.solveRubik(s.stickers); L.learn(s.stickers);
    if (sol && core.keyOf(core.applySeq(s.stickers, sol)) ===
        core.keyOf(core.solvedStickers())) ok++;
  }
  R.rubik = { hash, bytes_pagina: html.length, sellado: ok + "/20",
    dist_pesos: +dist(w0, L.w).toFixed(4), artefacto_bytes: 12 };
}
// Sudoku: 20 sellados solucion unica
{
  const { html, core, hash } = coreOf("sudoku-3d.html");
  const L = core.makeSudokuLearner(), w0 = L.w.slice();
  let ok = 0, ded = 0, bus = 0;
  for (let i = 0; i < 20; i++) {
    const p = core.genPuzzle(95000 + i), t = core.solveTrace(p.puzzle);
    L.learn(t.steps);
    ded += t.steps.filter(s => s.why === "deduccion").length;
    bus += t.steps.filter(s => s.why === "busqueda").length;
    if (t.ok && t.grid.join() === p.solution.join()) ok++;
  }
  R.sudoku = { hash, bytes_pagina: html.length, sellado: ok + "/20",
    pasos_deduccion: ded, pasos_busqueda: bus,
    dist_pesos: +dist(w0, L.w).toFixed(4), artefacto_bytes: 18 };
}
// Mundo: entrena 300 episodios, sellado 60, revuelto y cero
{
  const { html, core, hash } = coreOf("mundo3d-vistoso.html");
  const L = new core.Learner(), w0 = L.w.slice();
  for (let i = 0; i < 300; i++) core.runEpisode(L.w, 1000 + i, 0.25, L);
  const seeds = Array.from({ length: 60 }, (_, i) => 96000 + i);
  const sellado = core.evaluate(L.w, seeds);
  const revuelto = core.evaluate(L.w.slice().reverse(), seeds);
  const cero = core.evaluate(w0, seeds);
  R.mundo = { hash, bytes_pagina: html.length,
    sellado_pct: sellado.success_pct, revuelto_pct: revuelto.success_pct,
    cero_pct: cero.success_pct, ilegales: sellado.illegal,
    dist_pesos: +dist(w0, L.w).toFixed(4), artefacto_bytes: 12,
    I: +(((sellado.success_pct - revuelto.success_pct) / 12) * 1000).toFixed(1) };
}
// Estructura de pagina: canvas, 3D, controles, sin red, <60KB
R.paginas = {};
for (const f of fs.readdirSync(pagesDir).sort()) {
  const html = fs.readFileSync(path.join(pagesDir, f), "utf8");
  R.paginas[f] = {
    bytes: Buffer.byteLength(html),
    canvas: html.includes("<canvas"), yaw_pitch: /yaw/.test(html) && /pitch/.test(html),
    reproducir_pausa: html.includes('id="play"'),
    sin_red: !/https?:\/\/|src=|@import|url\(/.test(html),
    pesos_visibles: html.includes('id="weights"'),
  };
}
console.log(JSON.stringify(R, null, 2));
fs.writeFileSync(path.join(here, "results.json"), JSON.stringify(R, null, 2));
