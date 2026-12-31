"use strict";
// Extrae el nucleo y lo ejecuta en node: lo que se ve es lo que
// se mide. Comprueba hash identico al nucleo verificado, piezas
// Staunton presentes y sintaxis del render.
const fs = require("fs"), crypto = require("crypto"), path = require("path");
const here = __dirname;
const html = fs.readFileSync(
  path.join(here, "parche/docs/libro/ajedrez-realista.html"), "utf8");
const old = fs.readFileSync(path.join(here,
  "../lateral-juegos-3d-web-20261231/parche/docs/libro/ajedrez-3d.html"),
  "utf8");
function coreOf(h) {
  const m = h.match(/\/\/CORE-BEGIN\n([\s\S]*?)\n\/\/CORE-END/);
  if (!m) throw new Error("sin nucleo");
  return m[1];
}
const coreSrc = coreOf(html), oldSrc = coreOf(old);
const hash = crypto.createHash("sha256").update(coreSrc).digest("hex");
const oldHash = crypto.createHash("sha256").update(oldSrc).digest("hex");
const mod = { exports: {} };
new Function("module", "exports", coreSrc)(mod, mod.exports);
const core = mod.exports;
const L = core.makeLearner(), w0 = L.w.slice(); let plies = 0;
for (let i = 0; i < 12; i++)
  core.selfPlayGame(L, core.mulberry32(91000 + i), () => plies++);
const score = core.matchScore({ kind: "weights", w: L.w },
                              { kind: "weights", w: w0 }, 20, 92000);
const dist = Math.hypot(...w0.map((x, i) => x - L.w[i]));
// Sintaxis de todo el script (sin ejecutar el DOM)
const script = html.match(/<script>([\s\S]*)<\/script>/)[1];
new Function(script);
const piezas = {
  peon: /peon/.test(html), torre_almenada: /almenas de la torre/.test(html),
  caballo_hocico_crin: /KNIGHT_P/.test(html) && /ojo/.test(html),
  alfil_corte: /corte diagonal de la mitra/.test(html),
  dama_puntas: /corona de puntas/.test(html),
  rey_cruz: /cruz del rey/.test(html),
  perfiles: (html.match(/\[\[0,0\]/g) || []).length >= 5,
};
const R = {
  hash_nucleo: hash.slice(0, 12), nucleo_identico: hash === oldHash,
  bytes_pagina: Buffer.byteLength(html), partidas: 12, jugadas: plies,
  ilegales: core.illegal, dist_pesos: +dist.toFixed(4),
  sellado_vs_cero_pct: score, piezas,
  frase: html.includes("Un modelo estático de IA está muerto. " +
    "Los modelos de IA nuestros están vivos."),
  slogan: html.includes("Tecnología para mejorar la vida de todos"),
  sin_red: !/https?:\/\//.test(html.replace("https://github.com", "")),
  sintaxis_ok: true,
};
R.ok = R.nucleo_identico && R.ilegales === 0 && R.dist_pesos > 0 &&
  Object.values(piezas).every(Boolean) && R.frase && R.slogan &&
  R.sin_red && R.bytes_pagina <= 1048576;
console.log(JSON.stringify(R, null, 2));
fs.writeFileSync(path.join(here, "results.json"),
                 JSON.stringify(R, null, 2) + "\n");
if (!R.ok) process.exit(1);
