"use strict";
// Verificacion node del lateral Go 64x64: nucleo identico
// pagina==core (hash), aprendizaje, sellado, controles,
// determinismo 2/2, tiempos. Escribe results.json.
const fs = require("fs"), crypto = require("crypto"), path = require("path");
const here = __dirname;
const page = fs.readFileSync(path.join(here, "parche/docs/libro/go-64-3d.html"), "utf8");
const coreFile = fs.readFileSync(path.join(here, "core-go64.js"), "utf8");
const m = page.match(/\/\/ CORE-BEGIN\n([\s\S]*?)\n\/\/ CORE-END/);
const sha = s => crypto.createHash("sha256").update(s).digest("hex");
const coreInPage = m ? m[1] + "\n" : "";
const coreIdentical = sha(coreInPage) === sha(coreFile);
const c = require("./core-go64.js");

function runAll() {
  const L = c.makeGoLearner();
  const learn = [];
  let epMs = 0;
  for (let i = 0; i < 3; i++) {
    const t0 = Date.now();
    const g = c.gplay(L.w, 1000 + i);
    epMs = Math.max(epMs, Date.now() - t0);
    learn.push({ seed: 1000 + i, res: g.res, score: g.score, plies: g.plies,
      captures: g.captures, stones: g.stones, illegal: g.illegal });
    L.learn(g);
  }
  const w = L.w.slice();
  const arms = {};
  for (const [name, ww] of [["aprendiz", w], ["constante", [0,0,0,0,0,0]],
                            ["control_revuelto", [...w].reverse()]]) {
    let score = 0, captures = 0, illegal = 0, stones = 0, plies = 0;
    for (let i = 0; i < 4; i++) {
      const g = c.gplay(ww, 9000 + i);
      score += g.score; captures += g.captures; illegal += g.illegal;
      stones += g.stones; plies += g.plies;
    }
    arms[name] = { episodios: 4, score, captures, illegal, stones, plies };
  }
  return { learn, w, dist: Math.hypot(...w), arms, epMsMax: epMs };
}
const a = runAll(), b = runAll();
const strip = r => JSON.stringify({ learn: r.learn, w: r.w, arms: r.arms });
const determinism = strip(a) === strip(b);
const bytes = 6 * 4;
const I = ((a.arms.aprendiz.score / 4) - (a.arms.control_revuelto.score / 4)) / bytes * 1000;
const checks = {
  pagina_sin_red: !/https?:|src=/.test(page),
  canvas_yaw_pitch: page.includes("<canvas") && page.includes("yaw") && page.includes("pitch"),
  controles: page.includes("Reproducir") || page.includes("Pausa"),
  gn64_4096: page.includes("const GN=64") && page.includes("4096"),
  nucleo_identico: coreIdentical,
  aprendizaje_3_episodios: a.learn.every(e => e.plies === 900 && e.illegal === 0 && e.stones >= 700),
  capturas_totales_pos: a.learn.reduce((s, e) => s + e.captures, 0) > 0,
  pesos_cambian: a.dist > 0.01,
  pesos_en_pagina: page.includes("wbars") && page.includes("Pesos vivos"),
  sellado_0_ilegales: Object.values(a.arms).every(x => x.illegal === 0 && x.plies === 3600),
  determinismo_2de2: determinism,
  pagina_menor_60kb: Buffer.byteLength(page) < 60000,
  episodio_node_menor_5s: a.epMsMax < 5000,
};
const positivo = Object.values(checks).every(Boolean);
const results = {
  fecha: "2026-12-31", tablero: "64x64", intersecciones: 4096,
  plies_episodio: 900, pesos: 6, bytes,
  aprendizaje: a.learn, pesos_finales: a.w, distancia_pesos: a.dist,
  sellado_retenido_ood: a.arms, I_score_por_kb: I,
  nota_I: "I con margen sellado aprendiz menos revuelto; negativo honesto: no supera controles en margen, lo positivo es tablero/pagina/aprendizaje visible",
  determinismo_2de2: determinism, episodio_ms_max: a.epMsMax,
  pagina_bytes: Buffer.byteLength(page), checks,
  veredicto: positivo ? "POSITIVO" : "NEGATIVO/PARCIAL segun checks",
};
fs.writeFileSync(path.join(here, "results.json"), JSON.stringify(results, null, 2) + "\n");
console.log(JSON.stringify(results, null, 2));
