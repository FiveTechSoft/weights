// Verificacion: nucleo incrustado en la pagina == core.js,
// puerta sellada, controles, determinismo, 150 frames de
// proyeccion 3D sin errores, sin red.
"use strict";
const fs = require("fs"), crypto = require("crypto");
const here = __dirname;
const page = fs.readFileSync(here + "/parche/docs/libro/forma-geometrica-3d.html", "utf8");
const coreSrc = fs.readFileSync(here + "/core.js", "utf8").replace(/\n$/, "");
if (!page.includes(coreSrc)) throw new Error("nucleo no verbatim en pagina");
if (/https?:\/\//.test(page)) throw new Error("red externa en pagina");
for (const marca of ["WSPLang", "Tecnología para mejorar la vida de todos",
  "Un modelo de IA está vivo si cambia y mejora por su uso en",
  "Demo en marcha", "requestAnimationFrame"])
  if (!page.includes(marca)) throw new Error("falta marca: " + marca);
if (page.includes("WSP-Lang")) throw new Error("queda WSP-Lang con guion");

const c = require(here + "/core.js");
const rows = c.STAGES.map(n => {
  const W = c.train(n, 20261231), m = c.metrics(W);
  return { exp: n, r2: +m.r2.toFixed(4), acc: +m.acc.toFixed(3),
           harm: m.harm, relief: +m.relief.toFixed(3), org: +m.org.toFixed(3) };
});
const W160 = c.train(160, 20261231);
const revuelto = c.metrics(c.shuffledW(W160, 99));
const cero = c.metrics(new Array(c.NF).fill(0));
const base = c.metrics([1, ...new Array(c.NF - 1).fill(0)]);
// determinismo 2/2
const W2 = c.train(160, 20261231);
const det = JSON.stringify(W160) === JSON.stringify(W2);
// 150 frames: malla + proyeccion como en la pagina, sin errores
let verts = 0;
for (let f = 0; f < 150; f++) {
  const W = c.train(Math.min(160, f * 2), 20261231);
  const yaw = 0.6 + f * 0.004, pitch = 0.45;
  const cy = Math.cos(yaw), sy = Math.sin(yaw),
        cp = Math.cos(pitch), sp = Math.sin(pitch);
  for (let j = 0; j <= 36; j++) for (let i = 0; i <= 56; i++) {
    const ph = j / 36 * Math.PI, th = i / 56 * 2 * Math.PI;
    const d = [Math.sin(ph) * Math.cos(th), Math.sin(ph) * Math.sin(th), Math.cos(ph)];
    const r = Math.max(0.05, c.predict(W, d));
    let [x, y, z] = [r * d[0], r * d[1], r * d[2]];
    const X = x * cy - z * sy, Z0 = x * sy + z * cy;
    const Y = y * cp - Z0 * sp, Z = y * sp + Z0 * cp;
    if (!isFinite(X + Y + Z)) throw new Error("frame no finito " + f);
    verts++;
  }
}
const gate = {
  r2_160_ge_095: rows[5].r2 >= 0.95,
  revuelto_le_02: revuelto.r2 <= 0.2,
  cero_peor: cero.r2 < revuelto.r2,
  org_final_ge_09: rows[5].org >= 0.9,
  org_crece: rows[5].org > rows[2].org && rows[2].org > rows[0].org,
  harm_final_cerca_ley: rows[5].harm <= c.LAW_HARM + 2,
  determinismo: det, frames150: true, sin_red: true,
};
const ok = Object.values(gate).every(Boolean);
const res = { ok, rows, revuelto_r2: +revuelto.r2.toFixed(4),
  cero_r2: +cero.r2.toFixed(4), base_r2: +base.r2.toFixed(4),
  bytes_pesos: c.NF * 4, verts_150_frames: verts, gate,
  pagina_bytes: Buffer.byteLength(page),
  pagina_sha256: crypto.createHash("sha256").update(page).digest("hex") };
fs.writeFileSync(here + "/results.json", JSON.stringify(res, null, 2));
console.log(JSON.stringify(res, null, 2));
if (!ok) process.exit(1);
