// Verificación: carrusel con flechas en DOM simulado.
// Extrae el bloque /*carrusel-ejemplos*/ de la vista previa,
// lo ejecuta con document/PAGES/openPage simulados y pulsa
// las flechas 30 veces: orden circular, títulos, contador y
// destino a pantalla completa correctos, 0 errores.
"use strict";
const fs = require("fs"), crypto = require("crypto");
const here = __dirname;
const preview = fs.readFileSync(
  "/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html",
  "utf8");

for (const marca of ['id="hero-prev"', 'id="hero-next"',
  'aria-label="Ejemplo anterior"', 'aria-label="Ejemplo siguiente"',
  "left:14px", "right:14px", 'id="hero-contador"', "1 / 12",
  "portada:flechas-ejemplos", "Un modelo de IA está vivo si",
  "WSPLang", "function openPage"])
  if (!preview.includes(marca)) throw new Error("falta marca: " + marca);
if (preview.includes("WSP-Lang")) throw new Error("queda WSP-Lang");
if ((preview.match(/id="hero-prev"/g) || []).length !== 1)
  throw new Error("hero-prev no es 1");
if ((preview.match(/id="hero-next"/g) || []).length !== 1)
  throw new Error("hero-next no es 1");
// flechas a cada lado del iframe: prev antes, next después
const iPrev = preview.indexOf('id="hero-prev"');
const iFrame = preview.indexOf('id="hero-ejemplo"');
const iNext = preview.indexOf('id="hero-next"');
if (!(iFrame < iPrev && iPrev < iNext))
  throw new Error("flechas no flanquean el iframe en el DOM");
// sin red externa nueva en el bloque carrusel
const a = preview.indexOf("/*carrusel-ejemplos*/");
const b = preview.indexOf("/*fin-carrusel-ejemplos*/");
if (a < 0 || b < 0) throw new Error("bloque carrusel no encontrado");
const bloque = preview.slice(a, b);
if (/https?:\/\//.test(bloque)) throw new Error("red externa en carrusel");

// DOM simulado
const slugs = ["piloto-movilidad", "piloto-logistica", "piloto-agro",
  "piloto-gaming", "ajedrez-3d", "go-3d", "rubik-3d", "sudoku-3d",
  "mundo3d", "paridad", "foto-animada", "forma-geometrica"];
const PAGES = {};
for (const s of slugs)
  PAGES[s] = Buffer.from(
    "<html><head></head><body><div><canvas></canvas></div></body></html>"
  ).toString("base64");
const els = {};
function el(id) {
  if (!els[id]) els[id] = { id, textContent: "", innerHTML: "",
    title: "", srcdoc: "", onclick: null, style: {} };
  return els[id];
}
let abierto = null;
const documentStub = {
  getElementById: el,
  addEventListener: (ev, fn) => { documentStub._key = fn; },
};
const fn = new Function("document", "PAGES", "openPage",
  bloque + "\nreturn {EJEMPLOS, muestraEjemplo, siguienteEjemplo," +
  " anteriorEjemplo, get actual(){return ejemploActual;}};");
const api = fn(documentStub, PAGES, (slug, title) => {
  abierto = [slug, title];
});

const gate = {};
gate.ejemplos_12 = api.EJEMPLOS.length === 12 &&
  api.EJEMPLOS.every((e, i) => e[0] === slugs[i]);
gate.defecto_movilidad = api.actual === 0 &&
  el("hero-contador").textContent === "1 / 12" &&
  el("hero-titulo").textContent.includes("Movilidad") &&
  el("hero-ejemplo").srcdoc.includes("hero-solo-animacion");
// anterior desde movilidad -> último
el("hero-prev").onclick();
gate.anterior_circular = api.actual === 11 &&
  el("hero-contador").textContent === "12 / 12" &&
  el("hero-titulo").textContent.includes("forma que evoluciona");
// siguiente vuelve a movilidad
el("hero-next").onclick();
gate.siguiente_circular = api.actual === 0;
// 30 pulsaciones: recorre en orden, título/contador cambian
let pulsaciones = 0, ordenOk = true;
for (let k = 0; k < 30; k++) {
  el("hero-next").onclick(); pulsaciones++;
  const esperado = (k + 1) % 12;
  if (api.actual !== esperado) ordenOk = false;
  if (el("hero-contador").textContent !== (esperado + 1) + " / 12")
    ordenOk = false;
  if (el("hero-titulo").textContent !== api.EJEMPLOS[esperado][1])
    ordenOk = false;
  if (!el("hero-desc-texto").innerHTML) ordenOk = false;
}
gate.treinta_pulsaciones = pulsaciones === 30 && ordenOk;
// pantalla completa del ejemplo mostrado
el("hero-full").onclick();
gate.pantalla_completa = abierto !== null &&
  abierto[0] === api.EJEMPLOS[api.actual][0] &&
  abierto[1] === api.EJEMPLOS[api.actual][2];
// teclas
documentStub._key({ key: "ArrowRight" });
const trasDerecha = api.actual;
documentStub._key({ key: "ArrowLeft" });
gate.teclas = trasDerecha === (30 % 12 + 1) % 12 &&
  api.actual === 30 % 12;

const ok = Object.values(gate).every(Boolean);
const res = { ok, gate, pulsaciones,
  preview_bytes: Buffer.byteLength(preview),
  preview_sha256: crypto.createHash("sha256").update(preview).digest("hex") };
console.log(JSON.stringify(res, null, 2));
if (!ok) process.exit(1);
