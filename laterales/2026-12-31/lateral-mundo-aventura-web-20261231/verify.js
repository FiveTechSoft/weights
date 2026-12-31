// Verificacion: nucleo pagina==node, sellado nuevo, rasgos, frames.
const fs = require("fs"), crypto = require("crypto");
const page = fs.readFileSync(__dirname + "/parche/docs/libro/mundo3d-aventura.html", "utf8");
const m = page.match(/\/\/ CORE-BEGIN\n([\s\S]*?)\/\/ CORE-END/);
if (!m) { console.error("sin marcadores"); process.exit(1); }
const coreSrc = fs.readFileSync(__dirname + "/core.js", "utf8").split('if(typeof module')[0].replace(/\s+$/, "") + "\n";
const hash = s => crypto.createHash("sha256").update(s).digest("hex");
const C = require("./core.js");
function run() {
  const L = new C.Learner(); const w0 = [...L.w];
  for (let i = 0; i < 600; i++) C.runEpisode(L.w, 2000 + i, 0.2, L);
  const sealed = Array.from({ length: 80 }, (_, i) => 21000 + i);
  const shuffled = [...L.w.slice(1), L.w[0]];
  let stepOk = 0;
  for (const s of sealed) { const r = C.createRun(s); while (!r.done) C.stepRun(r, L.w); if (r.success) stepOk++; }
  return { weights: L.w.map(x => Math.round(x * 10000) / 10000),
    sealed_learner: C.evaluate(L.w, sealed),
    sealed_zero: C.evaluate(Array(10).fill(0), sealed),
    sealed_shuffled: C.evaluate(shuffled, sealed),
    stepwise_success: stepOk,
    weight_move: Math.round(Math.hypot(...L.w.map((x, i) => x - w0[i])) * 10000) / 10000 };
}
const r1 = run(), r2 = run();
const rasgos = ["selva","templo","columnas","escalinata","idolo","glifos","musgo",
 "lianas","palmeras","cascada","rio","puente de cuerda","antorcha","trampa rodante",
 "guardian","exploradora","mochila","tesoro","columna de luz","niebla",
 "rayos de sol","pajaros","mariposas","polen","camara orbital","zoom","volcan",
 "sendero de losas","demo en marcha","huellas","cofre"];
const low = page.toLowerCase();
const presentes = rasgos.filter(r => low.includes(r));
const ciudad = ["edificios","coches","farolas","cebra","asfalto"]
  .filter(r => low.includes(r));
// Ejecutar la pagina con DOM/canvas simulados: frames sin errores.
function framesPagina(n) {
  const grad = { addColorStop() {} };
  const ctxStub = new Proxy({}, { get: (t, k) =>
    k === "createLinearGradient" || k === "createRadialGradient" ? () => grad :
    typeof k === "string" ? () => {} : undefined,
    set: () => true });
  const el = () => ({ innerHTML: "", textContent: "", value: "4", style: {},
    children: [], appendChild(c) { this.children.push(c); },
    addEventListener() {}, setPointerCapture() {},
    width: 1100, height: 720, getContext: () => ctxStub });
  const els = {};
  let rafCb = null;
  const sandbox = {
    document: { getElementById: id => els[id] || (els[id] = el()),
                createElement: () => el() },
    performance: { now: () => 0 },
    requestAnimationFrame: cb => { rafCb = cb; },
    console };
  sandbox.window = sandbox;
  const vm = require("vm");
  vm.createContext(sandbox);
  const script = page.match(/<script>([\s\S]*)<\/script>/)[1];
  vm.runInContext(script, sandbox);
  let t = 0;
  for (let i = 0; i < n; i++) { const cb = rafCb; rafCb = null; t += 16.7; cb(t); }
  return n;
}
let frames = 0, frameError = null;
try { frames = framesPagina(180); } catch (e) { frameError = String(e); }
const out = { core_hash_page: hash(m[1].replace(/\s+$/,"")), core_hash_file: hash(coreSrc.replace(/\s+$/,"")),
  core_identical: hash(m[1].replace(/\s+$/,"")) === hash(coreSrc.replace(/\s+$/,"")),
  page_bytes: Buffer.byteLength(page),
  no_network: !/src=|https?:\/\/(?!github\.com)/.test(page),
  wsplang_sin_guion: page.includes("WSPLang") && !page.includes("WSP-Lang"),
  solo_titulo: (page.match(/<h1>/g) || []).length === 1 &&
    !page.includes("Tecnología para mejorar") && !page.includes("está muerto"),
  rasgos_presentes: presentes.length, rasgos,
  rasgos_ciudad: ciudad,
  frames_sin_errores: frames, frame_error: frameError,
  determinismo: JSON.stringify(r1) === JSON.stringify(r2),
  bytes: 20,
  I: Math.round((r1.sealed_learner.success_pct - r1.sealed_shuffled.success_pct) / 20 * 1000 * 10) / 10,
  ...r1 };
console.log(JSON.stringify(out, null, 2));
fs.writeFileSync(__dirname + "/results.json", JSON.stringify(out, null, 2) + "\n");
const ok = out.core_identical && out.no_network && out.wsplang_sin_guion &&
  out.solo_titulo && out.rasgos_presentes >= 24 && ciudad.length === 0 &&
  out.frames_sin_errores === 180 && out.determinismo && out.page_bytes < 90000 &&
  r1.sealed_learner.success_pct >= 90 && r1.sealed_zero.success_pct <= 10 &&
  r1.sealed_shuffled.success_pct <= 10 && r1.sealed_learner.illegal === 0 &&
  r1.weight_move > 0.01;
console.log(ok ? "PUERTA POSITIVA" : "PUERTA NO CRUZA");
process.exit(ok ? 0 : 1);
