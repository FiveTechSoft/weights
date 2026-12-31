// Verificacion: nucleo pagina==node, sellado nuevo, rasgos, frames.
const fs = require("fs"), crypto = require("crypto");
const page = fs.readFileSync(__dirname + "/parche/docs/libro/mundo3d-calidad.html", "utf8");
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
const rasgos = ["cielo","sol con halo","nubes","montanas","niebla","ventanas encendidas",
 "balcones","toldo","rotulo","azotea","deposito","antena","marcas viales","cebra",
 "aceras","farola con halo","faros","pilotos","arbol","parque con fuente","sombra proyectada",
 "oclusion","estela","columna de luz","pajaros","particulas","camara orbital","zoom",
 "demo en marcha","vineta","estrellas"];
const presentes = rasgos.filter(r => page.toLowerCase().includes(r));
const out = { core_hash_page: hash(m[1].replace(/\s+$/,"")), core_hash_file: hash(coreSrc.replace(/\s+$/,"")),
  core_identical: hash(m[1].replace(/\s+$/,"")) === hash(coreSrc.replace(/\s+$/,"")),
  page_bytes: Buffer.byteLength(page),
  no_network: !/src=|https?:\/\/(?!github\.com)/.test(page),
  frase: page.includes("Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos."),
  slogan: page.includes("Tecnología para mejorar la vida de todos"),
  rasgos_presentes: presentes.length, rasgos,
  determinismo: JSON.stringify(r1) === JSON.stringify(r2),
  bytes: 20,
  I: Math.round((r1.sealed_learner.success_pct - r1.sealed_shuffled.success_pct) / 20 * 1000 * 10) / 10,
  ...r1 };
console.log(JSON.stringify(out, null, 2));
fs.writeFileSync(__dirname + "/results.json", JSON.stringify(out, null, 2) + "\n");
const ok = out.core_identical && out.no_network && out.frase && out.slogan &&
  out.rasgos_presentes >= 20 && out.determinismo && out.page_bytes < 90000 &&
  r1.sealed_learner.success_pct >= 90 && r1.sealed_zero.success_pct <= 10 &&
  r1.sealed_shuffled.success_pct <= 10 && r1.sealed_learner.illegal === 0 &&
  r1.weight_move > 0.01;
console.log(ok ? "PUERTA POSITIVA" : "PUERTA NO CRUZA");
process.exit(ok ? 0 : 1);
