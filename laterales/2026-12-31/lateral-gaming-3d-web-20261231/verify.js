// Verifica nucleo identico, cifras selladas, marcadores de calidad
// y runtime con DOM/WebGL simulados (vertices y frames reales).
const fs = require('fs'), crypto = require('crypto');
const page = fs.readFileSync(__dirname + '/parche/docs/libro/piloto-gaming-3d.html', 'utf8');
const core = page.split('/*CORE-BEGIN*/')[1].split('/*CORE-END*/')[0];
const hash = crypto.createHash('sha256').update(core).digest('hex');
const ref = crypto.createHash('sha256').update(fs.readFileSync('/home/hatch/workspace/weights-improvement/lateral-pilotos-categorias-web-20261231/core.js','utf8')).digest('hex');
fs.writeFileSync('/tmp/core-calidad.js', core);
delete require.cache['/tmp/core-calidad.js'];
const m = require('/tmp/core-calidad.js');
const r1 = m.correr('gaming'), r2 = m.correr('gaming');
const marcas = ["webgl", "antialias-dpr", "iluminacion-pixel", "especular", "hemisferica", "niebla", "gamma", "textura-hierba", "textura-piedra", "textura-madera", "lava", "cristal", "armadura", "emisivos", "halos", "sombras-suaves", "cielo", "sol-halo", "luna", "estrellas", "nubes", "arena-runas", "castillo", "torres", "banderas", "heroe", "espada", "escudo", "jefe-npc", "cuernos", "aura", "barra-vida", "esbirros", "proyectiles", "estelas", "cristales", "cofres", "arboles", "antorchas", "particulas", "holograma-pesos", "fallback-webgl", "demo-en-marcha"];
const presentes = marcas.filter(k => page.includes('calidad:' + k));

// ---- DOM + WebGL simulados que cuentan vertices dibujados ----
let drawVerts = 0, drawCalls = 0, attribIdx = 0;
const fakeGL = new Proxy({}, { get: function (o, prop) {
  if (prop === 'createShader' || prop === 'createProgram' ||
      prop === 'createBuffer' || prop === 'getUniformLocation')
    return function () { return {}; };
  if (prop === 'getShaderParameter' || prop === 'getProgramParameter')
    return function () { return true; };
  if (prop === 'getAttribLocation') return function () { return attribIdx++; };
  if (prop === 'drawArrays') return function (mode, first, count) {
    drawVerts += count; drawCalls++; };
  if (typeof prop === 'string' && prop === prop.toUpperCase()) return 1;
  return function () {};
}});
const elementos = {};
function makeEl(id) {
  return { id: id, children: [], style: {}, value: 50, textContent: '',
    innerHTML: '', clientWidth: 1120, clientHeight: 602,
    width: 1120, height: 602,
    appendChild: function (c) { this.children.push(c); },
    addEventListener: function () {},
    setAttribute: function () {},
    setPointerCapture: function () {},
    getContext: function () { return fakeGL; } };
}
const documentStub = {
  getElementById: function (id) {
    if (!elementos[id]) elementos[id] = makeEl(id);
    return elementos[id]; },
  createElement: function () { return makeEl(''); }
};
const script = page.split('<script>')[1].split('</script>')[0];
let rafCb = null; const intervalos = [];
global.document = documentStub;
global.window = { devicePixelRatio: 2 };
global.requestAnimationFrame = function (cb) { rafCb = cb; };
const realSetInterval = setInterval;
global.setInterval = function (cb, ms) {
  intervalos.push({ cb: cb, ms: ms }); return intervalos.length; };
global.clearInterval = function () {};
let runtimeError = null, frames = 0, vertsPorFrame = [], msPorFrame = 0, msLista = [];
try {
  eval(script);
  const t0 = Date.now();
  for (let i = 0; i < 30; i++) {
    const antes = drawVerts; const tf = Date.now();
    const cb = rafCb; rafCb = null; cb(i*16.7); msLista.push(Date.now() - tf);
    vertsPorFrame.push(drawVerts - antes); frames++;
  }
  msPorFrame = (Date.now() - t0) / frames;
  const auto = intervalos.filter(x => x.ms === 2800)[0];
  if (auto) { auto.cb(); auto.cb(); auto.cb(); }
} catch (e) { runtimeError = String(e && e.stack || e); }
global.setInterval = realSetInterval;
const estado = elementos['estado'] ? elementos['estado'].textContent : '';

// ---- vista previa embebida ----
let previewOk = false, previewBytes = 0;
try {
  const prev = fs.readFileSync('/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html', 'utf8');
  previewBytes = Buffer.byteLength(prev);
  const i0 = prev.indexOf('const PAGES=') + 12;
  const i1 = prev.indexOf(';\nfunction openPage', i0);
  const pages = JSON.parse(prev.slice(i0, i1));
  previewOk = Buffer.from(pages['piloto-gaming'], 'base64').toString('utf8') === page &&
    prev.includes('Piloto Gaming 3D');
} catch (e) { previewOk = false; }

const out = {
  hash_nucleo: hash, hash_referencia: ref, nucleo_identico: hash === ref,
  aprendiz: r1.aprendiz, revuelto: r1.revuelto_m, constante: r1.constante,
  base: r1.base, distancia_lotes: r1.distancia_lotes, bytes: r1.bytes,
  I: (r1.aprendiz.r2 - r1.revuelto_m.r2) / r1.bytes * 1000,
  determinismo: JSON.stringify(r1) === JSON.stringify(r2),
  pagina_bytes: Buffer.byteLength(page),
  sin_red: !/(src=|href="http(?!s:\/\/github\.com\/FiveTechSoft\/weights))/.test(page),
  webgl: page.includes('getContext("webgl"') && page.includes('antialias:true'),
  frase: page.includes('Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.'),
  slogan: page.includes('Tecnología para mejorar la vida de todos'),
  calidad_marcas: presentes.length, calidad_lista: presentes,
  demo_en_marcha: page.includes('demo ya está en marcha') && estado.includes('episodios vividos'),
  estado_demo: estado,
  runtime_error: runtimeError, frames: frames,
  vertices_por_frame_min: vertsPorFrame.length ? Math.min.apply(null, vertsPorFrame) : 0,
  vertices_por_frame_max: vertsPorFrame.length ? Math.max.apply(null, vertsPorFrame) : 0,
  draw_calls: drawCalls, ms_por_frame_node: msPorFrame,
  ms_mediana_sin_primero: msLista.length > 1 ?
    msLista.slice(1).sort((a, b) => a - b)[Math.floor((msLista.length - 1) / 2)] : 0,
  preview_ok: previewOk, preview_bytes: previewBytes
};
out.puerta = {
  c1_pagina_webgl_demo: out.sin_red && out.webgl && out.frase && out.slogan && out.demo_en_marcha,
  c2_calidad_32: out.calidad_marcas >= 32,
  c3_nucleo_sellado: out.nucleo_identico && r1.aprendiz.r2 >= 0.80 &&
    r1.aprendiz.mae <= 0.08 && r1.revuelto_m.r2 <= r1.aprendiz.r2 - 0.30 &&
    r1.constante.r2 <= 0.10,
  c4_pesos_cambian: r1.distancia_lotes > 0.01,
  c5_determinismo: out.determinismo,
  c6_tamano_bytes: out.pagina_bytes < 120000 && r1.bytes === 14,
  c7_runtime_vertices: !runtimeError && frames >= 30 &&
    out.vertices_por_frame_min >= 20000,
  c8_preview: previewOk
};
out.veredicto = Object.values(out.puerta).every(Boolean) ? 'POSITIVO' :
  (out.puerta.c1_pagina_webgl_demo && out.puerta.c2_calidad_32 &&
   out.puerta.c3_nucleo_sellado) ? 'PARCIAL' : 'NEGATIVO';
console.log(JSON.stringify(out, null, 2));
fs.writeFileSync(__dirname + '/results.json', JSON.stringify(out, null, 2));
