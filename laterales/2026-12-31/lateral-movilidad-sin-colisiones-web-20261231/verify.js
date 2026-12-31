// Verifica nucleo identico, cifras selladas, marcadores de calidad
// y runtime con DOM/WebGL simulados (vertices y frames reales).
const fs = require('fs'), crypto = require('crypto');
const page = fs.readFileSync(__dirname + '/parche/docs/libro/piloto-movilidad-3d.html', 'utf8');
const core = page.split('/*CORE-BEGIN*/')[1].split('/*CORE-END*/')[0];
const hash = crypto.createHash('sha256').update(core).digest('hex');
const ref = '2662c7ee26ea6becdc8fc0a0f6ba85e18856393dd040f68e78fe958803146871';
fs.writeFileSync('/tmp/core-calidad.js', core);
delete require.cache['/tmp/core-calidad.js'];
const m = require('/tmp/core-calidad.js');
const r1 = m.correr('movilidad'), r2 = m.correr('movilidad');
const marcas = ['webgl','antialias-dpr','iluminacion-pixel','especular',
  'hemisferica','niebla','gamma','textura-asfalto','textura-fachada',
  'textura-acera','emisivos','conos-luz','reflejos-mojado','sombras-suaves',
  'esferas-suaves','cilindros','balcones','locales','toldos','arboles',
  'farolas-halo','semaforos','ruedas','faros','pilotos','intermitentes',
  'bus','peatones','ciclista','nubes','skyline','sol-halo','lluvia',
  'charcos','cebra','carril-bici','senales','parada-bus','fallback-webgl',
  'holograma-pesos','demo-en-marcha','calles-transversales',
  'calles-paralelas','cruces','trafico-calles','foco-principal',
  'senales-calle','manzanas','angulo-aereo-diagonal','sin-colisiones',
  'distancia-seguridad','fases-semaforo'];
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
    const cb = rafCb; rafCb = null; cb(); msLista.push(Date.now() - tf);
    vertsPorFrame.push(drawVerts - antes); frames++;
  }
  msPorFrame = (Date.now() - t0) / frames;
  const auto = intervalos.filter(x => x.ms === 1500)[0];
  if (auto) { auto.cb(); auto.cb(); auto.cb(); }
} catch (e) { runtimeError = String(e && e.stack || e); }
global.setInterval = realSetInterval;
const estado = elementos['estado'] ? elementos['estado'].textContent : '';
const mT = page.match(/var CALLES_T=\[([^\]]+)\]/);
const mP = page.match(/var CALLES_P=\[([^\]]+)\]/);
const nTrans = mT ? mT[1].split(',').length : 0;
const nPar = mP ? mP[1].split(',').length : 0;
const callesTotal = 1 + nTrans + nPar;
const focoPrincipal = page.includes('var target=[0,2.4,-12]') &&
  page.includes('calle principal enfocada por defecto');
// ---- angulo aereo diagonal por defecto (captura de Antonio) ----
const mYaw = page.match(/var yaw=([0-9.]+),pitch=([0-9.]+),zoom=1/);
const yaw0 = mYaw ? parseFloat(mYaw[1]) : 0;
const pitch0 = mYaw ? parseFloat(mYaw[2]) : 0;
const derivaOk = page.includes('yaw=0.78+Math.sin(t*0.09)*0.05') &&
  page.includes('pitch=0.82+Math.sin(t*0.07)*0.03');
const anguloTexto = page.includes('ángulo aéreo diagonal por defecto') &&
  page.includes('calidad:angulo-aereo-diagonal');
// geometria: proyeccion de avenida (eje -z) y transversal (eje +x)
// sobre los ejes de camara con yaw/pitch por defecto
const off = [Math.sin(yaw0)*Math.cos(pitch0), Math.sin(pitch0),
             Math.cos(yaw0)*Math.cos(pitch0)];
const fwd = off.map(x => -x);
let right = [-fwd[2], 0, fwd[0]];
const nr = Math.hypot(right[0], right[1], right[2]);
right = right.map(x => x / nr);
const up = [right[1]*fwd[2]-right[2]*fwd[1],
            right[2]*fwd[0]-right[0]*fwd[2],
            right[0]*fwd[1]-right[1]*fwd[0]];
function angEje(v) {
  const x = v[0]*right[0]+v[1]*right[1]+v[2]*right[2];
  const y = v[0]*up[0]+v[1]*up[1]+v[2]*up[2];
  return Math.atan2(y, x) * 180 / Math.PI;
}
const angAvenida = angEje([0,0,-1]);
const angTransversal = angEje([1,0,0]);
const radio0 = 52;
const alturaCamara = radio0 * Math.sin(pitch0);
const anguloOk = yaw0 >= 0.70 && yaw0 <= 0.86 &&
  pitch0 >= 0.74 && pitch0 <= 0.90 && derivaOk && anguloTexto &&
  angAvenida >= 25 && angAvenida <= 45 &&
  angTransversal >= -45 && angTransversal <= -25 &&
  alturaCamara >= 25;
const traficoCalles = page.includes('cochesCalles') &&
  page.includes('cruce ocupado');

// ---- vista previa embebida ----
let previewOk = false, previewBytes = 0;
try {
  const prev = fs.readFileSync('/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html', 'utf8');
  previewBytes = Buffer.byteLength(prev);
  const i0 = prev.indexOf('const PAGES=') + 12;
  const i1 = prev.indexOf(';\nfunction openPage', i0);
  const pages = JSON.parse(prev.slice(i0, i1));
  previewOk = Buffer.from(pages['piloto-movilidad'], 'base64').toString('utf8') === page &&
    prev.includes('Piloto Movilidad sin colisiones 3D');
} catch (e) { previewOk = false; }


// ---- trafico sin colisiones: 20000 pasos, solapes par a par ----
let trafico = { vehiculos: 0, pasos: 0, colisiones: -1, minGapCarril: 0,
  recorridoMedio: 0, velMedia: 0, error: null };
try {
  const hook = global.window.__trafico;
  if (!hook) throw new Error('sin gancho __trafico');
  const escenarios = [0.05, 0.5, 1.0, 0.85];
  let colisiones = 0, minGap = 1e9, sumaVel = 0, cuentaVel = 0;
  const ini = hook.vehiculos();
  trafico.vehiculos = ini.length;
  function comprobar(vs) {
    for (let i = 0; i < vs.length; i++) for (let j = i + 1; j < vs.length; j++) {
      const a = vs[i], b = vs[j];
      const solX = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
      const solZ = Math.min(a.z1, b.z1) - Math.max(a.z0, b.z0);
      if (solX > -0.05 && solZ > -0.05) colisiones++;
    }
    // distancia minima entre vehiculos del mismo carril
    const porCarril = {};
    vs.forEach(v => {
      const k = v.eje + '|' + v.carril + '|' + v.dir;
      (porCarril[k] = porCarril[k] || []).push(v);
    });
    Object.values(porCarril).forEach(lista => {
      lista.sort((a, b) => a.eje === 'ns' ?
        a.dir * (a.z0 + a.z1) - b.dir * (b.z0 + b.z1) :
        a.dir * (a.x0 + a.x1) - b.dir * (b.x0 + b.x1));
      for (let i = 0; i < lista.length; i++) {
        const a = lista[i], b = lista[(i + 1) % lista.length];
        let gap;
        if (a.eje === 'ns') {
          const frenteA = a.dir > 0 ? a.z1 : -a.z0;
          const traseraB = b.dir > 0 ? b.z0 : -b.z1;
          gap = traseraB - frenteA;
          if (i === lista.length - 1) gap += (Math.abs(a.carril) < 10 ? 164 : 184);
        } else {
          const frenteA = a.dir > 0 ? a.x1 : -a.x0;
          const traseraB = b.dir > 0 ? b.x0 : -b.x1;
          gap = traseraB - frenteA;
          if (i === lista.length - 1) gap += 104;
        }
        if (gap < minGap) minGap = gap;
      }
    });
  }
  comprobar(ini);
  const recIni = ini.reduce((acc, v) => acc + v.recorrido, 0);
  escenarios.forEach(cong => {
    hook.fijarCongestion(cong);
    for (let paso = 0; paso < 5000; paso++) {
      hook.paso(1 / 60);
      const vs = hook.vehiculos();
      comprobar(vs);
      vs.forEach(v => { sumaVel += v.v; cuentaVel++; });
      trafico.pasos++;
    }
  });
  hook.fijarCongestion(null);
  const fin = hook.vehiculos();
  trafico.colisiones = colisiones;
  trafico.minGapCarril = minGap;
  trafico.recorridoMedio =
    (fin.reduce((acc, v) => acc + v.recorrido, 0) - recIni) / fin.length;
  trafico.velMedia = sumaVel / cuentaVel;
} catch (e) { trafico.error = String(e && e.stack || e); }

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
  demo_en_marcha: page.includes('demo en marcha') && estado.includes('60 episodios'),
  estado_demo: estado,
  runtime_error: runtimeError, frames: frames,
  vertices_por_frame_min: vertsPorFrame.length ? Math.min.apply(null, vertsPorFrame) : 0,
  vertices_por_frame_max: vertsPorFrame.length ? Math.max.apply(null, vertsPorFrame) : 0,
  draw_calls: drawCalls, ms_por_frame_node: msPorFrame,
  ms_mediana_sin_primero: msLista.length > 1 ?
    msLista.slice(1).sort((a, b) => a - b)[Math.floor((msLista.length - 1) / 2)] : 0,
  preview_ok: previewOk, preview_bytes: previewBytes,
  calles_transversales: nTrans, calles_paralelas: nPar,
  calles_total: callesTotal, foco_principal: focoPrincipal,
  trafico_calles: traficoCalles,
  yaw_defecto: yaw0, pitch_defecto: pitch0,
  trafico: trafico,
  sin_colisiones_texto: page.includes('sin colisiones') &&
    !page.includes('WSP-Lang'),
  angulo_avenida_grados: angAvenida,
  angulo_transversal_grados: angTransversal,
  altura_camara: alturaCamara, angulo_aereo_diagonal: anguloOk
};
out.puerta = {
  c1_pagina_webgl_demo: out.sin_red && out.webgl && out.frase && out.slogan && out.demo_en_marcha,
  c2_calidad_30: out.calidad_marcas >= 52 && out.calles_total >= 7 &&
    out.calles_transversales >= 4 && out.calles_paralelas >= 2 &&
    out.foco_principal && out.trafico_calles && out.angulo_aereo_diagonal,
  c3_nucleo_sellado: out.nucleo_identico && r1.aprendiz.r2 >= 0.80 &&
    r1.aprendiz.mae <= 0.08 && r1.revuelto_m.r2 <= r1.aprendiz.r2 - 0.30 &&
    r1.constante.r2 <= 0.10,
  c4_pesos_cambian: r1.distancia_lotes > 0.01,
  c5_determinismo: out.determinismo,
  c6_tamano_bytes: out.pagina_bytes < 170000 && r1.bytes === 14,
  c7_runtime_vertices: !runtimeError && frames >= 30 &&
    out.vertices_por_frame_min >= 20000,
  c8_preview: previewOk,
  c9_sin_colisiones: !trafico.error && trafico.pasos >= 20000 &&
    trafico.colisiones === 0 && trafico.minGapCarril >= 0.8 &&
    trafico.recorridoMedio >= 120 && trafico.velMedia > 1.5 &&
    out.sin_colisiones_texto
};
out.veredicto = Object.values(out.puerta).every(Boolean) ? 'POSITIVO' :
  (out.puerta.c1_pagina_webgl_demo && out.puerta.c2_calidad_30 &&
   out.puerta.c3_nucleo_sellado) ? 'PARCIAL' : 'NEGATIVO';
console.log(JSON.stringify(out, null, 2));
fs.writeFileSync(__dirname + '/results.json', JSON.stringify(out, null, 2));
