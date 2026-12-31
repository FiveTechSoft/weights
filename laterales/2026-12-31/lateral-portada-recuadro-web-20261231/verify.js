// Puerta recuadro portada movilidad (declarada en PLAN.md antes de medir)
const fs = require('fs'), crypto = require('crypto'), cp = require('child_process');
const here = __dirname;
const preview = fs.readFileSync('/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html', 'utf8');
const parche = fs.readFileSync(here + '/parche/docs/index.html', 'utf8');
let fails = [];
const ck = (name, ok, extra='') => { console.log((ok?'OK  ':'FAIL')+' '+name+' '+extra); if(!ok) fails.push(name); };

// 1 recuadro mayor: hero 1 columna + iframe aspect-ratio, sin 420 fijo
ck('1 hero 1 columna + aspect-ratio 16/8.6',
   preview.includes('.hero{position:relative;padding:4.5rem 0 3rem;display:grid;grid-template-columns:1fr;gap:1.6rem') &&
   preview.includes('id="hero-movilidad"') &&
   preview.includes('aspect-ratio:16/8.6;min-height:340px') &&
   !preview.includes('height:420px') &&
   preview.includes('portada:movilidad-recuadro-grande'));
// 2 animación visible por defecto: solo-animación + srcdoc al cargar
ck('2 solo animacion al abrir, sin scroll',
   preview.includes('hero-solo-animacion') &&
   preview.includes('nav,.hero,.grid,footer{display:none!important}') &&
   preview.includes('overflow:hidden!important') &&
   preview.includes('scrolling="no"') &&
   preview.includes("PAGES['piloto-movilidad']") && preview.includes('f.srcdoc='));
// 3 página movilidad embebida intacta en contenido clave
const i0 = preview.indexOf('const PAGES=') + 'const PAGES='.length;
const i1 = preview.indexOf(';\nfunction openPage', i0);
const pages = JSON.parse(preview.slice(i0, i1));
const movBuf = Buffer.from(pages['piloto-movilidad'], 'base64');
const mov = movBuf.toString('utf8');
const hash = crypto.createHash('sha256').update(movBuf).digest('hex');
ck('3 movilidad embebida angulo/demo', mov.includes('ángulo aéreo diagonal') &&
   mov.includes('Demo en marcha') && mov.length > 40000,
   'bytes='+movBuf.length+' sha='+hash.slice(0,12));
ck('3b metrica en bloque', preview.includes('R² sellado 0,986 · 14 bytes'));
// 4 resto portada intacto
ck('4 frase/slogan/WSPLang/tarjetas', preview.includes('Un modelo estático de IA está muerto') &&
   preview.includes('Tecnología para mejorar la vida de todos') &&
   preview.includes('WSPLang') && !preview.includes('WSP-Lang') &&
   preview.includes('function openPage') &&
   (preview.match(/class="card"/g)||[]).length >= 8,
   'tarjetas='+(preview.match(/class="card"/g)||[]).length);
// 5 sin red nueva en bloque + regeneración byte-idéntica + parche repo
const hs = preview.indexOf('<div class="stage"');
const hero = preview.slice(hs, preview.indexOf('</section>', hs));
ck('5 sin http en hero', !/https?:\/\//.test(hero), 'heroBytes='+Buffer.byteLength(hero));
const before = crypto.createHash('sha256').update(parche).digest('hex');
cp.execFileSync('python3', [here + '/build_page.py'], {stdio:'pipe'});
const after = crypto.createHash('sha256').update(fs.readFileSync(here + '/parche/docs/index.html')).digest('hex');
ck('5b regeneracion byte-identica', before === after, after.slice(0,12));
ck('5c parche repo iframe libro + solo-animacion',
   parche.includes('src="libro/piloto-movilidad-3d.html"') &&
   parche.includes('hero-solo-animacion') &&
   parche.includes('aspect-ratio:16/8.6') &&
   parche.includes('grid-template-columns:1fr'));
// 6 runtime simulado: script hero rellena iframe con página + estilo
let iframe = {};
const documentStub = { getElementById: id => id === 'hero-movilidad' ? iframe : null };
const k = preview.indexOf('// Portada: movilidad');
const e = preview.indexOf('</script>', k);
const script = preview.slice(k, e);
new Function('document','PAGES','atob','TextDecoder', script)(
  documentStub, pages, s => Buffer.from(s,'base64').toString('binary'), TextDecoder);
ck('6 runtime srcdoc = pagina + estilo solo-animacion',
   typeof iframe.srcdoc === 'string' &&
   iframe.srcdoc.includes('<style id="hero-solo-animacion">') &&
   iframe.srcdoc.includes('<canvas id="escena"') &&
   iframe.srcdoc.includes('Demo en marcha') &&
   iframe.srcdoc.replace(/<style id="hero-solo-animacion">.*?<\/style>/, '') === mov,
   'srcdocBytes='+(iframe.srcdoc?Buffer.byteLength(iframe.srcdoc):0));
// 7 vista previa verificada por relectura
ck('7 preview en disco con recuadro grande', preview.includes('portada:movilidad-recuadro-grande'));

const results = { gate: fails.length ? 'FAIL' : 'POSITIVO', fails,
  hero_layout: '1 columna, iframe aspect-ratio 16/8.6 min-height 340px',
  movilidad_bytes: movBuf.length, movilidad_sha256: hash,
  parche_sha256: after, preview_bytes: Buffer.byteLength(preview),
  tarjetas: (preview.match(/class="card"/g)||[]).length };
fs.writeFileSync(here + '/results.json', JSON.stringify(results, null, 2));
console.log(JSON.stringify(results, null, 2));
process.exit(fails.length ? 1 : 0);
