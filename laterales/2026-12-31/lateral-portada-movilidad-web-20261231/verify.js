// Puerta portada movilidad (declarada en PLAN.md antes de medir)
const fs = require('fs'), crypto = require('crypto'), cp = require('child_process');
const here = __dirname;
const preview = fs.readFileSync('/home/hatch/workspace/your_files/web-nueva-wsplang-preview.html', 'utf8');
const parche = fs.readFileSync(here + '/parche/docs/index.html', 'utf8');
let fails = [];
const ck = (name, ok, extra='') => { console.log((ok?'OK  ':'FAIL')+' '+name+' '+extra); if(!ok) fails.push(name); };

// 1 hero sin pesos vivos
ck('1 sin pesos vivos', !preview.includes('Pesos vivos, reescribiéndose ahora') &&
   !preview.includes('id="live"') && !preview.includes('wbars') &&
   preview.includes('Movilidad viva, aprendiendo ahora') &&
   preview.includes('portada:movilidad-en-vez-de-pesos'));
// 2 iframe en marcha al abrir, altura >=360
const mH = preview.match(/id="hero-movilidad"[^>]*height:(\d+)px/);
ck('2 iframe hero >=360px + srcdoc al cargar', !!mH && +mH[1] >= 360 &&
   preview.includes("PAGES['piloto-movilidad']") && preview.includes('f.srcdoc='),
   mH ? mH[1]+'px' : 'sin iframe');
// 3 pagina movilidad embebida intacta en contenido clave
const i0 = preview.indexOf('const PAGES=') + 'const PAGES='.length;
const i1 = preview.indexOf(';\nfunction openPage', i0);
const pages = JSON.parse(preview.slice(i0, i1));
const mov = Buffer.from(pages['piloto-movilidad'], 'base64').toString('utf8');
const hash = crypto.createHash('sha256').update(Buffer.from(pages['piloto-movilidad'],'base64')).digest('hex');
ck('3 movilidad embebida angulo/7calles/demo', mov.includes('ángulo aéreo diagonal') &&
   mov.length > 40000, 'bytes='+Buffer.byteLength(mov)+' sha='+hash.slice(0,12));
ck('3b metrica en bloque', preview.includes('R² sellado 0,986 · 14 bytes'));
// 4 resto portada intacto
ck('4 frase/slogan/kpis/tarjetas', preview.includes('Un modelo estático de IA está muerto') &&
   preview.includes('Tecnología para mejorar la vida de todos') &&
   preview.includes('function openPage') &&
   (preview.match(/class="card"/g)||[]).length >= 8,
   'tarjetas='+(preview.match(/class="card"/g)||[]).length);
// 5 sin red nueva en bloque + regeneracion byte-identica
const hero = preview.slice(preview.indexOf('<div class="stage"'), preview.indexOf('</section>', preview.indexOf('<div class="stage"')));
ck('5 sin http en hero', !/https?:\/\//.test(hero), 'heroBytes='+Buffer.byteLength(hero));
const before = crypto.createHash('sha256').update(parche).digest('hex');
cp.execFileSync('python3', [here + '/build_page.py'], {stdio:'pipe'});
const after = crypto.createHash('sha256').update(fs.readFileSync(here + '/parche/docs/index.html')).digest('hex');
ck('5b regeneracion byte-identica', before === after, after.slice(0,12));
ck('5c parche repo iframe libro', parche.includes('src="libro/piloto-movilidad-3d.html"') &&
   parche.includes('portada:movilidad-en-vez-de-pesos'));
// 6 runtime simulado: ejecutar script hero extraido con stub DOM
let iframe = {};
const documentStub = { getElementById: id => id === 'hero-movilidad' ? iframe : null };
const k = preview.indexOf('// Portada: movilidad');
const e = preview.indexOf('</script>', k);
const script = preview.slice(k, e);
new Function('document','PAGES','atob','TextDecoder', script)(
  documentStub, pages, s => Buffer.from(s,'base64').toString('binary'), TextDecoder);
ck('6 runtime hero rellena iframe', typeof iframe.srcdoc === 'string' &&
   iframe.srcdoc === mov, 'srcdocBytes='+(iframe.srcdoc?Buffer.byteLength(iframe.srcdoc):0));
// 7 vista previa verificada por relectura (este mismo fichero)
ck('7 preview en disco con bloque', preview.includes('hero-movilidad'));

const results = { gate: fails.length ? 'FAIL' : 'POSITIVO', fails,
  hero_height_px: mH ? +mH[1] : null, movilidad_bytes: Buffer.byteLength(mov),
  movilidad_sha256: hash, parche_sha256: after, preview_bytes: Buffer.byteLength(preview),
  tarjetas: (preview.match(/class="card"/g)||[]).length };
fs.writeFileSync(here + '/results.json', JSON.stringify(results, null, 2));
console.log(JSON.stringify(results, null, 2));
process.exit(fails.length ? 1 : 0);
