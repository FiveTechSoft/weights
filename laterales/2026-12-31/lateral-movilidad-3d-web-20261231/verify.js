// Extrae el nucleo entre marcadores de la pagina y lo ejecuta:
// debe dar las mismas cifras selladas que el piloto 2D.
const fs=require('fs'),crypto=require('crypto');
const html=fs.readFileSync('parche/docs/libro/piloto-movilidad-3d.html','utf8');
const m=html.match(/\/\*CORE-BEGIN\*\/([\s\S]*?)\/\*CORE-END\*\//);
if(!m){console.error('sin marcadores');process.exit(1);}
const core=m[1];
const hash=crypto.createHash('sha256').update(core).digest('hex');
const coreRef=fs.readFileSync('../lateral-pilotos-categorias-web-20261231/core.js','utf8');
const hashRef=crypto.createHash('sha256').update('\n'+coreRef.replace(/\n$/,'')+'\n').digest('hex');
const api=eval(core+';({correr:correr})');
function run(){return api.correr('movilidad');}
const a=run(),b=run();
const out={hash_nucleo:hash,hash_referencia:hashRef,
  nucleo_identico:hash===hashRef,
  aprendiz:a.aprendiz,revuelto:a.revuelto_m,constante:a.constante,
  base:a.base,distancia_lotes:a.distancia_lotes,bytes:a.bytes,
  I:(a.aprendiz.r2-a.revuelto_m.r2)/a.bytes*1000,
  determinismo:JSON.stringify(a)===JSON.stringify(b),
  pagina_bytes:Buffer.byteLength(html),
  sin_red:!/src=|https?:\/\/(?!github\.com)/.test(html),
  es_3d:/yaw/.test(html)&&/pitch/.test(html)&&/pointerdown/.test(html)&&/proj\(/.test(html),
  frase:html.includes('Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.'),
  slogan:html.includes('Tecnología para mejorar la vida de todos')};
console.log(JSON.stringify(out,null,2));
fs.writeFileSync('results.json',JSON.stringify(out,null,2)+'\n');
