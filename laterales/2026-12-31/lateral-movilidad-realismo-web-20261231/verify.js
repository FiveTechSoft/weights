// Verifica nucleo identico al piloto anterior y cifras selladas en node.
const fs=require('fs'),crypto=require('crypto');
const page=fs.readFileSync(__dirname+'/parche/docs/libro/piloto-movilidad-3d.html','utf8');
const core=page.split('/*CORE-BEGIN*/')[1].split('/*CORE-END*/')[0];
const hash=crypto.createHash('sha256').update(core).digest('hex');
const ref='de92f54e255edb3f034ed09facb17735e5587152d3c0d84b094175db673c75d0';
// el hash de referencia anterior incluia marcadores? se recalcula abajo en python
fs.writeFileSync('/tmp/core-realismo.js',core);
const m=require('/tmp/core-realismo.js');
const r1=m.correr('movilidad'),r2=m.correr('movilidad');
const marcas=['cielo-atardecer','nubes','skyline-niebla','fachadas','balcones','arboles','aceras','cebra','semaforos','farolas','ruedas-giran','faros-cono','pilotos-freno','intermitentes','bus','peatones','ciclista','sombras','lluvia-salpicaduras','charcos-reflejos','senales','parada-bus','demo-en-marcha'];
const presentes=marcas.filter(k=>page.includes('realismo:'+k));
const out={hash_nucleo:hash,hash_referencia:ref,nucleo_identico:hash===ref,
  aprendiz:r1.aprendiz,revuelto:r1.revuelto_m,constante:r1.constante,base:r1.base,
  distancia_lotes:r1.distancia_lotes,bytes:r1.bytes,
  I:(r1.aprendiz.r2-r1.revuelto_m.r2)/r1.bytes*1000,
  determinismo:JSON.stringify(r1)===JSON.stringify(r2),
  pagina_bytes:Buffer.byteLength(page),
  sin_red:!/(src=|href="http(?!s:\/\/github\.com\/FiveTechSoft\/weights))/.test(page),
  es_3d:page.includes('yaw')&&page.includes('pitch'),
  frase:page.includes('Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.'),
  slogan:page.includes('Tecnología para mejorar la vida de todos'),
  realismo_marcas:presentes.length,realismo_lista:presentes,
  demo_en_marcha:page.includes('demo en marcha')&&page.includes('setInterval')};
console.log(JSON.stringify(out,null,2));
fs.writeFileSync(__dirname+'/results.json',JSON.stringify(out,null,2));
