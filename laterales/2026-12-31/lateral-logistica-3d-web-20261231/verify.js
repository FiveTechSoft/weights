// Verifica nucleo identico a core.js pilotos y cifras selladas en node,
// mas 150 frames de render con DOM/canvas simulados (demo en marcha).
const fs=require('fs'),crypto=require('crypto');
const page=fs.readFileSync(__dirname+'/parche/docs/libro/piloto-logistica-3d.html','utf8');
const core=page.split('/*CORE-BEGIN*/')[1].split('/*CORE-END*/')[0];
const ref=fs.readFileSync('/home/hatch/workspace/weights-improvement/lateral-pilotos-categorias-web-20261231/core.js','utf8');
const hash=crypto.createHash('sha256').update(core).digest('hex');
const hashRef=crypto.createHash('sha256').update(ref).digest('hex');
fs.writeFileSync('/tmp/core-logistica3d.js',core);
delete require.cache['/tmp/core-logistica3d.js'];
const m=require('/tmp/core-logistica3d.js');
const r1=m.correr('logistica'),r2=m.correr('logistica');
// render simulado: extrae segundo script y lo ejecuta con stubs
const scripts=[...page.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x=>x[1]);
let rafCb=null,intervalos=0,frames=0,errores=[];
const grad={addColorStop(){}};
const ctxStub=new Proxy({},{get:(o,k)=>{
  if(k==='createLinearGradient'||k==='createRadialGradient')return()=>grad;
  if(typeof k==='string')return o[k]!==undefined?o[k]:(()=>{});
  return undefined;},set:(o,k,v)=>{o[k]=v;return true;}});
function elem(){return {style:{},children:[],appendChild(c){this.children.push(c);},
  addEventListener(){},setPointerCapture(){},getContext:()=>ctxStub,
  set innerHTML(v){this._h=v;},get innerHTML(){return this._h||'';},
  textContent:'',value:50};}
const elems={};
global.document={getElementById:id=>elems[id]||(elems[id]=elem()),
  createElement:()=>elem()};
global.requestAnimationFrame=cb=>{rafCb=cb;};
const realSetInterval=setInterval;
global.setInterval=(cb,ms)=>{intervalos++;return 1;};
try{
  eval(scripts[0]+'\n'+scripts[1]);
  for(let i=0;i<150;i++){const cb=rafCb;rafCb=null;cb();frames++;}
}catch(e){errores.push(String(e&&e.stack||e));}
global.setInterval=realSetInterval;
const marcas=['cielo','nubes','mar-olas','reflejos','barco','puente','gruas-sts','spreader-mueve','contenedores-corrugado','camiones','ruedas','reach-stacker','farolas','faro-haz','gaviotas','viento','noche-focos','cola-barcos','sombras','niebla','muelle','demo-en-marcha'];
const presentes=marcas.filter(k=>page.includes(k));
const out={hash_nucleo:hash,hash_core_js:hashRef,nucleo_identico:hash===hashRef,
  aprendiz:r1.aprendiz,revuelto:r1.revuelto_m,constante:r1.constante,base:r1.base,
  distancia_lotes:r1.distancia_lotes,bytes:r1.bytes,
  I:(r1.aprendiz.r2-r1.revuelto_m.r2)/r1.bytes*1000,
  determinismo:JSON.stringify(r1)===JSON.stringify(r2),
  pagina_bytes:Buffer.byteLength(page),
  sin_red:!/(src=|href="http(?!s:\/\/github\.com\/FiveTechSoft\/weights))/.test(page),
  es_3d:page.includes('yaw')&&page.includes('pitch'),
  frase:page.includes('Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.'),
  slogan:page.includes('Tecnología para mejorar la vida de todos'),
  calidad_marcas:presentes.length,calidad_lista:presentes,
  demo_en_marcha:page.includes('demo en marcha')&&intervalos>0,
  frames_render:frames,errores_render:errores};
console.log(JSON.stringify(out,null,2));
fs.writeFileSync(__dirname+'/results.json',JSON.stringify(out,null,2));
