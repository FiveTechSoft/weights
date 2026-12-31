const fs=require('fs'),crypto=require('crypto');
const html=fs.readFileSync(__dirname+'/parche/docs/libro/foto-animada.html','utf8');
const core=html.match(/\/\*CORE-START\*\/([\s\S]*?)\/\*CORE-END\*\//)[1];
const {makeModel,scene,liveEpisode,metrics}=eval(core+';({makeModel,scene,liveEpisode,metrics})');
function run(){const m=makeModel(20261231);let frames=0;
 for(let i=0;i<180;i++){scene(i/30);frames++}
 for(let e=0;e<12;e++)liveEpisode(m);return{m,frames,met:metrics(m)}}
const a=run(),b=run();
const assert=(c,msg)=>{if(!c)throw new Error(msg)};
assert(a.frames>=150,'frames');
assert(JSON.stringify(a.met)===JSON.stringify(b.met),'determinismo');
assert(a.met.edit<0.2*a.met.base,'editado no acerca');
assert(a.met.edit<a.met.placebo,'placebo iguala');
assert(a.met.edit<a.met.shuffled&&a.met.edit<a.met.constant,'controles');
assert(!/https?:\/\//.test(html),'red externa');
assert(html.includes('miniatura CPU')&&html.includes('no Wan'),'limite honesto');
assert(html.includes('requestAnimationFrame(frame)'),'demo en marcha');
// rasgos elaborados declarados en el comentario de detalle
const traits=html.match(/Rasgos de detalle elaborados \(contados en verificacion\):([\s\S]*?)\*\//)[1]
 .split(/\s+/).filter(w=>/^[a-z][a-z-]*$/.test(w));
assert(traits.length>=25,'rasgos '+traits.length);
assert(!html.includes('wy-58'),'figura de palitos residual');
// ejecutar draw() real con stub de canvas: 150 frames x 3 modos sin errores
let calls=0;
const grad={addColorStop(){}};
const ctx=new Proxy({},{get:(o,k)=>{if(k==='createLinearGradient'||k==='createRadialGradient')
  return()=>{calls++;return grad};return(...args)=>{calls++}},
 set:()=>true});
const els={};['cv-base','cv-edit','cv-plac'].forEach(id=>
 els[id]={width:640,height:400,getContext:()=>ctx});
els['intensity']={value:85};els['pause']={};els['episode']={};els['weights']={};
['m-base','m-edit','m-plac'].forEach(id=>els[id]={});
let rafCb=null;
const sandbox={document:{getElementById:id=>els[id]},
 performance:{now:()=>0},requestAnimationFrame:cb=>{rafCb=cb}};
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
new Function('document','performance','requestAnimationFrame',script)
 (sandbox.document,sandbox.performance,sandbox.requestAnimationFrame);
for(let f=0;f<150;f++){const cb=rafCb;rafCb=null;cb(f*33.3);assert(rafCb,'raf frame '+f)}
assert(calls>50000,'llamadas dibujo '+calls);
console.log(JSON.stringify({ok:true,frames:a.frames,draw_frames:150,draw_calls:calls,
 episodes:a.m.episode,detail_traits:traits.length,traits,
 metrics:a.met,core_sha256:crypto.createHash('sha256').update(core).digest('hex'),
 page_bytes:Buffer.byteLength(html)},null,2));
