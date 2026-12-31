const fs=require('fs'),crypto=require('crypto');
const html=fs.readFileSync(__dirname+'/parche/docs/libro/foto-animada.html','utf8');
const core=html.match(/\/\*CORE-START\*\/([\s\S]*?)\/\*CORE-END\*\//)[1];
const {makeModel,scene,liveEpisode,metrics,diffStats}=
 eval(core+';({makeModel,scene,liveEpisode,metrics,diffStats})');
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
// resaltado del cambio
for(const s of ['cv-hero','cv-diff','Parpadeo A/B','Barrido automatico',
 'Mapa de diferencias','ANTES','DESPUES','wipeAuto','drawDiff','diffStats'])
 assert(html.includes(s),'falta '+s);
assert(html.includes('value="100"'),'intensidad 100 por defecto');
const chips=(html.match(/class="chip"/g)||[]).length;
const badges=(html.match(/class="badge"/g)||[]).length;
assert(chips>=5&&badges>=5,'anotaciones '+chips+'/'+badges);
// diffStats exacto en sinteticos: identico=0, distinto>0
const px=new Uint8ClampedArray([10,20,30,255,200,100,50,255]);
const same=diffStats(px,px.slice());
assert(same.changed===0&&same.mean===0&&same.max===0,'diff identico');
const px2=px.slice();px2[0]=110; // un pixel de dos cambia 100
const d2=diffStats(px,px2);
assert(d2.changed===0.5&&d2.max===100&&d2.mean===50,'diff distinto '+JSON.stringify(d2));
// rasgos elaborados de la escena anterior
const traits=html.match(/Rasgos de detalle elaborados \(contados en verificacion\):([\s\S]*?)\*\//)[1]
 .split(/\s+/).filter(w=>/^[a-z][a-z-]*$/.test(w));
assert(traits.length>=25,'rasgos '+traits.length);
// ejecutar la pagina real con stub de canvas: 150 frames sin errores,
// incluyendo cortina, parpadeo (apagado) y mapa de diferencias por pixel
let calls=0,diffRuns=0;
const grad={addColorStop(){}};
function fakeCtx(cv){return new Proxy({canvas:cv},{
 get:(o,k)=>{
  if(k==='createLinearGradient'||k==='createRadialGradient')
   return()=>{calls++;return grad};
  if(k==='getImageData')return(x,y,w,h)=>{diffRuns++;
   const data=new Uint8ClampedArray(w*h*4);
   const seed=cv&&cv._seed||0;
   for(let i=0;i<data.length;i+=4){data[i]=(i/4+seed)%256;
    data[i+1]=(i/7+seed*3)%256;data[i+2]=90;data[i+3]=255}
   return{data,width:w,height:h}};
  if(k==='createImageData')return(w,h)=>
   ({data:new Uint8ClampedArray(w*h*4),width:w,height:h});
  return(...args)=>{calls++}},
 set:()=>true})}
function fakeCanvas(seed){const cv={width:640,height:400,_seed:seed||0,
 style:{},addEventListener(){},getBoundingClientRect:()=>({left:0,width:960})};
 cv.getContext=()=>fakeCtx(cv);return cv}
const els={};
['cv-base','cv-edit','cv-plac','cv-hero','cv-diff'].forEach((id,i)=>
 els[id]=fakeCanvas(i*40));
els['hero']=fakeCanvas(0);
els['intensity']={value:100};els['pause']={};els['episode']={};
els['weights']={};els['blink']={};els['sweep']={};els['wipe-label']={};
['m-base','m-edit','m-plac','m-diff'].forEach(id=>els[id]={});
let rafCb=null;
const documentStub={getElementById:id=>els[id],
 createElement:()=>fakeCanvas(0)};
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];
new Function('document','performance','requestAnimationFrame',script)
 (documentStub,{now:()=>0},cb=>{rafCb=cb});
for(let f=0;f<150;f++){const cb=rafCb;rafCb=null;cb(f*33.3);
 assert(rafCb,'raf frame '+f)}
assert(calls>50000,'llamadas dibujo '+calls);
assert(diffRuns>=40,'mapa diferencias ejecutado '+diffRuns);
assert(/pixeles cambiados/.test(els['m-diff'].textContent||''),
 'm-diff sin texto: '+els['m-diff'].textContent);
console.log(JSON.stringify({ok:true,frames:a.frames,draw_frames:150,
 draw_calls:calls,diff_runs:diffRuns,chips,badges,
 episodes:a.m.episode,detail_traits:traits.length,
 metrics:a.met,diff_synthetic:{same,d2},
 core_sha256:crypto.createHash('sha256').update(core).digest('hex'),
 page_bytes:Buffer.byteLength(html)},null,2));
