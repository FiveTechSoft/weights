const fs=require('fs'),crypto=require('crypto');
const html=fs.readFileSync(__dirname+'/parche/docs/libro/foto-animada.html','utf8');
const core=html.match(/\/\*CORE-START\*\/([\s\S]*?)\/\*CORE-END\*\//)[1];
const {makeModel,scene,liveEpisode,metrics}=eval(core+';({makeModel,scene,liveEpisode,metrics})');
function run(){const m=makeModel(20261231);let frames=0;
 for(let i=0;i<150;i++){scene(i/30);frames++}
 for(let e=0;e<12;e++)liveEpisode(m);return{m,frames,met:metrics(m)}}
const a=run(),b=run();
const assert=(c,msg)=>{if(!c)throw new Error(msg)};
assert(a.frames>=120,'frames');
assert(JSON.stringify(a.met)===JSON.stringify(b.met),'determinismo');
assert(a.met.edit<0.2*a.met.base,'editado no acerca');
assert(a.met.edit<a.met.placebo,'placebo iguala');
assert(a.met.edit<a.met.shuffled&&a.met.edit<a.met.constant,'controles');
assert(!/https?:\/\//.test(html),'red externa');
assert(html.includes('miniatura CPU')&&html.includes('no Wan'),'limite honesto');
assert(html.includes('requestAnimationFrame(frame)'),'demo en marcha');
console.log(JSON.stringify({ok:true,frames:a.frames,episodes:a.m.episode,
 metrics:a.met,core_sha256:crypto.createHash('sha256').update(core).digest('hex'),
 page_bytes:Buffer.byteLength(html)},null,2));
