const fs=require('fs'),path=require('path');
const here=__dirname,core=require(path.join(here,'core.js'));
const r1=core.runExperiment(),r2=core.runExperiment();
const page=fs.readFileSync(path.join(here,'parche/docs/libro/musica-clasica.html'),'utf8');
const coreSrc=fs.readFileSync(path.join(here,'core.js'),'utf8');
// 180 frames con DOM/canvas simulados
let frames=0,rafCb=null;
const grad={addColorStop(){}};
const ctxStub=new Proxy({},{get:(t,p)=>p==='createLinearGradient'||p==='createRadialGradient'?()=>grad:()=>{},set:()=>true});
const el=()=>({children:[],style:{},textContent:'',className:'',appendChild(c){this.children.push(c)},getContext:()=>ctxStub,width:1100,height:560});
const els={};let _snd=el(),_live=el(),_info=el(),_emos=el(),_cv=el();
global.document={getElementById:id=>({cv:_cv,emos:_emos,snd:_snd,live:_live,info:_info}[id]),createElement:()=>el()};
global.window={};global.requestAnimationFrame=cb=>{rafCb=cb};
const script=page.match(/<script>([\s\S]*)<\/script>/)[1];
eval(script);
for(let i=0;i<180;i++){const cb=rafCb;rafCb=null;cb(i*120);frames++}
const checks={
 gate_acc:r1.acc>=0.75,gate_revuelto:r1.revuelto<=0.40,gate_constante:r1.acc>r1.constante&&r1.acc>r1.zero,
 gate_growth:(r1.acc-r1.acc20)>=0.25,gate_stages:r1.stage===4&&r1.stages.join()=='0,1,2,3,4',
 gate_emo:r1.emoOk===4,gate_sealed:r1.sealedSteps>=4000,
 determinism:r1.acc===r2.acc&&r1.revuelto===r2.revuelto,
 core_verbatim:page.includes(coreSrc),no_network:!/(https?:|fetch\(|XMLHttpRequest)/.test(page),
 solo_titulo:(page.match(/<h1>/g)||[]).length===1&&!page.includes('está muerto'),
 frames180:frames===180,info:_info.textContent.includes('Etapa'),
};
const ok=Object.values(checks).every(Boolean);
const results={verdict:ok?'POSITIVO':'NEGATIVO',checks,
 sealedSteps:r1.sealedSteps,acc:r1.acc,acc20:r1.acc20,growth:r1.acc-r1.acc20,
 revuelto:r1.revuelto,zero:r1.zero,constante:r1.constante,stage:r1.stage,stages:r1.stages,
 history:r1.history,emoStats:r1.emoStats,emoOk:r1.emoOk,weights:r1.weights,bytes:r1.bytes,
 pageBytes:Buffer.byteLength(page),frames};
fs.writeFileSync(path.join(here,'results.json'),JSON.stringify(results,null,2));
console.log(JSON.stringify(results,null,1));
if(!ok)process.exit(1);
