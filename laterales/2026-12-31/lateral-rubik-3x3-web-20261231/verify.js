"use strict";
const fs=require("fs"),crypto=require("crypto"),path=require("path");
const here=__dirname;
const C=require(path.join(here,"core-rubik3.js"));
const t0=Date.now();
const out={};
// (b) estructura
out.stickers=C.SLOTS.length;
out.perFace=[0,1,2,3,4,5].map(f=>C.SLOTS.filter(s=>s.face===f).length);
out.permsBijective=C.PERMS.every(p=>new Set(p).size===54);
const s0=C.solvedState();
out.inverseIdentity=C.MOVES.every((m,mi)=>
 C.keyOf(C.applyMove(C.applyMove(s0,mi),C.invMove(mi)))===C.keyOf(s0));
out.fourTurnsIdentity=C.MOVES.every((m,mi)=>{let st=s0;
 for(let i=0;i<4;i++)st=C.applyMove(st,mi);
 return C.keyOf(st)===C.keyOf(s0);});
// mapa BFS (arnes declarado)
const tm=Date.now();const map=C.buildSolvedMap(5);
out.solvedMapSize=map.size;out.mapMs=Date.now()-tm;
// aprendizaje: lotes vividos semillas 1000..1199
const learner=C.makeLearner(10);
const tw=Date.now();
for(let seed=1000;seed<1200;seed++)learner.liveBatch(seed,10);
out.learnMs=Date.now()-tw;out.batches=learner.batches;out.samples=learner.samples;
out.weights=learner.w.map(x=>+x.toFixed(6));out.bias=+learner.bias.toFixed(6);
out.weightDistFromZero=+Math.sqrt(learner.w.reduce((a,x)=>a+x*x,0)).toFixed(4);
// (c) sellado: semillas 9000..9019, mezcla 10, resolver sin la secuencia
let solved=0;const solLens=[];const ts=Date.now();
for(let seed=9000;seed<9020;seed++){
 const sc=C.scramble(seed,10);
 const sol=C.solveRubik(sc.state);
 if(sol&&sol.length<=10&&C.keyOf(C.applySeq(sc.state,sol))===C.keyOf(s0))solved++;
 solLens.push(sol?sol.length:null);}
out.sealedSolved=solved+"/20";out.sealedSolLens=solLens;out.solveMs=Date.now()-ts;
// (d) prediccion distancia en estados sellados intermedios
const rng=C.rrng(42);const shuffled=learner.w.slice();
for(let i=35;i>0;i--){const j=(rng()*(i+1))|0;const t=shuffled[i];shuffled[i]=shuffled[j];shuffled[j]=t;}
const meanW=learner.w.reduce((a,x)=>a+x,0)/36;
const constant=new Array(36).fill(meanW),zero=new Array(36).fill(0);
const errs={learned:0,zero:0,shuffled:0,constant:0};let nStates=0;
for(let seed=9000;seed<9020;seed++){
 const sc=C.scramble(seed,10);let st=s0;
 for(let k=0;k<10;k++){st=C.applyMove(st,sc.seq[k]);const y=k+1;nStates++;
  errs.learned+=Math.abs(C.predict(learner.w,learner.bias,st)-y);
  errs.zero+=Math.abs(C.predict(zero,0,st)-y);
  errs.shuffled+=Math.abs(C.predict(shuffled,learner.bias,st)-y);
  errs.constant+=Math.abs(C.predict(constant,learner.bias,st)-y);}}
out.sealedStates=nStates;
out.mae={};for(const k in errs)out.mae[k]=+(errs[k]/nStates).toFixed(4);
// determinismo: reaprender da los mismos pesos
const l2=C.makeLearner(10);
for(let seed=1000;seed<1200;seed++)l2.liveBatch(seed,10);
out.deterministic=JSON.stringify(l2.w)===JSON.stringify(learner.w)&&l2.bias===learner.bias;
// (e) pagina
const pagePath=path.join(here,"parche/docs/libro/rubik-3d.html");
if(fs.existsSync(pagePath)){
 const page=fs.readFileSync(pagePath,"utf8");
 out.pageBytes=Buffer.byteLength(page);
 const core=fs.readFileSync(path.join(here,"core-rubik3.js"),"utf8");
 out.coreHash=crypto.createHash("sha256").update(core).digest("hex").slice(0,16);
 out.pageContainsCore=page.includes(core);
 out.pageNoNetwork=!/https?:\/\//.test(page.replace(/https:\/\/github\.com[^"']*/g,""));
 out.page3d=/canvas/.test(page)&&/yaw/.test(page)&&/pitch/.test(page);
 out.pageSays3x3=/3x3|3×3/.test(page);
 const scripts=[...page.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
 out.pageScripts=scripts.length;
 out.pageSyntaxOk=scripts.every(s=>{try{new Function(s);return true;}catch(e){return false;}});
}
out.totalMs=Date.now()-t0;
console.log(JSON.stringify(out,null,2));
fs.writeFileSync(path.join(here,"results.json"),JSON.stringify(out,null,2)+"\n");
