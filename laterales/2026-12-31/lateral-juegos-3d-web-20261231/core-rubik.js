"use strict";
// Rubik 2x2: modelo por cubies 3D (posicion+normal), giros
// U/R/F y primos, resolucion bidireccional en el modelo,
// pesos de heuristica reescritos por lote vivido.
function rrng(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
const FACES=[[0,1,0,"#ffffff"],[0,-1,0,"#ffd500"],[1,0,0,"#c41e3a"],[-1,0,0,"#ff8c00"],[0,0,1,"#009b48"],[0,0,-1,"#0051ba"]];
function solvedStickers(){const out=[];
 for(const x of[-1,1])for(const y of[-1,1])for(const z of[-1,1])
  for(const[dx,dy,dz,col]of FACES){
   if((dx&&dx!==x)||(dy&&dy!==y)||(dz&&dz!==z))continue;
   out.push({p:[x,y,z],n:[dx,dy,dz],c:col});}
 return out;}
const SLOT=solvedStickers().map(s=>s.p.join(",")+"|"+s.n.join(","));
const SLOTIDX=new Map(SLOT.map((k,i)=>[k,i]));
function rotVec(v,axis,dir){const[x,y,z]=v;
 if(axis===0)return[x,dir>0?-z:z,dir>0?y:-y];
 if(axis===1)return[dir>0?z:-z,y,dir>0?-x:x];
 return[dir>0?-y:y,dir>0?x:-x,z];}
const MOVES=[["U",1,1,1],["U'",1,1,-1],["R",0,1,1],["R'",0,1,-1],["F",2,1,1],["F'",2,1,-1]];
function applyMoveSt(stickers,move){const[,axis,layer,dir]=move;
 return stickers.map(s=>s.p[axis]!==layer?s:
  {p:rotVec(s.p,axis,dir),n:rotVec(s.n,axis,dir),c:s.c});}
function keyOf(stickers){const arr=new Array(24);
 for(const s of stickers)arr[SLOTIDX.get(s.p.join(",")+"|"+s.n.join(","))]=s.c;
 return arr.join(" ");}
function scramble(seed,n){const rng=rrng(seed);let st=solvedStickers();const seq=[];
 let lastAxis=-1;
 for(let i=0;i<n;i++){let m;do{m=MOVES[(rng()*6)|0];}while(m[1]===lastAxis);
  lastAxis=m[1];seq.push(m[0]);st=applyMoveSt(st,m);}
 return{stickers:st,seq};}
function bfsMap(depth){let frontier=[{st:solvedStickers(),path:[]}];
 const map=new Map([[keyOf(frontier[0].st),[]]]);
 for(let d=0;d<depth;d++){const next=[];
  for(const node of frontier)for(const m of MOVES){
   const st=applyMoveSt(node.st,m),k=keyOf(st);
   if(!map.has(k)){const path=node.path.concat([m[0]]);
    map.set(k,path);next.push({st,path});}}
  frontier=next;}
 return map;}
let SOLVED_MAP=null;
function solveRubik(stickers){if(!SOLVED_MAP)SOLVED_MAP=bfsMap(4);
 const inv={"U":"U'","U'":"U","R":"R'","R'":"R","F":"F'","F'":"F"};
 let frontier=[{st:stickers,path:[]}];const seen=new Set([keyOf(stickers)]);
 for(let d=0;d<=4;d++){const next=[];
  for(const node of frontier){const hit=SOLVED_MAP.get(keyOf(node.st));
   if(hit)return node.path.concat(hit.slice().reverse().map(x=>inv[x]));}
  for(const node of frontier)for(const m of MOVES){
   const st=applyMoveSt(node.st,m),k=keyOf(st);
   if(!seen.has(k)){seen.add(k);next.push({st,path:node.path.concat([m[0]])});}}
  frontier=next;}
 return null;}
function applySeq(stickers,seq){let st=stickers;
 for(const name of seq)st=applyMoveSt(st,MOVES.find(m=>m[0]===name));
 return st;}
// Pesos: heuristica por color en su cara, reescritos por lote
// de giros vividos (conteo cerrado, sin gradientes).
function makeRubikLearner(){let batches=0;
 return{w:[0,0,0,0,0,0],get batches(){return batches;},
  learn(stickers){batches++;const counts=[0,0,0,0,0,0];
   for(const s of stickers){const fi=FACES.findIndex(f=>f[3]===s.c);
    if(s.n[0]===FACES[fi][0]&&s.n[1]===FACES[fi][1]&&s.n[2]===FACES[fi][2])counts[fi]++;}
   this.w=this.w.map((x,i)=>x+(counts[i]/4-x)*0.35);return this.w;}};}
if(typeof module!=="undefined")module.exports={MOVES,solvedStickers,scramble,solveRubik,applySeq,applyMoveSt,keyOf,makeRubikLearner,FACES};
