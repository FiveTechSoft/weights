"use strict";
/* Rubik 3x3: modelo por cubies (posicion+normal), 54 pegatinas,
   giros U D L R F B y primos, pesos 36 (color x cara) aprendidos
   por regresion cerrada de lotes vividos (sin gradientes) que
   predicen distancia a resuelto. La resolucion exacta
   bidireccional es arnes de busqueda declarado: no usa la
   secuencia de mezcla. Todo propio, sin red. */
function rrng(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
/* caras: U D R L F B */
const FACES=[[0,1,0,"#ffffff","U"],[0,-1,0,"#ffd500","D"],[1,0,0,"#c41e3a","R"],[-1,0,0,"#ff8c00","L"],[0,0,1,"#009b48","F"],[0,0,-1,"#0051ba","B"]];
const SLOTS=[];
for(let f=0;f<6;f++){const n=FACES[f];
 for(let x=-1;x<=1;x++)for(let y=-1;y<=1;y++)for(let z=-1;z<=1;z++){
  if(!x&&!y&&!z)continue;
  const p=[x,y,z];
  if((n[0]&&p[0]!==n[0])||(n[1]&&p[1]!==n[1])||(n[2]&&p[2]!==n[2]))continue;
  SLOTS.push({p:p,n:[n[0],n[1],n[2]],face:f});}}
const SLOTIDX=new Map(SLOTS.map((s,i)=>[s.p.join(",")+"|"+s.n.join(","),i]));
function rotVec(v,axis,dir){const x=v[0],y=v[1],z=v[2];
 if(axis===0)return dir>0?[x,-z,y]:[x,z,-y];
 if(axis===1)return dir>0?[z,y,-x]:[-z,y,x];
 return dir>0?[-y,x,z]:[y,-x,z];}
/* giro horario mirando la cara: U/R/F dir=-1, D/L/B dir=+1 en
   la convencion de rotVec; el primo invierte. */
const MOVES=[];
for(let f=0;f<6;f++){const n=FACES[f];
 const axis=n[0]?0:(n[1]?1:2), layer=n[axis];
 const cw=(f===0||f===2||f===4)?-1:1;
 MOVES.push({name:n[4],face:f,axis:axis,layer:layer,dir:cw});
 MOVES.push({name:n[4]+"'",face:f,axis:axis,layer:layer,dir:-cw});}
const PERMS=MOVES.map(function(m){const dest=new Uint8Array(54);
 for(let i=0;i<54;i++){const s=SLOTS[i];
  if(s.p[m.axis]!==m.layer){dest[i]=i;continue;}
  const p=rotVec(s.p,m.axis,m.dir),n=rotVec(s.n,m.axis,m.dir);
  dest[i]=SLOTIDX.get(p.join(",")+"|"+n.join(","));}
 return dest;});
function solvedState(){return SLOTS.map(s=>s.face);}
function applyMove(state,mi){const perm=PERMS[mi],out=new Array(54);
 for(let i=0;i<54;i++)out[perm[i]]=state[i];
 return out;}
function applySeq(state,seq){let st=state;for(const mi of seq)st=applyMove(st,mi);return st;}
function keyOf(state){return state.join("");}
function scramble(seed,n){const rng=rrng(seed);let st=solvedState();const seq=[];let lastFace=-1;
 for(let i=0;i<n;i++){let mi;do{mi=(rng()*12)|0;}while(MOVES[mi].face===lastFace);
  lastFace=MOVES[mi].face;seq.push(mi);st=applyMove(st,mi);}
 return{state:st,seq:seq};}
function invMove(mi){return mi%2===0?mi+1:mi-1;}
/* Mapa BFS desde resuelto hasta profundidad 5 (sin repetir cara:
   la inversa de una mezcla sin cara repetida tampoco la repite). */
let SOLVED_MAP=null;
function buildSolvedMap(depth){depth=depth||5;
 const map=new Map();const s0=solvedState();
 map.set(keyOf(s0),"");
 let frontier=[{st:s0,path:"",lastFace:-1}];
 for(let d=0;d<depth;d++){const next=[];
  for(const node of frontier)for(let mi=0;mi<12;mi++){
   if(MOVES[mi].face===node.lastFace)continue;
   const st=applyMove(node.st,mi),k=keyOf(st);
   if(!map.has(k)){const path=node.path+String.fromCharCode(65+mi);
    map.set(k,path);next.push({st:st,path:path,lastFace:MOVES[mi].face});}}
  frontier=next;}
 return map;}
function solveRubik(state){if(!SOLVED_MAP)SOLVED_MAP=buildSolvedMap(5);
 let frontier=[{st:state,path:[],lastFace:-1}];
 const seen=new Set([keyOf(state)]);
 for(let d=0;d<=5;d++){const next=[];
  for(const node of frontier){
   const hit=SOLVED_MAP.get(keyOf(node.st));
   if(hit!==undefined){
    const tail=[];for(let i=hit.length-1;i>=0;i--)tail.push(invMove(hit.charCodeAt(i)-65));
    return node.path.concat(tail);}}
  for(const node of frontier)for(let mi=0;mi<12;mi++){
   if(MOVES[mi].face===node.lastFace)continue;
   const st=applyMove(node.st,mi),k=keyOf(st);
   if(!seen.has(k)){seen.add(k);
    next.push({st:st,path:node.path.concat([mi]),lastFace:MOVES[mi].face});}}
  frontier=next;}
 return null;}
/* Rasgos: matriz color x cara de pegatinas fuera de su cara (36). */
function features(state){const x=new Array(36).fill(0);
 for(let i=0;i<54;i++){const f=SLOTS[i].face,c=state[i];
  if(c!==f)x[c*6+f]++;}
 return x;}
function predict(w,bias,state){const x=features(state);let s=bias;
 for(let i=0;i<36;i++)s+=w[i]*x[i];
 return Math.max(0,s);}
/* Aprendiz: acumula lotes vividos (estados de mezclas con su
   distancia vivida) y reescribe los 36 pesos por regresion
   ridge cerrada. Sin gradientes, sin entrenamiento costoso. */
function makeLearner(lambda){lambda=lambda||10;
 const samples=[];
 return{w:new Array(36).fill(0),bias:0,batches:0,
  get samples(){return samples.length;},
  liveBatch(seed,nMoves,doRefit){this.batches++;
   const sc=scramble(seed,nMoves);let st=solvedState();
   for(let k=0;k<sc.seq.length;k++){st=applyMove(st,sc.seq[k]);
     samples.push({x:features(st),y:k+1});}
   if(doRefit!==false)this.refit();return this.w;},
  refit(){const N=37;
   const A=[];for(let i=0;i<N;i++)A.push(new Array(N+1).fill(0));
   for(const s of samples){const v=s.x.concat([1]);
    for(let i=0;i<N;i++){if(!v[i])continue;
     for(let j=0;j<N;j++)A[i][j]+=v[i]*v[j];
     A[i][N]+=v[i]*s.y;}}
   for(let i=0;i<36;i++)A[i][i]+=lambda;
   for(let col=0;col<N;col++){let piv=col;
    for(let r=col+1;r<N;r++)if(Math.abs(A[r][col])>Math.abs(A[piv][col]))piv=r;
    const tmp=A[col];A[col]=A[piv];A[piv]=tmp;
    const d=A[col][col]||1e-12;
    for(let r=0;r<N;r++){if(r===col)continue;const f=A[r][col]/d;
     if(!f)continue;
     for(let c=col;c<=N;c++)A[r][c]-=f*A[col][c];}}
   this.w=[];for(let i=0;i<36;i++)this.w.push(A[i][N]/(A[i][i]||1e-12));
   this.bias=A[36][N]/(A[36][36]||1e-12);
   return this.w;},
  predict(state){return predict(this.w,this.bias,state);}};}
if(typeof module!=="undefined")module.exports={FACES,SLOTS,MOVES,PERMS,solvedState,applyMove,applySeq,keyOf,scramble,solveRubik,buildSolvedMap,features,predict,makeLearner,rrng,invMove};
