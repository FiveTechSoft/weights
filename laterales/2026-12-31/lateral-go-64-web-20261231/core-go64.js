"use strict";
// Go 64x64 self-play: 4096 intersecciones, captura real por
// libertades, suicidio prohibido, ko simple, voraz con 6 pesos,
// reescritura ridge tras cada episodio de 900 jugadas.
// Arnes declarado: candidatos = vacias a distancia <=2 de una
// piedra + muestra determinista de vacias (tope 420); la ley y
// la legalidad son exactas, el arnes solo limita donde mira.
const GN=64,GPLIES=900,GCAP=420;
function grng(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
const GSTAMP=new Int32Array(GN*GN);let gmark=0;
function ggroup(b,start,cap){const col=b[start];gmark++;const mark=gmark;
 const stack=[start],cells=[];let libs=0;GSTAMP[start]=mark;
 while(stack.length){const s=stack.pop();cells.push(s);
  const r=(s/GN)|0,f=s%GN;
  if(r>0){const t=s-GN;if(b[t]===0){if(GSTAMP[t]!==mark){GSTAMP[t]=mark;libs++;}}else if(b[t]===col&&GSTAMP[t]!==mark){GSTAMP[t]=mark;stack.push(t);}}
  if(r<GN-1){const t=s+GN;if(b[t]===0){if(GSTAMP[t]!==mark){GSTAMP[t]=mark;libs++;}}else if(b[t]===col&&GSTAMP[t]!==mark){GSTAMP[t]=mark;stack.push(t);}}
  if(f>0){const t=s-1;if(b[t]===0){if(GSTAMP[t]!==mark){GSTAMP[t]=mark;libs++;}}else if(b[t]===col&&GSTAMP[t]!==mark){GSTAMP[t]=mark;stack.push(t);}}
  if(f<GN-1){const t=s+1;if(b[t]===0){if(GSTAMP[t]!==mark){GSTAMP[t]=mark;libs++;}}else if(b[t]===col&&GSTAMP[t]!==mark){GSTAMP[t]=mark;stack.push(t);}}
  if(libs>cap)return{cells,libs};}
 return{cells,libs};}
function ghash(b){let h=2166136261;for(let i=0;i<b.length;i++){h^=b[i]+1;h=Math.imul(h,16777619);}return h>>>0;}
// Prueba en sitio y deshace: devuelve null si ilegal.
function gtry(b,sq,col,prevHash){if(b[sq]!==0)return null;
 b[sq]=col;const r=(sq/GN)|0,f=sq%GN;let captured=[];
 const seenNb=[];
 const nb=[];if(r>0)nb.push(sq-GN);if(r<GN-1)nb.push(sq+GN);
 if(f>0)nb.push(sq-1);if(f<GN-1)nb.push(sq+1);
 for(const t of nb){if(b[t]===-col&&!seenNb.includes(t)){
  const g=ggroup(b,t,1);
  if(g.libs===0){captured=captured.concat(g.cells);
   for(const c of g.cells)seenNb.push(c);}}}
 for(const c of captured)b[c]=0;
 const own=ggroup(b,sq,4);
 let ok=own.libs>0;
 if(ok&&captured.length&&ghash(b)===prevHash)ok=false;
 const out=ok?{captured:captured.length,cells:captured,ownLibs:own.libs}:null;
 for(const c of captured)b[c]=-col;
 b[sq]=0;return out;}
function gfeatures(b,sq,col,res){const r=(sq/GN)|0,f=sq%GN;
 let adjOwn=0,adjFoe=0;
 if(r>0){if(b[sq-GN]===col)adjOwn++;else if(b[sq-GN]===-col)adjFoe++;}
 if(r<GN-1){if(b[sq+GN]===col)adjOwn++;else if(b[sq+GN]===-col)adjFoe++;}
 if(f>0){if(b[sq-1]===col)adjOwn++;else if(b[sq-1]===-col)adjFoe++;}
 if(f<GN-1){if(b[sq+1]===col)adjOwn++;else if(b[sq+1]===-col)adjFoe++;}
 const edge=(r===0||f===0||r===GN-1||f===GN-1)?1:0;
 const center=1-(Math.abs(r-31.5)+Math.abs(f-31.5))/63;
 return[Math.min(res.captured,8)/2,Math.min(res.ownLibs,4)/4,
  adjFoe/4,adjOwn/4,center,edge?0:1];}
function gcandidates(b,rng,stones){gmark++;const mark=gmark;const out=[];
 if(stones<4){for(let i=0;i<160;i++){const r=12+((rng()*40)|0),
   f=12+((rng()*40)|0),sq=r*GN+f;
   if(b[sq]===0&&GSTAMP[sq]!==mark){GSTAMP[sq]=mark;out.push(sq);}}
  return out;}
 for(let s=0;s<GN*GN;s++){if(b[s]===0)continue;
  const r=(s/GN)|0,f=s%GN;
  for(let dr=-2;dr<=2;dr++){const rr=r+dr;if(rr<0||rr>=GN)continue;
   for(let df=-2;df<=2;df++){const ff=f+df;if(ff<0||ff>=GN)continue;
    const t=rr*GN+ff;
    if(b[t]===0&&GSTAMP[t]!==mark){GSTAMP[t]=mark;out.push(t);}}}}
 for(let i=0;i<40;i++){const sq=(rng()*GN*GN)|0;
  if(b[sq]===0&&GSTAMP[sq]!==mark){GSTAMP[sq]=mark;out.push(sq);}}
 if(out.length>GCAP){for(let i=out.length-1;i>0;i--){
   const j=(rng()*(i+1))|0;[out[i],out[j]]=[out[j],out[i]];}
  out.length=GCAP;}
 return out;}
function gscore(b){let s=0;for(const v of b)s+=v;return s;}
function makeGoEpisode(w,seed){const rng=grng(seed);
 const b=new Array(GN*GN).fill(0);
 let prevHash=ghash(b),ply=0,passes=0,illegal=0,captures=0,stones=0;
 const chosen={1:[],"-1":[]};let last=-1,done=false;
 return{board:b,chosen,
  get ply(){return ply;},get captures(){return captures;},
  get stones(){return stones;},get illegal(){return illegal;},
  get last(){return last;},get done(){return done;},
  get score(){return gscore(b);},
  get res(){const s=gscore(b);return s>0?1:s<0?-1:0;},
  step(){if(done)return false;
   if(ply>=GPLIES||passes>=2){done=true;return false;}
   const col=ply%2===0?1:-1;let best=null;
   for(const sq of gcandidates(b,rng,stones)){
    const res=gtry(b,sq,col,prevHash);if(!res)continue;
    const feat=gfeatures(b,sq,col,res);
    const score=feat.reduce((a,x,i)=>a+w[i]*x,0)+rng()*1.0;
    if(!best||score>best.score)best={sq,res,feat,score};}
   ply++;
   if(!best){passes++;last=-1;return true;}
   if(b[best.sq]!==0)illegal++;
   prevHash=ghash(b);b[best.sq]=col;stones++;
   for(const c of best.res.cells){b[c]=0;stones--;}
   captures+=best.res.captured;passes=0;last=best.sq;
   chosen[col].push(best.feat);return true;}};}
function gplay(w,seed){const ep=makeGoEpisode(w,seed);
 while(ep.step()){}
 return{res:ep.res,chosen:ep.chosen,illegal:ep.illegal,
  score:ep.score,plies:ep.ply,captures:ep.captures,
  stones:ep.stones};}
function gridge(A,c,lam){const n=c.length,M=A.map((row,i)=>row.concat([c[i]]));
 for(let i=0;i<n;i++)M[i][i]+=lam;
 for(let col=0;col<n;col++){let piv=col;
  for(let r=col+1;r<n;r++)if(Math.abs(M[r][col])>Math.abs(M[piv][col]))piv=r;
  [M[col],M[piv]]=[M[piv],M[col]];
  for(let r=0;r<n;r++){if(r===col)continue;const f=M[r][col]/M[col][col];
   for(let k=col;k<=n;k++)M[r][k]-=f*M[col][k];}}
 return M.map((row,i)=>row[n]/row[i]);}
function makeGoLearner(){const A=Array.from({length:6},()=>new Array(6).fill(0));
 const c=new Array(6).fill(0);let games=0;
 return{w:new Array(6).fill(0),get games(){return games;},
  learn(g){games++;
   for(const col of[1,-1])for(const x of g.chosen[col]){
    const y=g.res*col;for(let i=0;i<6;i++){c[i]+=x[i]*y;
     for(let j=0;j<6;j++)A[i][j]+=x[i]*x[j];}}
   this.w=gridge(A,c,120);return this.w;}};}
if(typeof module!=="undefined")module.exports={GN,GPLIES,gplay,makeGoEpisode,makeGoLearner,grng};
