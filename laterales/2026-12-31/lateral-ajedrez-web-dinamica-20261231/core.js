
"use strict";
// Nucleo puro (sin DOM): mismo motor que examples/chess_selfplay.py
const P=1,N=2,B=3,R=4,Q=5,K=6;
const VAL={1:1,2:3,3:3,4:5,5:9,6:0};
const CENTER=new Set([27,28,35,36]);
const KNIGHT=[[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]];
const KINGD=[];for(let dr=-1;dr<=1;dr++)for(let df=-1;df<=1;df++)if(dr||df)KINGD.push([dr,df]);
const ROOKD=[[1,0],[-1,0],[0,1],[0,-1]],BISHOPD=[[1,1],[1,-1],[-1,1],[-1,-1]];
let ILLEGAL=0;
function mulberry32(seed){let a=seed>>>0;return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function startBoard(){const b=new Array(64).fill(0);const back=[R,N,B,Q,K,B,N,R];
 for(let f=0;f<8;f++){b[f]=back[f];b[8+f]=P;b[48+f]=-P;b[56+f]=-back[f];}return b;}
function attacked(b,sq,byWhite){const r=(sq/8)|0,f=sq%8,s=byWhite?1:-1;
 const pr=byWhite?r-1:r+1;
 if(pr>=0&&pr<8)for(const df of[-1,1]){const pf=f+df;
  if(pf>=0&&pf<8&&b[pr*8+pf]===s*P)return true;}
 for(const[dr,df]of KNIGHT){const rr=r+dr,ff=f+df;
  if(rr>=0&&rr<8&&ff>=0&&ff<8&&b[rr*8+ff]===s*N)return true;}
 for(const[dr,df]of KINGD){const rr=r+dr,ff=f+df;
  if(rr>=0&&rr<8&&ff>=0&&ff<8&&b[rr*8+ff]===s*K)return true;}
 for(const[dirs,types]of[[ROOKD,[R,Q]],[BISHOPD,[B,Q]]])
  for(const[dr,df]of dirs){let rr=r+dr,ff=f+df;
   while(rr>=0&&rr<8&&ff>=0&&ff<8){const v=b[rr*8+ff];
    if(v){if(v*s>0&&types.includes(Math.abs(v)))return true;break;}
    rr+=dr;ff+=df;}}
 return false;}
function pseudo(b,white){const s=white?1:-1,moves=[];
 for(let sq=0;sq<64;sq++){const v=b[sq];if(v*s<=0)continue;
  const r=(sq/8)|0,f=sq%8,t=Math.abs(v);
  if(t===P){const d=white?1:-1,home=white?1:6,last=white?7:0;
   const one=(r+d)*8+f;
   if(r+d>=0&&r+d<8&&b[one]===0){moves.push([sq,one,r+d===last]);
    const two=(r+2*d)*8+f;
    if(r===home&&b[two]===0)moves.push([sq,two,false]);}
   for(const df of[-1,1]){const ff=f+df;
    if(ff>=0&&ff<8&&r+d>=0&&r+d<8){const to=(r+d)*8+ff;
     if(b[to]*s<0&&Math.abs(b[to])!==K)moves.push([sq,to,r+d===last]);}}}
  else if(t===N||t===K){for(const[dr,df]of(t===N?KNIGHT:KINGD)){
    const rr=r+dr,ff=f+df;
    if(rr>=0&&rr<8&&ff>=0&&ff<8){const to=rr*8+ff;
     if(b[to]*s<=0&&Math.abs(b[to])!==K)moves.push([sq,to,false]);}}}
  else{const dirs=t===R?ROOKD:t===B?BISHOPD:ROOKD.concat(BISHOPD);
   for(const[dr,df]of dirs){let rr=r+dr,ff=f+df;
    while(rr>=0&&rr<8&&ff>=0&&ff<8){const to=rr*8+ff;
     if(b[to]===0)moves.push([sq,to,false]);
     else{if(b[to]*s<0&&Math.abs(b[to])!==K)moves.push([sq,to,false]);break;}
     rr+=dr;ff+=df;}}}}
 return moves;}
function applyMove(b,m){const v=b[m[0]];b[m[0]]=0;
 b[m[1]]=m[2]?(v>0?Q:-Q):v;return v;}
function legal(b,white){const out=[],s=white?1:-1;
 for(const m of pseudo(b,white)){const saved=b[m[1]],v=applyMove(b,m);
  if(!attacked(b,b.indexOf(s*K),!white))out.push(m);
  b[m[0]]=v;b[m[1]]=saved;}
 return out;}
function features(b){const feat=new Array(8).fill(0);
 for(let sq=0;sq<64;sq++){const v=b[sq];if(!v)continue;
  const s=v>0?1:-1,t=Math.abs(v),r=(sq/8)|0;
  if(t!==K)feat[t-1]+=s;
  if(t===P)feat[5]+=s*((v>0?r:7-r)/20);
  if(CENTER.has(sq))feat[6]+=s;}
 feat[7]=(attacked(b,b.indexOf(-K),true)?1:0)
        -(attacked(b,b.indexOf(K),false)?1:0);
 return feat;}
function material(b){let m=0;for(const v of b)if(v)m+=v>0?VAL[Math.abs(v)]:-VAL[Math.abs(v)];return m;}
function choose(b,white,moves,policy,rng,eps){
 if(policy.kind==="random")return moves[(rng()*moves.length)|0];
 if(policy.kind==="const")return moves[0];
 if(eps&&rng()<eps)return moves[(rng()*moves.length)|0];
 const w=policy.w,s=white?1:-1;let best=null,bestSc=-1e18;
 const order=moves.slice();
 for(let i=order.length-1;i>0;i--){const j=(rng()*(i+1))|0;[order[i],order[j]]=[order[j],order[i]];}
 for(const m of order){const saved=b[m[1]],v=applyMove(b,m);
  const opp=legal(b,!white);let sc;
  if(!opp.length)sc=attacked(b,b.indexOf(-s*K),white)?1e9:0;
  else{const feat=features(b);sc=s*feat.reduce((a,fi,i)=>a+w[i]*fi,0);}
  b[m[0]]=v;b[m[1]]=saved;
  if(sc>bestSc){bestSc=sc;best=m;}}
 return best;}
function play(pw,pb,rng,eps,record,onPly){
 const b=startBoard();let white=true;const positions=[],uci=[];
 for(let ply=0;ply<80;ply++){
  const moves=legal(b,white);
  if(!moves.length){const s=white?1:-1;
   return{res:attacked(b,b.indexOf(s*K),!white)?(white?-1:1):0,
          why:"mate_o_ahogado",positions,uci};}
  const nonking=b.filter(v=>v&&Math.abs(v)!==K).map(v=>Math.abs(v));
  if(!nonking.length||(nonking.length===1&&[N,B].includes(nonking[0])))
   return{res:0,why:"material_insuficiente",positions,uci};
  if(record&&ply%2===0)positions.push(features(b));
  const m=ply<4?moves[(rng()*moves.length)|0]
   :choose(b,white,moves,white?pw:pb,rng,eps);
  if(!moves.some(x=>x[0]===m[0]&&x[1]===m[1]))ILLEGAL++;
  uci.push("abcdefgh"[m[0]%8]+(((m[0]/8)|0)+1)+"abcdefgh"[m[1]%8]+(((m[1]/8)|0)+1));
  applyMove(b,m);white=!white;
  if(onPly)onPly(b.slice(),uci[uci.length-1]);}
 const mat=material(b);
 return{res:mat>=2?1:mat<=-2?-1:0,why:"tope_material",positions,uci};}
// Aprendiz: acumula XTX/XTy de sus partidas y reescribe pesos
// tras cada partida (ridge cerrado, lambda=10, sin gradientes).
function makeLearner(){
 const A=Array.from({length:8},()=>new Array(8).fill(0));
 const c=new Array(8).fill(0);let games=0,positions=0;
 return{w:new Array(8).fill(0),
  get games(){return games;},get positions(){return positions;},
  learnFrom(pos,res){games++;positions+=pos.length;
   for(const x of pos)for(let i=0;i<8;i++){c[i]+=x[i]*res;
    for(let j=0;j<8;j++)A[i][j]+=x[i]*x[j];}
   this.w=solveRidge(A,c,10);return this.w;}};}
function solveRidge(Ain,cin,lam){
 const n=8,M=Ain.map((row,i)=>row.concat([cin[i]]));
 for(let i=0;i<n;i++)M[i][i]+=lam;
 for(let col=0;col<n;col++){let piv=col;
  for(let r=col+1;r<n;r++)if(Math.abs(M[r][col])>Math.abs(M[piv][col]))piv=r;
  [M[col],M[piv]]=[M[piv],M[col]];
  for(let r=0;r<n;r++){if(r===col)continue;
   const f=M[r][col]/M[col][col];
   for(let k=col;k<=n;k++)M[r][k]-=f*M[col][k];}}
 return M.map((row,i)=>row[n]/row[i]);}
function selfPlayGame(learner,rng,onPly){
 const pol={kind:"weights",w:learner.w};
 const g=play(pol,pol,rng,0.15,true,onPly);
 learner.learnFrom(g.positions,g.res);return g;}
function matchScore(pa,pb,n,seed0){let score=0;
 for(let i=0;i<n;i++){const rng=mulberry32(seed0+i),aw=i%2===0;
  const g=play(aw?pa:pb,aw?pb:pa,rng,0,false,null);
  const ar=aw?g.res:-g.res;score+=ar>0?1:ar===0?0.5:0;}
 return 100*score/n;}
if(typeof module!=="undefined")module.exports={makeLearner,selfPlayGame,
 matchScore,mulberry32,play,legal,startBoard,features,
 get illegal(){return ILLEGAL;}};
