// Nucleo forma geometrica 3D: identico en pagina y en node.
// Ley oculta: radio sobre la esfera con pocos armonicos
// (elongacion + estrella de 3 puntas + bultos tetraedricos).
// Aprendiz: 25 rasgos armonicos dados, 25 pesos (100 B float32)
// reescritos por ridge en formula cerrada tras cada lote
// vivido. Sin gradientes, sin maestro: solo experiencias.
"use strict";
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function gauss(rng){let u=0,v=0;while(u===0)u=rng();while(v===0)v=rng();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);}
const NF=25; // 1+3+5+7+9 armonicos reales hasta grado 4
const LAW_HARM=5; // armonicos no constantes de la ley
function features(d){const[x,y,z]=d;return[
  1,
  x,y,z,
  x*y,y*z,z*x,x*x-y*y,2*z*z-x*x-y*y,
  z*(2*z*z-3*x*x-3*y*y),x*(4*z*z-x*x-y*y),y*(4*z*z-x*x-y*y),
  z*(x*x-y*y),x*y*z,x*(x*x-3*y*y),y*(3*x*x-y*y),
  35*z*z*z*z-30*z*z+3,x*z*(7*z*z-3),y*z*(7*z*z-3),
  (x*x-y*y)*(7*z*z-1),x*y*(7*z*z-1),z*x*(x*x-3*y*y),z*y*(3*x*x-y*y),
  x*x*x*x-6*x*x*y*y+y*y*y*y,x*y*(x*x-y*y)];}
// ley: base 1, elongacion, xyz, estrella3, corona4 y bandas
const TRUE_W=[1, 0,0,0, 0,0,0,0,0.14, 0,0,0,0,0.50,0.26,0,
  0,0,0,0.05,0,0,0,0.18,0];
function trueRadius(d){const p=features(d);let r=0;
  for(let i=0;i<NF;i++)r+=p[i]*TRUE_W[i];return r;}
function predict(W,d){const p=features(d);let r=0;
  for(let i=0;i<NF;i++)r+=p[i]*W[i];return r;}
function randDir(rng){let x,y,z,n;do{x=2*rng()-1;y=2*rng()-1;z=2*rng()-1;
  n=x*x+y*y+z*z;}while(n>1||n<1e-6);n=Math.sqrt(n);return[x/n,y/n,z/n];}
function solve(A,B){const n=A.length,M=A.map((r,i)=>r.concat([B[i]]));
  for(let c=0;c<n;c++){let piv=c;
    for(let r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[piv][c]))piv=r;
    const tmp=M[c];M[c]=M[piv];M[piv]=tmp;const d=M[c][c];
    for(let j=c;j<n+1;j++)M[c][j]/=d;
    for(let r=0;r<n;r++){if(r===c)continue;const f=M[r][c];if(f===0)continue;
      for(let j=c;j<n+1;j++)M[r][j]-=f*M[c][j];}}
  return M.map(r=>r[n]);}
function train(nExp,seed){
  if(nExp===0){const W=new Array(NF).fill(0);W[0]=1;return W;}
  const rng=mulberry32(seed),lam=1e-3;
  const A=Array.from({length:NF},()=>new Array(NF).fill(0));
  const B=new Array(NF).fill(0);
  for(let k=0;k<nExp;k++){const d=randDir(rng);
    const y=trueRadius(d)+0.02*gauss(rng),p=features(d);
    for(let i=0;i<NF;i++){for(let j=0;j<NF;j++)A[i][j]+=p[i]*p[j];
      B[i]+=p[i]*y;}}
  for(let i=0;i<NF;i++)A[i][i]+=lam;
  return solve(A,B);}
function metrics(W){
  const rng=mulberry32(777000);let ok=0,se=0,st=0,mean=0;const N=200;
  const ys=[];
  for(let k=0;k<N;k++){const d=randDir(rng);ys.push([d,trueRadius(d)]);
    mean+=ys[k][1];}
  mean/=N;
  for(const[d,y]of ys){const e=predict(W,d)-y;se+=e*e;st+=(y-mean)**2;
    if(Math.abs(e)<=0.05)ok++;}
  const acc=ok/N,r2=1-se/st,rmse=Math.sqrt(se/N);
  // complejidad: armonicos efectivos (sin la constante)
  const mx=Math.max(...W.slice(1).map(Math.abs),1e-12);
  const harm=W.slice(1).filter(w=>Math.abs(w)>0.08*mx).length;
  // relieve: rango de radios sobre una rejilla de direcciones
  let lo=1e9,hi=-1e9;
  for(let i=0;i<60;i++)for(let j=0;j<30;j++){
    const th=i/60*2*Math.PI,ph=(j+0.5)/30*Math.PI;
    const d=[Math.sin(ph)*Math.cos(th),Math.sin(ph)*Math.sin(th),Math.cos(ph)];
    const r=predict(W,d);if(r<lo)lo=r;if(r>hi)hi=r;}
  return{acc,r2,rmse,harm,relief:hi-lo,org:acc};}
function shuffledW(W,seed){const rng=mulberry32(seed),idx=W.map((_,i)=>i);
  for(let i=idx.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));
    [idx[i],idx[j]]=[idx[j],idx[i]];}
  return idx.map(i=>W[i]);}
const STAGES=[0,5,20,40,80,160];
if(typeof module!=="undefined")module.exports=
  {NF,LAW_HARM,TRUE_W,features,trueRadius,predict,train,metrics,
   shuffledW,STAGES,mulberry32,randDir};
