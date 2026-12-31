// Nucleo geometria viva: identico en pagina, node y espejo Python.
// Ley oculta: armonicos h en {1,5,9} (todo h = 1 mod 4, simetria
// rotacional orden 4). Aprendiz: 24 rasgos armonicos, 48 pesos,
// ridge en formula cerrada tras cada lote vivido. Sin gradientes.
"use strict";
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function gauss(rng){let u=0,v=0;while(u===0)u=rng();while(v===0)v=rng();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);}
const TRUE_H=[[1,1.0,0.0],[5,0.45,0.7],[9,0.18,-0.4]];
function truePoint(t){let x=0,y=0;for(const[h,a,f]of TRUE_H){x+=a*Math.cos(h*t+f);y+=a*Math.sin(h*t+f);}return[x,y];}
const NF=24;
function features(t){const p=[];for(let h=1;h<=12;h++){p.push(Math.cos(h*t));p.push(Math.sin(h*t));}return p;}
function predict(W,t){const p=features(t);let x=0,y=0;for(let i=0;i<NF;i++){x+=p[i]*W[i][0];y+=p[i]*W[i][1];}return[x,y];}
function solve(A,B){ // gauss con pivote parcial, A n x n, B n x 2
  const n=A.length,M=A.map((r,i)=>r.concat(B[i]));
  for(let c=0;c<n;c++){let piv=c;for(let r=c+1;r<n;r++)if(Math.abs(M[r][c])>Math.abs(M[piv][c]))piv=r;
    const tmp=M[c];M[c]=M[piv];M[piv]=tmp;const d=M[c][c];
    for(let j=c;j<n+2;j++)M[c][j]/=d;
    for(let r=0;r<n;r++){if(r===c)continue;const f=M[r][c];if(f===0)continue;
      for(let j=c;j<n+2;j++)M[r][j]-=f*M[c][j];}}
  return M.map(r=>[r[n],r[n+1]]);}
function train(nExp,seed){
  const rng=mulberry32(seed),lam=1e-3;
  const A=Array.from({length:NF},()=>new Array(NF).fill(0));
  const B=Array.from({length:NF},()=>[0,0]);
  for(let k=0;k<nExp;k++){const t=rng()*2*Math.PI,tp=truePoint(t);
    const y=[tp[0]+0.01*gauss(rng),tp[1]+0.01*gauss(rng)],p=features(t);
    for(let i=0;i<NF;i++){for(let j=0;j<NF;j++)A[i][j]+=p[i]*p[j];
      B[i][0]+=p[i]*y[0];B[i][1]+=p[i]*y[1];}}
  for(let i=0;i<NF;i++)A[i][i]+=lam;
  return solve(A,B);}
function metrics(W){
  const rng=mulberry32(777000);let ok=0,se=0;const N=200;
  for(let k=0;k<N;k++){const t=rng()*2*Math.PI,tp=truePoint(t),pp=predict(W,t);
    const e=Math.hypot(pp[0]-tp[0],pp[1]-tp[1]);se+=e*e;if(e<=0.05)ok++;}
  const acc=ok/N,rmse=Math.sqrt(se/N);
  // simetria rotacional orden 4
  let sse=0,rms=0;for(let k=0;k<N;k++){const t=k/N*2*Math.PI;
    const a=predict(W,t),b=predict(W,t+Math.PI/2);
    sse+=(b[0]+a[1])**2+(b[1]-a[0])**2;rms+=a[0]*a[0]+a[1]*a[1];}
  rms=Math.sqrt(rms/N);
  const sym=rms<1e-9?0:Math.max(0,1-Math.sqrt(sse/N)/rms);
  // relaciones: cuerdas estrella paso 5 entre 24 nodos, longitudes iguales
  const nodes=[];for(let k=0;k<24;k++)nodes.push(predict(W,k/24*2*Math.PI));
  const lens=[];for(let k=0;k<24;k++){const a=nodes[k],b=nodes[(k+5)%24];
    lens.push(Math.hypot(a[0]-b[0],a[1]-b[1]));}
  const sorted=[...lens].sort((x,y)=>x-y),med=sorted[12];
  // relacion de simetria: longitudes se repiten con periodo 6 nodos
  const rel=med<1e-9?0:lens.filter((l,k)=>Math.abs(l-lens[(k+6)%24])<=0.02*med).length/24;
  // complejidad: armonicos con energia > 1% y longitud de arco
  const energies=[];let tot=0;
  for(let h=0;h<12;h++){let e=0;for(const r of[2*h,2*h+1])e+=W[r][0]**2+W[r][1]**2;
    energies.push(e);tot+=e;}
  const harm=tot<1e-12?0:energies.filter(e=>e>0.01*tot).length;
  let arc=0,prev=predict(W,0);
  for(let k=1;k<=360;k++){const p=predict(W,k/360*2*Math.PI);
    arc+=Math.hypot(p[0]-prev[0],p[1]-prev[1]);prev=p;}
  return{acc,rmse,sym,rel,harm,arc,org:acc*sym*rel};}
function shuffledW(W,seed){const rng=mulberry32(seed),idx=W.map((_,i)=>i);
  for(let i=idx.length-1;i>0;i--){const j=Math.floor(rng()*(i+1));
    [idx[i],idx[j]]=[idx[j],idx[i]];}
  return idx.map(i=>W[i].slice());}
function zeroW(){return Array.from({length:NF},()=>[0,0]);}
function trueW(){const W=zeroW();
  // a*[cos(ht+f),sin(ht+f)] = cos(ht)*[a cos f, a sin f] + sin(ht)*[-a sin f, a cos f]
  for(const[h,a,f]of TRUE_H){W[2*(h-1)]=[a*Math.cos(f),a*Math.sin(f)];
    W[2*(h-1)+1]=[-a*Math.sin(f),a*Math.cos(f)];}
  return W;}
if(typeof module!=="undefined")module.exports={mulberry32,truePoint,features,predict,train,metrics,shuffledW,zeroW,trueW,NF};
