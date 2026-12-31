"use strict";
const fs=require("fs"),crypto=require("crypto"),path=require("path");
const here=__dirname;
const C=require(path.join(here,"../lateral-rubik-3x3-web-20261231/core-rubik3.js"));
const page=fs.readFileSync(path.join(here,"parche/docs/libro/rubik-3d.html"),"utf8");
const core=fs.readFileSync(path.join(here,"../lateral-rubik-3x3-web-20261231/core-rubik3.js"),"utf8");
const out={};
// 1. lienzo y distorsion en el carrusel (aspect-ratio forzado 16/8.6)
const m=page.match(/<canvas id="cv" width="(\d+)" height="(\d+)"/);
out.canvas=[+m[1],+m[2]];
out.canvasRatio=+(m[1]/m[2]).toFixed(6);
out.heroRatio=+(16/8.6).toFixed(6);
out.ratioErrorPct=+(Math.abs(m[1]/m[2]-16/8.6)/(16/8.6)*100).toFixed(4);
out.stretchBefore=+(520*(16/8.6)/640).toFixed(4);
out.stretchAfter=+(m[2]*(16/8.6)/m[1]).toFixed(4);
// constantes de dibujo en la pagina
out.scale=+page.match(/s=(\d+)\/\(1\+r\[2\]\*0\.10\)/)[1];
out.baseHalf=+page.match(/quad\(base,it\.s\.n,([\d.]+),/)[1];
out.stickerHalf=+page.match(/quad\(it\.center,it\.s\.n,([\d.]+),/)[1];
out.pitch=0.64;
out.stickerPctOfPitch=+(2*out.stickerHalf/out.pitch*100).toFixed(2);
out.gap=+(out.pitch-2*out.stickerHalf).toFixed(4);
out.outerMargin=+(0.955-(out.pitch+out.stickerHalf)).toFixed(4);
// 2. encuadre: esquinas del cubo proyectadas, rejilla yaw x pitch
function rot(p,yaw,pitch){const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 const x=p[0]*cy+p[2]*sy,z=-p[0]*sy+p[2]*cy,y=p[1];
 return[x,y*cp-z*sp,y*sp+z*cp];}
function bbox(yaw,pitch){let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
 for(const sx of[-1,1])for(const sy of[-1,1])for(const sz of[-1,1]){
  const r=rot([sx*0.955,sy*0.955,sz*0.955],yaw,pitch);
  const s=out.scale/(1+r[2]*0.10);
  const px=m[1]/2+r[0]*s,py=m[2]/2-r[1]*s;
  x0=Math.min(x0,px);x1=Math.max(x1,px);y0=Math.min(y0,py);y1=Math.max(y1,py);}
 return{w:x1-x0,h:y1-y0,margin:Math.min(x0,m[1]-x1,y0,m[2]-y1)};}
let worstMargin=1e9,worst=null;
for(let yi=0;yi<72;yi++)for(let pi=-26;pi<=26;pi++){
 const b=bbox(yi*Math.PI/36,pi*0.05);
 if(b.margin<worstMargin){worstMargin=b.margin;worst=b;}}
out.worstMarginPx=+worstMargin.toFixed(1);
out.worstBbox=[+worst.w.toFixed(0),+worst.h.toFixed(0)];
const init=bbox(-0.65,0.55);
out.initialBbox=[+init.w.toFixed(0),+init.h.toFixed(0)];
out.initialHeightPct=+(init.h/m[2]*100).toFixed(1);
// cara frontal de frente: pegatina cuadrada proyectada (ancho/alto ~1)
(function(){const c=[0,0,0.955],h=out.stickerHalf;let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
 for(const a of[-1,1])for(const b of[-1,1]){
  const r=rot([c[0]+a*h,c[1]+b*h,c[2]],0,0);
  const s=out.scale/(1+r[2]*0.10);
  x0=Math.min(x0,r[0]*s);x1=Math.max(x1,r[0]*s);
  y0=Math.min(y0,-r[1]*s);y1=Math.max(y1,-r[1]*s);}
 out.frontStickerAspect=+((x1-x0)/(y1-y0)).toFixed(4);})();
// 4. nucleo intacto + sellado repetido
out.pageContainsCore=page.includes(core);
out.coreHash=crypto.createHash("sha256").update(core).digest("hex").slice(0,16);
out.pageBytes=Buffer.byteLength(page);
out.pageNoNetwork=!/https?:\/\//.test(page);
const scripts=[...page.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x=>x[1]);
out.pageSyntaxOk=scripts.every(s=>{try{new Function(s);return true;}catch(e){return false;}});
C.buildSolvedMap(5);
const s0=C.solvedState();let solved=0;
for(let seed=9000;seed<9020;seed++){const sc=C.scramble(seed,10);
 const sol=C.solveRubik(sc.state);
 if(sol&&sol.length<=10&&C.keyOf(C.applySeq(sc.state,sol))===C.keyOf(s0))solved++;}
out.sealedSolved=solved+"/20";
const learner=C.makeLearner(10);
for(let seed=1000;seed<1200;seed++)learner.liveBatch(seed,10);
const rng=C.rrng(42);const shuffled=learner.w.slice();
for(let i=35;i>0;i--){const j=(rng()*(i+1))|0;const t=shuffled[i];shuffled[i]=shuffled[j];shuffled[j]=t;}
const meanW=learner.w.reduce((a,x)=>a+x,0)/36;
const errs={learned:0,zero:0,shuffled:0,constant:0};let n=0;
for(let seed=9000;seed<9020;seed++){const sc=C.scramble(seed,10);let st=s0;
 for(let k=0;k<10;k++){st=C.applyMove(st,sc.seq[k]);n++;
  errs.learned+=Math.abs(C.predict(learner.w,learner.bias,st)-(k+1));
  errs.zero+=Math.abs(C.predict(new Array(36).fill(0),0,st)-(k+1));
  errs.shuffled+=Math.abs(C.predict(shuffled,learner.bias,st)-(k+1));
  errs.constant+=Math.abs(C.predict(new Array(36).fill(meanW),learner.bias,st)-(k+1));}}
out.mae={};for(const k in errs)out.mae[k]=+(errs[k]/n).toFixed(4);
// puerta
out.gate={
 distorsion:out.ratioErrorPct<0.1&&Math.abs(out.stretchAfter-1)<0.001,
 encuadre:out.worstMarginPx>=8&&out.initialHeightPct>=80,
 pegatina:out.stickerPctOfPitch>=87&&out.stickerPctOfPitch<=91&&out.gap<=0.08&&Math.abs(out.outerMargin-out.gap/2)<=0.01,
 nucleo:out.pageContainsCore&&out.pageSyntaxOk&&out.pageNoNetwork,
 sellado:solved===20&&out.mae.learned<out.mae.shuffled&&out.mae.learned<out.mae.constant&&out.mae.learned<out.mae.zero};
out.positive=Object.values(out.gate).every(Boolean);
console.log(JSON.stringify(out,null,2));
fs.writeFileSync(path.join(here,"results.json"),JSON.stringify(out,null,2)+"\n");
if(!out.positive)process.exit(1);
