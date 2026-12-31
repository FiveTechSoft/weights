#!/usr/bin/env python3
"""Genera parche/docs/libro/forma-geometrica-3d.html con el
nucleo core.js incrustado verbatim. Regeneracion byte-identica."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core.js"), encoding="utf-8").read()

TEMPLATE = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forma geométrica que evoluciona 3D — WSPLang</title>
<style>
body{margin:0;background:#0b0e1a;color:#e8ecf8;font-family:system-ui,sans-serif}
.wrap{max-width:980px;margin:0 auto;padding:20px}
h1{font-size:1.6rem;margin:.2em 0}.sub{color:#aab4d4}
.stage{position:relative;border-radius:18px;overflow:hidden;background:radial-gradient(120% 120% at 50% 20%,#1b2242,#0b0e1a)}
canvas{display:block;width:100%;height:520px;touch-action:none;cursor:grab}
.hud{position:absolute;top:14px;left:14px;background:#0d1124cc;border-radius:14px;padding:12px 16px;backdrop-filter:blur(6px)}
.hud b{font-size:1.7rem}.live{position:absolute;top:14px;right:14px;background:#0d1124cc;border-radius:999px;padding:8px 14px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#37e08b;margin-right:7px}
.bar{display:flex;align-items:center;gap:10px;margin:3px 0;font-size:.8rem;color:#aab4d4}
.bar .track{flex:1;height:8px;background:#ffffff1a;border-radius:99px;overflow:hidden}
.bar .fill{height:100%;background:linear-gradient(90deg,#ff7eb6,#7cc7ff);border-radius:99px}
button{background:#232b52;color:#e8ecf8;border:1px solid #3a4678;border-radius:10px;padding:9px 16px;margin:6px 6px 0 0;cursor:pointer}
button:hover{background:#2c3768}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:700px){.grid{grid-template-columns:1fr}canvas{height:400px}}
.metric{font-size:.95rem;color:#cdd6f4}.metric b{color:#fff}
</style></head><body><div class="wrap">
<p class="sub">WSPLang · Tecnología para mejorar la vida de todos</p>
<h1>La forma que evoluciona y gana complejidad</h1>
<p class="sub">Un modelo de IA está vivo si cambia y mejora por su uso en
tiempo real. Esta forma empieza como una esfera lisa, sin organización.
Cada experiencia que vive reescribe sus 25 pesos en fórmula cerrada, sin
gradientes, y la geometría gana estructura: de mancha ruidosa a sólido
organizado que deduce direcciones que nunca ha vivido.</p>
<div class="stage">
<canvas id="cv"></canvas>
<div class="hud">Deducción sellada<br><b id="acc">—</b><br>
<span id="exp">0 experiencias vividas · pesos reescritos</span></div>
<div class="live"><span class="dot"></span>Demo en marcha</div>
</div>
<div>
<button id="bPlay">Pausar</button>
<button id="bStep">Vivir +10 experiencias</button>
<button id="bReset">Renacer (esfera lisa)</button>
<button id="bShuf">Ver pesos revueltos</button>
</div>
<div class="grid">
<div><h3>Complejidad que se organiza</h3>
<p class="metric">Armónicos efectivos: <b id="harm">0</b> (la ley oculta tiene 5)</p>
<p class="metric">Relieve de la forma: <b id="relief">0,00</b></p>
<p class="metric">R² sellado (200 direcciones nunca vividas): <b id="r2">—</b></p>
<p class="metric">Organización: <b id="org">0 %</b></p>
<p class="sub">Al principio muchos armónicos pelean y la forma es ruido.
Aprender no añade pesos: los ordena, apaga los que sobran y deja
exactamente la estructura de la ley. Inteligencia = organización,
no cantidad.</p></div>
<div><h3>Los 25 pesos, reescribiéndose</h3><div id="bars"></div></div>
</div>
<p class="sub">Límite honesto: rasgos armónicos dados (descubre los valores,
no la familia), ley construida en miniatura y experiencias simuladas
declaradas. Mide el mecanismo de organización emergente con deducción
sellada y controles (revuelto y cero deducen ~0 %); no es inteligencia
general. Arrastra para girar la forma.</p>
</div>
<script>
/*__CORE__*/
</script>
<script>
"use strict";
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
let W=train(0,20261231),nExp=0,playing=true,shuffled=false;
let yaw=0.6,pitch=0.45,drag=null;
const barsEl=document.getElementById("bars"),barFills=[];
for(let i=0;i<NF;i++){const d=document.createElement("div");d.className="bar";
  d.innerHTML="<span>peso "+(i+1)+"</span><div class='track'><div class='fill'></div></div><span class='v'></span>";
  barsEl.appendChild(d);barFills.push([d.querySelector(".fill"),d.querySelector(".v")]);}
function fmt(x,d){return x.toFixed(d).replace(".",",");}
function refresh(){
  const m=metrics(W);
  document.getElementById("acc").textContent=fmt(100*m.acc,0)+" %";
  document.getElementById("exp").textContent=nExp+" experiencias vividas · pesos reescritos";
  document.getElementById("harm").textContent=m.harm;
  document.getElementById("relief").textContent=fmt(m.relief,2);
  document.getElementById("r2").textContent=fmt(m.r2,3);
  document.getElementById("org").textContent=fmt(100*m.org,0)+" %";
  const mx=Math.max(...W.map(Math.abs),1e-9);
  W.forEach((w,i)=>{barFills[i][0].style.width=(100*Math.abs(w)/mx)+"%";
    barFills[i][1].textContent=fmt(w,2);});
}
function setExp(n){nExp=Math.max(0,Math.min(160,n));
  W=train(nExp,20261231);if(shuffled)W=shuffledW(W,99);refresh();}
const NLON=56,NLAT=36;
function mesh(){
  const pts=[];
  for(let j=0;j<=NLAT;j++){const ph=j/NLAT*Math.PI;const row=[];
    for(let i=0;i<=NLON;i++){const th=i/NLON*2*Math.PI;
      const d=[Math.sin(ph)*Math.cos(th),Math.sin(ph)*Math.sin(th),Math.cos(ph)];
      const r=Math.max(0.05,predict(W,d));
      row.push([r*d[0],r*d[1],r*d[2]]);}
    pts.push(row);}
  return pts;}
function draw(t){
  const dpr=Math.min(2,window.devicePixelRatio||1);
  const cw=cv.clientWidth,ch=cv.clientHeight;
  if(cv.width!==cw*dpr){cv.width=cw*dpr;cv.height=ch*dpr;}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,cw,ch);
  if(!drag)yaw+=0.004;
  const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const S=Math.min(cw,ch)*0.34,cx=cw/2,cyv=ch/2;
  const P=mesh(),faces=[];
  const proj=p=>{let[x,y,z]=p;
    let X=x*cy-z*sy,Z=x*sy+z*cy,Y=y*cp-Z*sp;Z=y*sp+Z*cp;
    return[cx+X*S,cyv-Y*S,Z];};
  for(let j=0;j<NLAT;j++)for(let i=0;i<NLON;i++){
    const a=P[j][i],b=P[j][i+1],c=P[j+1][i+1],d=P[j+1][i];
    const pa=proj(a),pb=proj(b),pc=proj(c),pd=proj(d);
    const z=(pa[2]+pb[2]+pc[2]+pd[2])/4;
    // normal aproximada para luz
    const u=[b[0]-a[0],b[1]-a[1],b[2]-a[2]],v=[d[0]-a[0],d[1]-a[1],d[2]-a[2]];
    let nx=u[1]*v[2]-u[2]*v[1],ny=u[2]*v[0]-u[0]*v[2],nz=u[0]*v[1]-u[1]*v[0];
    const nn=Math.hypot(nx,ny,nz)||1;nx/=nn;ny/=nn;nz/=nn;
    if(nx*a[0]+ny*a[1]+nz*a[2]<0){nx=-nx;ny=-ny;nz=-nz;}
    const li=0.25+0.75*Math.max(0,nx*-0.4+ny*0.75+nz*0.55);
    const rad=Math.hypot(a[0],a[1],a[2]);
    faces.push({z,pa,pb,pc,pd,li,rad});}
  faces.sort((f,g)=>f.z-g.z);
  for(const f of faces){
    const hue=315-90*Math.min(1,Math.max(0,(f.rad-0.55)/0.95));
    ctx.fillStyle="hsl("+hue+",80%,"+(18+42*f.li)+"%)";
    ctx.beginPath();ctx.moveTo(f.pa[0],f.pa[1]);ctx.lineTo(f.pb[0],f.pb[1]);
    ctx.lineTo(f.pc[0],f.pc[1]);ctx.lineTo(f.pd[0],f.pd[1]);ctx.closePath();
    ctx.fill();ctx.strokeStyle="rgba(10,12,30,0.25)";ctx.stroke();}
}
let lastStep=0,holdUntil=0;
function loop(t){
  if(playing&&t>holdUntil&&t-lastStep>450){lastStep=t;
    if(nExp>=160){setExp(0);}
    else{setExp(nExp+5);if(nExp>=160)holdUntil=t+3500;}}
  draw(t);requestAnimationFrame(loop);}
document.getElementById("bPlay").onclick=e=>{playing=!playing;
  e.target.textContent=playing?"Pausar":"Seguir viviendo";};
document.getElementById("bStep").onclick=()=>setExp(nExp+10);
document.getElementById("bReset").onclick=()=>{shuffled=false;setExp(0);};
document.getElementById("bShuf").onclick=e=>{shuffled=!shuffled;
  e.target.textContent=shuffled?"Ver pesos vivos":"Ver pesos revueltos";
  setExp(nExp);};
cv.addEventListener("pointerdown",e=>{drag=[e.clientX,e.clientY];});
window.addEventListener("pointerup",()=>drag=null);
window.addEventListener("pointermove",e=>{if(!drag)return;
  yaw+=(e.clientX-drag[0])*0.01;pitch+=(e.clientY-drag[1])*0.01;
  pitch=Math.max(-1.4,Math.min(1.4,pitch));drag=[e.clientX,e.clientY];});
setExp(0);requestAnimationFrame(loop);
</script></body></html>
"""

page = TEMPLATE.replace("/*__CORE__*/", core.rstrip("\n"))
out = os.path.join(HERE, "parche/docs/libro/forma-geometrica-3d.html")
open(out, "w", encoding="utf-8").write(page)
print("pagina", len(page.encode()), "bytes ->", out)
