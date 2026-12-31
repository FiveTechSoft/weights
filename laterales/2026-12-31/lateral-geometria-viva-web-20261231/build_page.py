#!/usr/bin/env python3
"""Genera parche/docs/libro/geometria-viva.html incrustando core.js
verbatim (el mismo nucleo verificado en node). Sin red."""
import os

here = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(here, "core.js"), encoding="utf-8").read()

page = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Geometria viva — WSP-Lang</title>
<style>
:root{color-scheme:light dark;--bg:#0d1020;--card:#171b31;--ink:#eef0ff;
--mut:#a7add6;--acc:#ff7eb6;--acc2:#7ee0ff;--line:#2a3054}
@media(prefers-color-scheme:light){:root{--bg:#f4f5fb;--card:#fff;
--ink:#191c33;--mut:#555b85;--line:#d8dbf0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font-family:system-ui,Segoe UI,Roboto,sans-serif;line-height:1.5}
main{max-width:980px;margin:0 auto;padding:20px}
h1{font-size:1.7rem;margin:.2em 0}.sub{color:var(--mut)}
.grid{display:grid;grid-template-columns:1fr 300px;gap:16px}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);
border-radius:14px;padding:16px}
canvas{width:100%;height:auto;display:block;cursor:crosshair}
button{background:var(--acc);color:#20101a;border:0;border-radius:9px;
padding:9px 14px;font-weight:700;cursor:pointer;margin:2px}
button.sec{background:transparent;color:var(--ink);
border:1px solid var(--line)}
input[type=range]{width:100%}
.metric{display:flex;justify-content:space-between;border-bottom:1px solid var(--line);padding:5px 0}
.metric b{color:var(--acc2)}
#weights{display:grid;grid-template-columns:repeat(12,1fr);gap:3px;margin-top:8px}
.wbar{height:44px;background:var(--line);border-radius:3px;position:relative;overflow:hidden}
.wbar i{position:absolute;left:0;right:0;background:var(--acc)}
small{color:var(--mut)}
</style></head><body><main>
<h1>Geometria viva</h1>
<p class="sub">Una figura que se vuelve compleja y organizada conforme
sus 48 pesos aprenden de lo que vive. Sin gradientes ni maestro:
tras cada lote, los pesos se reescriben con una formula cerrada
(ridge). Haz clic en el lienzo para darle una experiencia en ese
angulo, o pulsa «Vivir».</p>
<div class="grid">
<div class="card">
<canvas id="cv" width="640" height="640" aria-label="Figura geometrica aprendida"></canvas>
<label>Experiencias vividas: <b id="nlab">0</b></label>
<input id="slider" type="range" min="0" max="6" step="1" value="0">
<div>
<button id="live">Vivir +10</button>
<button id="play" class="sec">Reproducir</button>
<button id="reset" class="sec">Reiniciar</button>
<label><input type="checkbox" id="ghost"> ver la ley oculta</label>
</div>
<small>La estructura (24 nodos, cuerdas estrella, dos anillos
escalados) siempre se dibuja: lo que cambia con los pesos es si
cristaliza organizada o es un garabato.</small>
</div>
<div class="card">
<h2>Organizacion medida</h2>
<div class="metric"><span>Indice de organizacion</span><b id="m-org">0</b></div>
<div class="metric"><span>Deduccion sellada</span><b id="m-acc">0%</b></div>
<div class="metric"><span>Simetria orden 4</span><b id="m-sym">0</b></div>
<div class="metric"><span>Relaciones de cuerdas</span><b id="m-rel">0</b></div>
<div class="metric"><span>Armonicos vivos</span><b id="m-harm">0</b></div>
<div class="metric"><span>Longitud de arco</span><b id="m-arc">0</b></div>
<h2>Los 48 pesos</h2>
<div id="weights"></div>
<small>Cada barra es un peso. Al aprender, casi todos se apagan y
solo quedan vivos los armonicos de la ley: la inteligencia es
organizacion, no cantidad de pesos.</small>
</div></div>
<p class="sub">Limite honesto: los rasgos armonicos estan dados; el
modelo descubre los valores, no la familia. Ley construida en
miniatura, no inteligencia general.</p>
</main>
<script>
/*__CORE__*/
</script>
<script>
"use strict";
const GENS=[0,5,10,20,40,80,160];
let data=[],rng=mulberry32(424242),W=zeroW(),playing=null;
function addExp(t){const tp=truePoint(t);
  data.push([t,tp[0]+0.01*gauss(rng),tp[1]+0.01*gauss(rng)]);}
function retrain(){if(!data.length){W=zeroW();return;}
  const A=Array.from({length:NF},()=>new Array(NF).fill(0));
  const B=Array.from({length:NF},()=>[0,0]);
  for(const[t,x,y]of data){const p=features(t);
    for(let i=0;i<NF;i++){for(let j=0;j<NF;j++)A[i][j]+=p[i]*p[j];
      B[i][0]+=p[i]*x;B[i][1]+=p[i]*y;}}
  for(let i=0;i<NF;i++)A[i][i]+=1e-3;
  W=solve(A,B);}
function setN(n){data=[];rng=mulberry32(424242);
  for(let k=0;k<n;k++)addExp(rng()*2*Math.PI);
  retrain();draw();}
function draw(){const cv=document.getElementById("cv"),c=cv.getContext("2d");
  const S=cv.width/2,sc=S/1.75;c.clearRect(0,0,cv.width,cv.height);
  const X=p=>[S+p[0]*sc,S-p[1]*sc];
  if(document.getElementById("ghost").checked){
    c.strokeStyle="rgba(126,224,255,.45)";c.lineWidth=1.5;c.beginPath();
    for(let k=0;k<=360;k++){const p=X(truePoint(k/360*2*Math.PI));
      k?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]);}c.stroke();}
  for(const ring of[1,Math.SQRT1_2,0.5]){
    c.strokeStyle=ring===1?"#ff7eb6":"rgba(255,126,182,.35)";
    c.lineWidth=ring===1?2.4:1.2;c.beginPath();
    for(let k=0;k<=360;k++){const q=predict(W,k/360*2*Math.PI);
      const p=X([q[0]*ring,q[1]*ring]);
      k?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]);}c.stroke();}
  const nodes=[];for(let k=0;k<24;k++)nodes.push(predict(W,k/24*2*Math.PI));
  c.strokeStyle="rgba(126,224,255,.55)";c.lineWidth=1;
  for(let k=0;k<24;k++){const a=X(nodes[k]),b=X(nodes[(k+5)%24]);
    c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);c.stroke();}
  c.fillStyle="#7ee0ff";
  for(const nd of nodes){const p=X(nd);c.beginPath();
    c.arc(p[0],p[1],3,0,7);c.fill();}
  c.fillStyle="rgba(255,255,255,.8)";
  for(const[t,x,y]of data){const p=X([x,y]);c.fillRect(p[0]-1.5,p[1]-1.5,3,3);}
  const m=metrics(W);
  document.getElementById("nlab").textContent=data.length;
  document.getElementById("m-org").textContent=m.org.toFixed(3);
  document.getElementById("m-acc").textContent=(100*m.acc).toFixed(0)+"%";
  document.getElementById("m-sym").textContent=m.sym.toFixed(3);
  document.getElementById("m-rel").textContent=m.rel.toFixed(3);
  document.getElementById("m-harm").textContent=m.harm;
  document.getElementById("m-arc").textContent=m.arc.toFixed(2);
  const flat=W.flat(),mx=Math.max(1e-9,...flat.map(Math.abs));
  document.getElementById("weights").innerHTML=flat.map(v=>{
    const h=Math.abs(v)/mx*50,top=v>=0?50-h:50;
    return `<div class="wbar" title="${v.toFixed(3)}"><i style="top:${top}%;height:${h}%"></i></div>`;}).join("");}
const slider=document.getElementById("slider");
slider.addEventListener("input",()=>setN(GENS[+slider.value]));
document.getElementById("live").onclick=()=>{
  for(let k=0;k<10;k++)addExp(rng()*2*Math.PI);retrain();draw();};
document.getElementById("reset").onclick=()=>{slider.value=0;setN(0);};
document.getElementById("ghost").onchange=draw;
document.getElementById("play").onclick=e=>{
  if(playing){clearInterval(playing);playing=null;e.target.textContent="Reproducir";return;}
  e.target.textContent="Pausa";let i=+slider.value;
  playing=setInterval(()=>{i=(i+1)%GENS.length;slider.value=i;setN(GENS[i]);},900);};
document.getElementById("cv").addEventListener("click",e=>{
  const r=e.target.getBoundingClientRect();
  const x=(e.clientX-r.left)/r.width*2-1,y=1-(e.clientY-r.top)/r.height*2;
  addExp(Math.atan2(y,x));retrain();draw();});
setN(0);
</script></body></html>
"""

out = page.replace("/*__CORE__*/", core)
dest = os.path.join(here, "parche", "docs", "libro", "geometria-viva.html")
with open(dest, "w", encoding="utf-8") as f:
    f.write(out)
print(dest, len(out.encode("utf-8")), "bytes")
