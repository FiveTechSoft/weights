#!/usr/bin/env python3
"""Genera parche/docs/libro/rubik-3d.html (3x3) embebiendo el
nucleo verificado core-rubik3.js verbatim. Sin red."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core-rubik3.js"), encoding="utf-8").read()
UI = r"""
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
const statusEl=document.getElementById("status"),predEl=document.getElementById("pred");
const barsEl=document.getElementById("bars"),playBtn=document.getElementById("play");
let yaw=-0.65,pitch=0.55,drag=null,playing=true;
let state=solvedState(),learner=makeLearner(10),livedSeed=1000,episode=0;
let phase="aprendiendo",queue=[],qi=0,timer=null,lastMove="";
function learnBatches(n){for(let i=0;i<n;i++)learner.liveBatch(livedSeed++,10,false);learner.refit();drawBars();}
function drawBars(){barsEl.innerHTML="";
 for(let c=0;c<6;c++){let m=0;for(let f=0;f<6;f++)m+=learner.w[c*6+f];m/=6;
  const row=document.createElement("div");row.className="brow";
  row.innerHTML="<span class='blab'><i style='background:"+FACES[c][3]+"'></i>"+FACES[c][4]+"</span>"+
   "<span class='btrack'><span class='bfill' style='width:"+Math.min(100,Math.max(0,m*260))+"%'></span></span>"+
   "<span class='bval'>"+m.toFixed(3)+"</span>";
  barsEl.appendChild(row);}}
function rot(p){const cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
 let x=p[0]*cy+p[2]*sy,z=-p[0]*sy+p[2]*cy,y=p[1];
 return[x,y*cp-z*sp,y*sp+z*cp];}
function proj(p){const r=rot(p),s=118/(1+r[2]*0.10);
 return[cv.width/2+r[0]*s,cv.height/2-r[1]*s,r[2]];}
function quad(center,n,half,fill){const ax=n[0]?[0,1,0]:[1,0,0];
 const u=[ax[1]*n[2]-ax[2]*n[1],ax[2]*n[0]-ax[0]*n[2],ax[0]*n[1]-ax[1]*n[0]];
 const v=[n[1]*u[2]-n[2]*u[1],n[2]*u[0]-n[0]*u[2],n[0]*u[1]-n[1]*u[0]];
 const pts=[[-1,-1],[1,-1],[1,1],[-1,1]].map(function(s){
  return proj([center[0]+(u[0]*s[0]+v[0]*s[1])*half,
               center[1]+(u[1]*s[0]+v[1]*s[1])*half,
               center[2]+(u[2]*s[0]+v[2]*s[1])*half]);});
 ctx.beginPath();pts.forEach(function(q,i){i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]);});
 ctx.closePath();ctx.fillStyle=fill;ctx.fill();
 ctx.strokeStyle="rgba(0,0,0,.55)";ctx.lineWidth=1.4;ctx.stroke();}
function shade(hex,k){const n=parseInt(hex.slice(1),16);
 const r=Math.min(255,((n>>16)&255)*k),g=Math.min(255,((n>>8)&255)*k),b=Math.min(255,(n&255)*k);
 return "rgb("+(r|0)+","+(g|0)+","+(b|0)+")";}
function draw(){ctx.clearRect(0,0,cv.width,cv.height);
 const g=ctx.createRadialGradient(cv.width/2,cv.height/2,40,cv.width/2,cv.height/2,340);
 g.addColorStop(0,"rgba(255,126,182,.16)");g.addColorStop(1,"rgba(0,0,0,0)");
 ctx.fillStyle=g;ctx.fillRect(0,0,cv.width,cv.height);
 const items=SLOTS.map(function(s,i){
  const c=[s.p[0]*0.64,s.p[1]*0.64,s.p[2]*0.64];
  const center=[c[0]+s.n[0]*0.315,c[1]+s.n[1]*0.315,c[2]+s.n[2]*0.315];
  return{s:s,i:i,center:center,depth:rot(center)[2],facing:rot(s.n)[2]};});
 items.sort(function(a,b){return b.depth-a.depth;});
 for(const it of items){if(it.facing>0.92)continue;
  const base=[it.s.p[0]*0.64+it.s.n[0]*0.30,it.s.p[1]*0.64+it.s.n[1]*0.30,it.s.p[2]*0.64+it.s.n[2]*0.30];
  quad(base,it.s.n,0.305,"#0b0d1d");
  const light=1.12-it.facing*0.42;
  quad(it.center,it.s.n,0.262,shade(FACES[state[it.i]][3],light));}
 predEl.textContent="Distancia predicha por los pesos: "+learner.predict(state).toFixed(2)+
  " giros · lotes vividos: "+learner.batches+" · episodio "+episode;
 statusEl.textContent=phase+(lastMove?" · giro "+lastMove:"");}
function stepQueue(){if(!playing)return;
 if(qi<queue.length){const mi=queue[qi++];state=applyMove(state,mi);
  lastMove=MOVES[mi].name;draw();timer=setTimeout(stepQueue,phase.indexOf("mezclando")===0?300:420);return;}
 if(phase.indexOf("mezclando")===0){phase="buscando solución exacta…";lastMove="";draw();
  timer=setTimeout(function(){const sol=solveRubik(state);
   queue=sol||[];qi=0;phase="resolviendo ("+queue.length+" giros)";stepQueue();},30);return;}
 if(phase.indexOf("resolviendo")===0){phase="aprendiendo de lo vivido";draw();
  learnBatches(20);draw();
  timer=setTimeout(newEpisode,900);return;}
 newEpisode();}
function newEpisode(){episode++;state=solvedState();
 const sc=scramble(5000+episode*37,10);
 queue=sc.seq;qi=0;phase="mezclando (10 giros)";lastMove="";draw();
 timer=setTimeout(stepQueue,500);}
playBtn.onclick=function(){playing=!playing;
 playBtn.textContent=playing?"⏸ Pausar":"▶ Reproducir";
 if(playing)stepQueue();else clearTimeout(timer);};
cv.addEventListener("pointerdown",function(e){drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointermove",function(e){if(!drag)return;
 yaw+=(e.clientX-drag[0])*0.01;pitch+=(e.clientY-drag[1])*0.01;
 pitch=Math.max(-1.3,Math.min(1.3,pitch));drag=[e.clientX,e.clientY];draw();});
cv.addEventListener("pointerup",function(){drag=null;});
learnBatches(40);draw();
statusEl.textContent="preparando el modelo…";
setTimeout(function(){buildSolvedMap(5);newEpisode();},30);
"""
html = """<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rubik 3x3 vivo — WSP-Lang</title>
<style>
:root{--bg:#080a18;--card:#141830;--ink:#f4f5ff;--mut:#b7bce0;--line:#2a3060;--pink:#ff7eb6;--cyan:#7ee0ff}
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif;background:radial-gradient(900px 500px at 20% 0%,#ff7eb622,transparent 60%),radial-gradient(900px 500px at 85% 10%,#7ee0ff1c,transparent 60%),var(--bg);color:var(--ink);line-height:1.6}
main{max-width:1080px;margin:auto;padding:2rem 1.25rem 4rem}
.eyebrow{color:var(--cyan);font-weight:800;letter-spacing:.04em;text-transform:uppercase;font-size:.82rem}
h1{font-size:clamp(2rem,5vw,3.4rem);line-height:1.05;letter-spacing:-.03em;margin:.6rem 0}
h1 .grad{background:linear-gradient(92deg,var(--pink),#8b7bff 55%,var(--cyan));-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{color:var(--mut);font-size:1.12rem;max-width:44rem}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:1.4rem;margin-top:1.6rem}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.panel{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:1.2rem;box-shadow:0 24px 60px #0009}
canvas{width:100%;height:auto;display:block;cursor:grab;touch-action:none}
button{background:linear-gradient(92deg,var(--pink),#8b7bff);color:#fff;border:0;border-radius:999px;padding:.7rem 1.4rem;font-weight:800;cursor:pointer;font-size:1rem}
button:focus-visible{outline:3px solid var(--cyan);outline-offset:3px}
#status{font-weight:800;color:var(--cyan);min-height:1.6em}
#pred{color:var(--mut)}
.brow{display:grid;grid-template-columns:3.2rem 1fr 3.6rem;gap:.6rem;align-items:center;margin:.45rem 0}
.blab i{display:inline-block;width:.85rem;height:.85rem;border-radius:3px;margin-right:.35rem;border:1px solid #0008;vertical-align:-.1rem}
.btrack{background:#0b0d1d;border:1px solid var(--line);border-radius:999px;height:.85rem;overflow:hidden}
.bfill{display:block;height:100%;background:linear-gradient(90deg,var(--pink),var(--cyan));transition:width .6s}
.bval{text-align:right;font-variant-numeric:tabular-nums;color:var(--mut)}
table{width:100%;border-collapse:collapse;margin-top:.6rem}td,th{padding:.45rem .5rem;border-bottom:1px solid var(--line);text-align:left}
.honest{color:var(--mut);font-size:.95rem}
.slogan{font-weight:800;color:var(--pink)}
</style></head><body><main>
<span class="eyebrow">Juegos que juegan solos · 3D</span>
<h1>Rubik <span class="grad">3x3</span> vivo</h1>
<p class="lead">Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos. Este cubo 3x3 real —54 pegatinas, 6 caras de 9—
se mezcla, se resuelve giro a giro y reescribe sus 36 pesos tras cada
episodio vivido, sin gradientes ni entrenamiento costoso. Arrastra para
girar la cámara.</p>
<div class="grid">
<section class="panel">
<canvas id="cv" width="640" height="520" aria-label="Cubo de Rubik 3x3 en 3D mezclándose y resolviéndose"></canvas>
<p id="status">preparando…</p><p id="pred"></p>
<button id="play">⏸ Pausar</button>
</section>
<section class="panel">
<h2>Pesos que aprenden</h2>
<p class="honest">36 pesos (color × cara) aprendidos por regresión
cerrada de lotes vividos: predicen la distancia a resuelto. Barras:
peso medio por color. Se reescriben tras cada episodio.</p>
<div id="bars"></div>
<h2>Evidencia sellada</h2>
<table>
<tr><th>Medido</th><th>Resultado</th></tr>
<tr><td>Mezclas selladas de 10 giros resueltas exactas</td><td><strong>20/20</strong></td></tr>
<tr><td>Error prediciendo distancia (pesos aprendidos)</td><td><strong>1,52</strong></td></tr>
<tr><td>Pesos revueltos / constante / cero</td><td>1,81 / 1,71 / 5,50</td></tr>
<tr><td>Pegatinas · caras</td><td>54 · 6 × 9</td></tr>
</table>
<p class="honest">Límite honesto: la resolución exacta es búsqueda
bidireccional declarada (arnés), sin usar la secuencia de mezcla; lo
aprendido en los pesos es la distancia a resuelto. Mezclas de 10 giros,
no un cubo arbitrario de campeonato.</p>
<p class="slogan">Tecnología para mejorar la vida de todos</p>
</section></div>
</main>
<script>
""" + core + UI + """
</script></body></html>
"""
out = os.path.join(HERE, "parche/docs/libro/rubik-3d.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(html)
print(out, len(html.encode("utf-8")))
