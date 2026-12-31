#!/usr/bin/env python3
"""Genera parche/docs/libro/go-64-3d.html incrustando el nucleo
core-go64.js entre marcadores. Determinista, sin red."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core-go64.js"), encoding="utf-8").read()

PAGE = """<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Go 64×64 3D — WSP-Lang</title>
<style>
:root{--bg:#080a18;--card:#141830;--card2:#1a1f42;--ink:#f4f5ff;--mut:#b7bce0;--line:#2a3060;--pink:#ff7eb6;--cyan:#7ee0ff;--vio:#8b7bff}
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif;background:radial-gradient(900px 500px at 15% 0%,#ff7eb62b,transparent 60%),radial-gradient(900px 500px at 90% 10%,#7ee0ff24,transparent 60%),var(--bg);color:var(--ink);line-height:1.55}
main{max-width:1180px;margin:auto;padding:2rem 1.25rem 4rem}
.eyebrow{display:inline-block;border:1px solid var(--line);background:var(--card);border-radius:999px;padding:.35rem .9rem;font-weight:700;color:var(--cyan);font-size:.88rem}
h1{font-size:clamp(2rem,5vw,3.4rem);letter-spacing:-.03em;line-height:1.05;margin:1rem 0 .5rem}
h1 .grad{background:linear-gradient(92deg,var(--pink),var(--vio) 55%,var(--cyan));-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{color:var(--mut);font-size:1.12rem;max-width:46rem}
.stage{background:linear-gradient(160deg,var(--card2),var(--card));border:1px solid var(--line);border-radius:24px;box-shadow:0 24px 60px #0009;padding:1.1rem;margin-top:1.6rem}
canvas{width:100%;height:auto;display:block;border-radius:16px;background:#0a0d22;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.controls{display:flex;gap:.7rem;flex-wrap:wrap;margin-top:1rem;align-items:center}
button{background:linear-gradient(92deg,var(--pink),var(--vio));color:#fff;border:0;border-radius:999px;padding:.7rem 1.3rem;font-weight:800;cursor:pointer;font-size:.98rem}
button.ghost{background:var(--card2);color:var(--ink);border:1px solid var(--line)}
.stats{display:flex;gap:1.4rem;flex-wrap:wrap;color:var(--mut);font-variant-numeric:tabular-nums;font-weight:700}
.stats b{color:var(--ink)}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1.2rem;margin-top:1.2rem}
.panel{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:1.3rem}
.panel h2{margin:.1rem 0 .8rem;font-size:1.15rem}
.wbar{display:grid;grid-template-columns:118px 1fr 58px;gap:.6rem;align-items:center;font-size:.86rem;color:var(--mut);font-variant-numeric:tabular-nums;margin:.45rem 0}
.track{height:11px;background:#ffffff14;border-radius:99px;overflow:hidden;position:relative}
.fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--pink),var(--cyan));transition:width .6s ease}
.note{color:var(--mut);font-size:.95rem}.note b{color:var(--ink)}
.slogan{font-weight:800;color:var(--cyan);margin-top:1.6rem}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
</style></head><body><main>
<span class="eyebrow">● Juego en vivo · modelo dinámico WSP-Lang</span>
<h1>Go en un tablero gigante <span class="grad">64×64</span></h1>
<p class="lead">4096 intersecciones —mucho más que el 19×19 clásico— y el modelo juega solo en 3D, capturando de verdad por libertades. Tras cada episodio reescribe sus 6 pesos delante de ti: no es una IA estática, está vivo y aprende de su interacción, sin entrenamiento costoso.</p>
<div class="stage">
<canvas id="cv" width="1080" height="700" aria-label="Tablero de Go 64 por 64 en 3D, jugando solo"></canvas>
<div class="controls">
<button id="play">⏸ Pausa</button>
<button id="next" class="ghost">Nuevo episodio</button>
<button id="reset" class="ghost">Reiniciar pesos</button>
<span class="stats"><span>Episodio <b id="ep">1</b></span><span>Jugada <b id="ply">0</b>/900</span><span>Piedras <b id="stones">0</b></span><span>Capturas <b id="caps">0</b></span><span>Marcador <b id="score">0</b></span></span>
</div></div>
<div class="grid">
<section class="panel"><h2>Pesos vivos (6 pesos · 24 bytes)</h2><div id="wbars"></div>
<p class="note">Se reescriben por mínimos cuadrados cerrados tras cada episodio, desde las jugadas vividas. Arrastra el tablero para girar la cámara 3D (yaw/pitch).</p></section>
<section class="panel"><h2>Qué es verdad aquí</h2>
<p class="note"><b>Exacto:</b> tablero 64×64, captura por libertades, suicidio prohibido y ko simple. <b>Declarado:</b> episodio de 900 jugadas (un 64×64 completo serían ~3000) y arnés de candidatos —mira cerca de las piedras más una muestra—, porque evaluar las 4096 casillas por jugada atascaría el navegador. La ley es real; el arnés solo limita dónde mira. Fuerza de patio: aprende a jugar, no es un profesional de Go.</p></section>
</div>
<p class="slogan">Tecnología para mejorar la vida de todos</p>
</main>
<script>
// CORE-BEGIN
__CORE__
// CORE-END
const NAMES=["captura","libertades","contacto rival","contacto propio","centro","no-borde"];
let learner=makeGoLearner(),seed=1000,ep=null,playing=true;
let yaw=0.6,pitch=0.92,zoom=1;
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
function sprite(dark){const c=document.createElement("canvas");c.width=c.height=48;
 const g=c.getContext("2d"),gr=g.createRadialGradient(17,15,3,24,24,23);
 if(dark){gr.addColorStop(0,"#8a90b8");gr.addColorStop(.45,"#2a2e4a");gr.addColorStop(1,"#07081a");}
 else{gr.addColorStop(0,"#ffffff");gr.addColorStop(.55,"#e8eaf6");gr.addColorStop(1,"#9aa0c4");}
 g.fillStyle=gr;g.beginPath();g.arc(24,24,22,0,7);g.fill();return c;}
const SPR={1:sprite(true),"-1":sprite(false)};
function project(u,v,z){const s=7.6*zoom;
 const x1=u*Math.cos(yaw)-v*Math.sin(yaw),y1=u*Math.sin(yaw)+v*Math.cos(yaw);
 return[cv.width/2+x1*s,cv.height/2+40+(y1*Math.cos(pitch)-z*Math.sin(pitch))*s,
  y1*Math.sin(pitch)+z];}
function draw(){ctx.clearRect(0,0,cv.width,cv.height);
 const H=GN/2+1.6,corners=[[-H,-H],[H,-H],[H,H],[-H,H]];
 const top=corners.map(([u,v])=>project(u,v,0));
 const bot=corners.map(([u,v])=>project(u,v,-2.2));
 for(let i=0;i<4;i++){const a=top[i],b=top[(i+1)%4],c=bot[(i+1)%4],d=bot[i];
  ctx.fillStyle=i%2?"#5a3d22":"#6e4a28";ctx.beginPath();
  ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1]);ctx.lineTo(d[0],d[1]);
  ctx.closePath();ctx.fill();}
 const grad=ctx.createLinearGradient(0,60,0,cv.height);
 grad.addColorStop(0,"#e9c07a");grad.addColorStop(1,"#c99347");
 ctx.fillStyle=grad;ctx.beginPath();
 top.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));
 ctx.closePath();ctx.fill();
 ctx.strokeStyle="#7a5526aa";ctx.lineWidth=1;ctx.beginPath();
 for(let i=0;i<GN;i++){const a=project(i-31.5,-31.5,0),b=project(i-31.5,31.5,0);
  ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);
  const c=project(-31.5,i-31.5,0),d=project(31.5,i-31.5,0);
  ctx.moveTo(c[0],c[1]);ctx.lineTo(d[0],d[1]);}
 ctx.stroke();
 ctx.fillStyle="#5a3d22";
 for(const r of[15.5,31.5,47.5])for(const f of[15.5,31.5,47.5]){
  const p=project(f-31.5,r-31.5,0);ctx.beginPath();ctx.arc(p[0],p[1],2.6,0,7);ctx.fill();}
 if(!ep)return;
 const stones=[];
 for(let s=0;s<GN*GN;s++){const v=ep.board[s];if(!v)continue;
  const p=project(s%GN-31.5,((s/GN)|0)-31.5,0.55);
  stones.push({p,v,s});}
 stones.sort((a,b)=>a.p[2]-b.p[2]);
 const rad=4.1*zoom*(0.72+0.28*Math.cos(pitch));
 for(const st of stones){
  ctx.fillStyle="#00000038";ctx.beginPath();
  ctx.ellipse(st.p[0]+rad*.35,st.p[1]+rad*.55,rad*.95,rad*.42,0,0,7);ctx.fill();
  ctx.drawImage(SPR[st.v],st.p[0]-rad,st.p[1]-rad,rad*2,rad*2);
  if(st.s===ep.last){ctx.strokeStyle="#ff7eb6";ctx.lineWidth=2;
   ctx.beginPath();ctx.arc(st.p[0],st.p[1],rad+2.2,0,7);ctx.stroke();}}}
function bars(){const w=learner.w,mx=Math.max(.12,...w.map(Math.abs));
 document.getElementById("wbars").innerHTML=NAMES.map((n,i)=>
  `<div class="wbar"><span>${n}</span><span class="track"><span class="fill" style="display:block;width:${Math.abs(w[i])/mx*100}%"></span></span><span>${w[i].toFixed(3).replace(".",",")}</span></div>`).join("");}
function stats(){if(!ep)return;
 document.getElementById("ply").textContent=ep.ply;
 document.getElementById("stones").textContent=ep.stones;
 document.getElementById("caps").textContent=ep.captures;
 document.getElementById("score").textContent=ep.score;
 document.getElementById("ep").textContent=learner.games+1;}
function newEpisode(){ep=makeGoEpisode(learner.w,seed++);stats();draw();}
function frame(){if(playing&&ep){for(let i=0;i<4;i++){
   if(!ep.step()){learner.learn({res:ep.res,chosen:ep.chosen});
    bars();newEpisode();break;}}
  stats();draw();}
 requestAnimationFrame(frame);}
document.getElementById("play").onclick=e=>{playing=!playing;
 e.target.textContent=playing?"⏸ Pausa":"▶ Reproducir";};
document.getElementById("next").onclick=()=>newEpisode();
document.getElementById("reset").onclick=()=>{learner=makeGoLearner();
 seed=1000;bars();newEpisode();};
let drag=null;
cv.addEventListener("pointerdown",e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointermove",e=>{if(!drag)return;
 yaw+=(e.clientX-drag[0])*.008;
 pitch=Math.min(1.35,Math.max(.35,pitch+(e.clientY-drag[1])*.006));
 drag=[e.clientX,e.clientY];draw();});
cv.addEventListener("pointerup",()=>drag=null);
cv.addEventListener("wheel",e=>{e.preventDefault();
 zoom=Math.min(1.7,Math.max(.6,zoom*(e.deltaY<0?1.08:.93)));draw();},{passive:false});
bars();newEpisode();requestAnimationFrame(frame);
</script></body></html>
"""

out = PAGE.replace("__CORE__", core.rstrip("\n"))
path = os.path.join(HERE, "parche", "docs", "libro", "go-64-3d.html")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w", encoding="utf-8") as f:
    f.write(out)
print(path, len(out.encode("utf-8")))
