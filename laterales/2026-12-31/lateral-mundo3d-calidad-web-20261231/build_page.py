#!/usr/bin/env python3
"""Genera parche/docs/libro/mundo3d-calidad.html (byte-identico)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core.js"), encoding="utf-8").read()
core = core.split('if(typeof module')[0].rstrip() + "\n"

HTML = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mundo 3D vivo · WSP-Lang</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}
body{margin:0;font-family:system-ui,Segoe UI,Roboto,sans-serif;background:#0b1020;color:#eef2ff}
header{padding:18px 22px 6px}h1{margin:0;font-size:clamp(22px,3.4vw,36px)}
.slogan{color:#ffd166;font-weight:700;margin:4px 0}
.frase{color:#bcd0ff;font-style:italic;margin:2px 0 8px}
main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:14px;padding:10px 16px 20px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.stage{position:relative;border-radius:16px;overflow:hidden;box-shadow:0 18px 50px #000a;border:1px solid #ffffff22}
canvas{display:block;width:100%;height:auto;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.hud{position:absolute;left:12px;top:12px;background:#0b1020b8;border:1px solid #ffffff2a;
border-radius:12px;padding:8px 12px;font-size:13px;line-height:1.5;backdrop-filter:blur(4px)}
.hud b{color:#ffd166}
.panel{background:#141b33;border:1px solid #ffffff1f;border-radius:16px;padding:14px}
.panel h2{margin:2px 0 10px;font-size:17px}
button{background:#ffd166;color:#201600;border:0;border-radius:10px;padding:9px 12px;
font-weight:700;cursor:pointer;margin:0 6px 8px 0}button.ghost{background:#26335c;color:#eef2ff}
label{display:block;font-size:13px;color:#bcd0ff;margin:10px 0 4px}
input[type=range]{width:100%}select{width:100%;padding:8px;border-radius:8px}
.wrow{display:grid;grid-template-columns:92px 1fr 44px;gap:8px;align-items:center;font-size:12px;margin:5px 0}
.bar{height:10px;background:#0b1020;border-radius:6px;position:relative;overflow:hidden}
.bar i{position:absolute;top:0;bottom:0;background:linear-gradient(90deg,#4cc9f0,#ffd166)}
.bar em{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#ffffff55}
.note{font-size:12.5px;color:#a9bce8;line-height:1.55}
a{color:#8ecbff}
</style></head><body>
<header><h1>🌆 Mundo 3D vivo: la ciudad que aprende a llegar</h1>
<p class="slogan">Tecnología para mejorar la vida de todos</p>
<p class="frase">«Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.»</p>
</header>
<main>
<section class="stage">
<canvas id="cv" width="1100" height="720" aria-label="Ciudad 3D viva"></canvas>
<div class="hud" id="hud">Demo en marcha…</div>
</section>
<aside class="panel">
<h2>El modelo vivo (10 pesos · 20 bytes)</h2>
<div id="weights"></div>
<button id="btn20">Vivir 20 episodios</button>
<button id="btnPause" class="ghost">Pausar</button>
<button id="btnCam" class="ghost">Cámara: automática</button>
<label for="speed">Velocidad</label>
<input id="speed" type="range" min="1" max="10" value="4">
<label for="hora">Hora del día</label>
<select id="hora"><option value="atardecer" selected>Atardecer</option>
<option value="dia">Día</option><option value="noche">Noche</option></select>
<p class="note">Arrastra para girar la cámara orbital; rueda para zoom.
El agente (esfera luminosa con estela) busca la columna de luz
de la meta entre edificios, coches y parque. Tras cada episodio
reescribe sus 10 pesos por mínimos cuadrados cerrados, sin
gradientes ni maestro: míralos moverse a la izquierda.</p>
<p class="note"><b>Sellado nunca vivido</b> (80 episodios):
aprendiz <b>100 %</b> llega · pesos cero 0 % · pesos revueltos
(mismos 20 bytes) 0 % · 0 ilegales. Ciudad de juguete 24×24,
rasgos dados, voraz a 1 paso; 3D propio en canvas sin WebGL
ni texturas fotográficas: no es un mundo abierto de gran
producción, y no se maquilla.</p>
<p class="note"><a href="https://github.com/FiveTechSoft/weights">Repo en GitHub</a></p>
</aside></main>
<script>
// CORE-BEGIN
__CORE__
// CORE-END
"use strict";
// ===== Render rico: cielo sol nubes montanas niebla =====
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
const PAL={
 atardecer:{sky:["#2b3a67","#7b4b94","#e2703a","#ffd166"],sun:"#ffdf8e",fog:"rgba(240,180,140,",
  ground:"#3d5a45",road:"#33373f",walk:"#9a8f7d",park:"#3f7a4a"},
 dia:{sky:["#3a7bd5","#6fb3e8","#bfe3ff","#eaf7ff"],sun:"#fff6c9",fog:"rgba(210,230,250,",
  ground:"#5d8a58",road:"#3c4048",walk:"#b8b0a0",park:"#4c9455"},
 noche:{sky:["#050914","#0d1836","#1c2b52","#33477a"],sun:"#e8eeff",fog:"rgba(40,60,110,",
  ground:"#24382e",road:"#22252c",walk:"#5d584c",park:"#274a32"}};
let hora="atardecer";
let yaw=0.7,pitch=0.62,zoom=1,autoCam=true,drag=null;
const W=cv.width,H=cv.height;
function proj(x,y,z){ // camara orbital con perspectiva
 const cx=N/2,cy=N/2,dx=x-cx,dy=y-cy;
 const ca=Math.cos(yaw),sa=Math.sin(yaw);
 const rx=dx*ca-dy*sa, ry=dx*sa+dy*ca;
 const s=30*zoom*(1+ry*0.006);
 return [W/2+rx*s, H*0.66+(ry*Math.cos(pitch)-z*Math.sin(pitch))*s, ry, s];}
function poly(pts,fill){ctx.beginPath();ctx.moveTo(pts[0][0],pts[0][1]);
 for(let i=1;i<pts.length;i++)ctx.lineTo(pts[i][0],pts[i][1]);
 ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
function shade(hex,f){const n=parseInt(hex.slice(1),16);
 const r=Math.min(255,((n>>16)&255)*f),g=Math.min(255,((n>>8)&255)*f),b=Math.min(255,(n&255)*f);
 return `rgb(${r|0},${g|0},${b|0})`;}
const FACADES=["#c96f4a","#d9a05b","#b5524c","#e0c084","#9c6644","#c08552","#a26769","#d4a373"];
function buildingH(x,y){return 2+(cellHash(x,y)%7);} // 2..8 plantas
let T=0;
function drawSky(){const p=PAL[hora];
 const g=ctx.createLinearGradient(0,0,0,H*0.72);
 p.sky.forEach((c,i)=>g.addColorStop(i/(p.sky.length-1),c));
 ctx.fillStyle=g;ctx.fillRect(0,0,W,H);
 // sol con halo
 const sx=W*0.78,sy=hora==="dia"?90:H*0.34;
 const halo=ctx.createRadialGradient(sx,sy,4,sx,sy,190);
 halo.addColorStop(0,p.sun);halo.addColorStop(0.25,p.sun+"88");halo.addColorStop(1,"transparent");
 ctx.fillStyle=halo;ctx.fillRect(sx-200,sy-200,400,400);
 ctx.beginPath();ctx.arc(sx,sy,hora==="noche"?26:34,0,7);ctx.fillStyle=p.sun;ctx.fill();
 if(hora==="noche"){for(let i=0;i<130;i++){const h=cellHash(i,7);
   ctx.fillStyle=`rgba(255,255,255,${0.35+(h%60)/100})`;
   ctx.fillRect(h%W,(h>>4)%(H*0.5),2,2);}} // estrellas
 // nubes en deriva
 ctx.fillStyle=hora==="noche"?"rgba(30,42,78,.85)":"rgba(255,244,230,.82)";
 for(let i=0;i<9;i++){const cx=((i*173+T*6*(1+i%3))%(W+320))-160,cy=36+(i*47)%150,r=26+(i%4)*13;
  for(const [ox,oy,rr] of [[0,0,r],[r*0.9,6,r*0.72],[-r*0.9,8,r*0.66],[r*0.3,-r*0.42,r*0.6]]){
   ctx.beginPath();ctx.ellipse(cx+ox,cy+oy,rr*1.5,rr*0.52,0,0,7);ctx.fill();}}
 // montanas con niebla atmosferica
 for(const [base,amp,col] of [[H*0.60,120,"rgba(70,80,130,.55)"],[H*0.64,80,"rgba(52,64,105,.75)"]]){
  ctx.beginPath();ctx.moveTo(0,base);
  for(let x=0;x<=W;x+=46){const h=cellHash(x/46,base|0)%amp;
   ctx.lineTo(x,base-30-h);}ctx.lineTo(W,base);ctx.closePath();
  ctx.fillStyle=col;ctx.fill();}
 // pajaros
 ctx.strokeStyle="rgba(20,24,40,.8)";ctx.lineWidth=2;
 for(let i=0;i<7;i++){const bx=((i*211+T*26)%(W+120))-60,by=70+(i*53)%130+Math.sin(T*2+i)*6,
   f=Math.sin(T*9+i*2)*5;
  ctx.beginPath();ctx.moveTo(bx-9,by+f);ctx.quadraticCurveTo(bx-3,by-4,bx,by);
  ctx.quadraticCurveTo(bx+3,by-4,bx+9,by+f);ctx.stroke();}
}
function groundCell(x,y){const p=PAL[hora];
 const a=proj(x,y,0),b=proj(x+1,y,0),c=proj(x+1,y+1,0),d=proj(x,y+1,0);
 let col=p.ground;
 if(isRoad(x,y))col=p.road; else if(isBuilding(x,y))col=shade(p.walk,0.82);
 else if((x+y)%2===0)col=p.park;
 poly([a,b,c,d],col);
 if(isRoad(x,y)){ // marcas viales y pasos de cebra
  ctx.strokeStyle="rgba(255,220,120,.75)";ctx.lineWidth=Math.max(1,a[3]*0.05);
  ctx.setLineDash([a[3]*0.22,a[3]*0.18]);ctx.beginPath();
  if(x%6===0){const m1=proj(x+0.5,y,0.01),m2=proj(x+0.5,y+1,0.01);
   ctx.moveTo(m1[0],m1[1]);ctx.lineTo(m2[0],m2[1]);}
  if(y%6===0){const m1=proj(x,y+0.5,0.01),m2=proj(x+1,y+0.5,0.01);
   ctx.moveTo(m1[0],m1[1]);ctx.lineTo(m2[0],m2[1]);}
  ctx.stroke();ctx.setLineDash([]);
  if(x%6===0&&y%6!==0&&(y+1)%6===0){ctx.fillStyle="rgba(255,255,255,.8)"; // cebra
   for(let i=0;i<4;i++){const z1=proj(x+0.08+i*0.24,y+0.72,0.01),z2=proj(x+0.24+i*0.24,y+0.72,0.01),
     z3=proj(x+0.24+i*0.24,y+0.94,0.01),z4=proj(x+0.08+i*0.24,y+0.94,0.01);
    poly([z1,z2,z3,z4],"rgba(255,255,255,.8)");}}
 } else if(!isBuilding(x,y)){ // aceras con bordillo
  ctx.strokeStyle="rgba(0,0,0,.18)";ctx.lineWidth=1;
  ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);
  ctx.lineTo(c[0],c[1]);ctx.lineTo(d[0],d[1]);ctx.closePath();ctx.stroke();}
}
function box(x,y,w,d,h,col,opts={}){ // caja 3D con sombras y oclusion
 const c000=proj(x,y,0),c100=proj(x+w,y,0),c110=proj(x+w,y+d,0),c010=proj(x,y+d,0);
 const c001=proj(x,y,h),c101=proj(x+w,y,h),c111=proj(x+w,y+d,h),c011=proj(x,y+d,h);
 // sombra proyectada
 const sh=hora==="dia"?0.55:0.9;
 poly([c000,c100,[c110[0]+h*7*sh,c110[1]+h*2.4*sh],[c010[0]+h*7*sh,c010[1]+h*2.4*sh]],
      "rgba(10,10,30,.30)");
 poly([c010,c110,c111,c011],shade(col,0.78));      // cara sur
 poly([c100,c110,c111,c101],shade(col,0.58));      // cara este
 poly([c001,c101,c111,c011],shade(col,1.18));      // azotea
 // oclusion en la base
 poly([c010,c110,proj(x+w,y+d,Math.min(0.35,h)),proj(x,y+d,Math.min(0.35,h))],
      "rgba(0,0,0,.28)");
 return {c001,c101,c111,c011};}
function windowsFace(x,y,h,face){ // ventanas encendidas + balcones
 const lit=hora!=="dia";
 for(let f=0;f<h;f++)for(let i=0;i<3;i++){
  const on=(cellHash(x*9+i,y*7+f)%10)<(lit?6:2);
  const u=0.16+i*0.3,v=f+0.28;
  let p1,p2,p3,p4;
  if(face==="sur"){p1=proj(x+u,y+1,v);p2=proj(x+u+0.17,y+1,v);
   p3=proj(x+u+0.17,y+1,v+0.42);p4=proj(x+u,y+1,v+0.42);}
  else{p1=proj(x+1,y+u,v);p2=proj(x+1,y+u+0.17,v);
   p3=proj(x+1,y+u+0.17,v+0.42);p4=proj(x+1,y+u,v+0.42);}
  poly([p1,p2,p3,p4],on?"#ffd98a":"rgba(30,42,70,.85)");
  if(f>0&&i===1){ // balcon con barandilla
   const b1=face==="sur"?proj(x+u-0.05,y+1.16,v-0.08):proj(x+1.16,y+u-0.05,v-0.08);
   const b2=face==="sur"?proj(x+u+0.24,y+1.16,v-0.08):proj(x+1.16,y+u+0.24,v-0.08);
   ctx.strokeStyle="rgba(20,20,30,.65)";ctx.lineWidth=2;
   ctx.beginPath();ctx.moveTo(b1[0],b1[1]);ctx.lineTo(b2[0],b2[1]);ctx.stroke();}}}
function building(x,y){const h=buildingH(x,y),col=FACADES[cellHash(x,y)%FACADES.length];
 const top=box(x+0.06,y+0.06,0.88,0.88,h,col);
 windowsFace(x+0.06,y+0.06,h,"sur");windowsFace(x+0.06,y+0.06,h,"este");
 // toldo y rotulo en planta baja
 const t1=proj(x+0.1,y+1.12,0.62),t2=proj(x+0.94,y+1.12,0.62),
       t3=proj(x+0.94,y+0.94,0.86),t4=proj(x+0.1,y+0.94,0.86);
 poly([t1,t2,t3,t4],cellHash(x,y)%2?"#b5524c":"#2a9d8f"); // toldo
 const s1=proj(x+0.14,y+0.95,0.92),s2=proj(x+0.9,y+0.95,0.92),
       s3=proj(x+0.9,y+0.95,1.18),s4=proj(x+0.14,y+0.95,1.18);
 poly([s1,s2,s3,s4],hora==="dia"?"#33415c":"#ffd166"); // rotulo luminoso
 // azotea: parapeto, deposito de agua o antena
 const hh=cellHash(x*3,y*5)%3;
 if(hh===0){const d=proj(x+0.5,y+0.5,h); // deposito
  ctx.fillStyle="#7a4a2b";ctx.fillRect(d[0]-9,d[1]-26,18,20);
  ctx.beginPath();ctx.moveTo(d[0]-12,d[1]-26);ctx.lineTo(d[0],d[1]-38);
  ctx.lineTo(d[0]+12,d[1]-26);ctx.closePath();ctx.fillStyle="#5d3720";ctx.fill();}
 else if(hh===1){const a=proj(x+0.5,y+0.5,h),b=proj(x+0.5,y+0.5,h+1.5); // antena
  ctx.strokeStyle="#222";ctx.lineWidth=2;ctx.beginPath();
  ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();
  const blink=Math.sin(T*4+x+y)>0;
  ctx.beginPath();ctx.arc(b[0],b[1],3.4,0,7);
  ctx.fillStyle=blink?"#ff4d4d":"#7a1f1f";ctx.fill();}
 else box(x+0.3,y+0.3,0.4,0.4,h+0.34,shade(col,0.9)); // caseta azotea
}
function tree(x,y){const s=0.8+(cellHash(x,y)%40)/60;
 const base=proj(x+0.5,y+0.5,0),top=proj(x+0.5,y+0.5,0.85*s);
 ctx.strokeStyle="#5d4030";ctx.lineWidth=Math.max(2,base[3]*0.09);
 ctx.beginPath();ctx.moveTo(base[0],base[1]);ctx.lineTo(top[0],top[1]);ctx.stroke();
 const r=base[3]*0.42*s; // copa con volumen y luz
 for(const [ox,oy,rr,col] of [[-0.4,0.15,0.75,"#2e6b3a"],[0.42,0.1,0.8,"#357a42"],
   [0,-0.42,0.95,"#3f8a4c"],[-0.18,-0.15,0.55,"#55a35e"]]){
  ctx.beginPath();ctx.arc(top[0]+ox*r,top[1]+oy*r,rr*r,0,7);
  ctx.fillStyle=hora==="noche"?shade(col,0.55):col;ctx.fill();}}
function streetlight(x,y){const b=proj(x,y,0),t=proj(x,y,1.5);
 ctx.strokeStyle="#2b2f38";ctx.lineWidth=3;ctx.beginPath();
 ctx.moveTo(b[0],b[1]);ctx.lineTo(t[0],t[1]);ctx.stroke();
 if(hora!=="dia"){const halo=ctx.createRadialGradient(t[0],t[1],1,t[0],t[1],44);
  halo.addColorStop(0,"rgba(255,214,130,.95)");halo.addColorStop(1,"transparent");
  ctx.fillStyle=halo;ctx.fillRect(t[0]-46,t[1]-46,92,92);} // farola con halo
 ctx.beginPath();ctx.arc(t[0],t[1],4,0,7);ctx.fillStyle="#ffe3a3";ctx.fill();}
function car(x,y,dir,col){const w=dir?0.78:0.42,d=dir?0.42:0.78;
 box(x-w/2,y-d/2,w,d,0.30,col); // carroceria
 box(x-w*0.30,y-d*0.30,w*0.6,d*0.6,0.52,"#22314e"); // cabina cristales
 const f=proj(x+(dir?0.42:0),y+(dir?0:0.42),0.22); // faros
 if(hora!=="dia"){const halo=ctx.createRadialGradient(f[0],f[1],1,f[0],f[1],34);
  halo.addColorStop(0,"rgba(255,240,190,.9)");halo.addColorStop(1,"transparent");
  ctx.fillStyle=halo;ctx.fillRect(f[0]-36,f[1]-36,72,72);}
 ctx.beginPath();ctx.arc(f[0],f[1],3.2,0,7);ctx.fillStyle="#fff3c4";ctx.fill();
 const bk=proj(x-(dir?0.42:0),y-(dir?0:0.42),0.22); // pilotos
 ctx.beginPath();ctx.arc(bk[0],bk[1],2.8,0,7);ctx.fillStyle="#ff5252";ctx.fill();}
function fountain(x,y){const c=proj(x+0.5,y+0.5,0); // parque con fuente
 ctx.beginPath();ctx.ellipse(c[0],c[1],c[3]*0.42,c[3]*0.2,0,0,7);
 ctx.fillStyle="#7fc8e8";ctx.fill();
 ctx.strokeStyle="rgba(190,235,255,.9)";ctx.lineWidth=2;
 for(let i=0;i<7;i++){const a=i/7*Math.PI*2+T*1.4;
  ctx.beginPath();ctx.moveTo(c[0],c[1]-c[3]*0.5);
  ctx.quadraticCurveTo(c[0]+Math.cos(a)*c[3]*0.3,c[1]-c[3]*0.62,
   c[0]+Math.cos(a)*c[3]*0.4,c[1]);ctx.stroke();}}
// ===== Estado vivo: demo en marcha al abrir =====
const learner=new Learner();
for(let i=0;i<120;i++)runEpisode(learner.w,2000+i,0.2,learner); // infancia
let run=createRun(31000),epSeed=31000,episodios=120,llegadas=0,paused=false;
let agentXY=[run.pos[0]+0.5,run.pos[1]+0.5],trail=[];
const visualCars=[];for(let i=0;i<18;i++)visualCars.push(
 {lane:6*(i%4),t:(i*3.7)%N,dir:i%2,speed:0.9+(i%5)*0.22,
  col:["#e63946","#f4a261","#2a9d8f","#e9c46a","#6a8eae","#f1fa8c"][i%6]});
function weightsUI(){const el=document.getElementById("weights");el.innerHTML="";
 NAMES.forEach((n,i)=>{const v=learner.w[i],pct=Math.min(50,Math.abs(v)/11*50);
  const row=document.createElement("div");row.className="wrow";
  row.innerHTML=`<span>${n}</span><span class="bar"><em></em><i style="${
   v>=0?`left:50%;width:${pct}%`:`left:${50-pct}%;width:${pct}%`}"></i></span><b>${v.toFixed(2)}</b>`;
  el.appendChild(row);});}
function hud(){document.getElementById("hud").innerHTML=
 `Episodio <b>${episodios}</b> · llegadas <b>${llegadas}</b><br>`+
 `pasos ${run.steps} · meta a ${Math.abs(run.pos[0]-run.goal[0])+
  Math.abs(run.pos[1]-run.goal[1])} · pesos reescribiéndose`;}
function nextEpisode(){finishRun(run,learner);episodios++;
 if(run.success)llegadas++;epSeed++;run=createRun(epSeed);
 agentXY=[run.pos[0]+0.5,run.pos[1]+0.5];trail=[];weightsUI();hud();}
let stepAcc=0;
function tick(dt){T+=dt;if(autoCam&&!drag)yaw+=dt*0.05; // camara orbital
 for(const c of visualCars){c.t=(c.t+dt*c.speed*2.2)%N;} // coches en marcha
 if(paused)return;
 const speed=+document.getElementById("speed").value;
 stepAcc+=dt*speed*1.6;
 while(stepAcc>=1){stepAcc-=1;stepRun(run,learner.w);
  trail.push([...agentXY]);if(trail.length>46)trail.shift();
  if(run.done){nextEpisode();break;}}
 const tx=run.pos[0]+0.5,ty=run.pos[1]+0.5;
 agentXY[0]+=(tx-agentXY[0])*Math.min(1,dt*7);
 agentXY[1]+=(ty-agentXY[1])*Math.min(1,dt*7);
 if(((T*4)|0)!==tick.last){tick.last=(T*4)|0;hud();}}
function draw(){drawSky();
 const items=[];
 for(let x=0;x<N;x++)for(let y=0;y<N;y++){
  const depth=proj(x+0.5,y+0.5,0)[2];
  items.push({depth,fn:()=>{groundCell(x,y);
   if(isBuilding(x,y))building(x,y);
   else if(!isRoad(x,y)){const h=cellHash(x,y)%10;
    if(h<4)tree(x,y);else if(h===4&&(x%6===4&&y%6===4))fountain(x,y);}
   if(isRoad(x,y)&&x%6===0&&y%3===0)streetlight(x+0.08,y+0.5);
   if(isRoad(x,y)&&y%6===0&&x%3===1)streetlight(x+0.5,y+0.08);}});}
 for(const c of visualCars){const x=c.dir?c.t:c.lane+0.5,y=c.dir?c.lane+0.5:c.t;
  items.push({depth:proj(x,y,0)[2]+0.01,fn:()=>car(x,y,c.dir,c.col)});}
 // meta con columna de luz pulsante
 items.push({depth:proj(run.goal[0]+0.5,run.goal[1]+0.5,0)[2]+0.02,fn:()=>{
  const g=proj(run.goal[0]+0.5,run.goal[1]+0.5,0),gt=proj(run.goal[0]+0.5,run.goal[1]+0.5,7);
  const grad=ctx.createLinearGradient(g[0],g[1],gt[0],gt[1]);
  grad.addColorStop(0,"rgba(255,209,102,.85)");grad.addColorStop(1,"rgba(255,209,102,0)");
  ctx.fillStyle=grad;const wdt=g[3]*(0.34+0.08*Math.sin(T*4));
  ctx.fillRect(g[0]-wdt/2,gt[1],wdt,g[1]-gt[1]);
  ctx.beginPath();ctx.ellipse(g[0],g[1],g[3]*0.55,g[3]*0.27,0,0,7);
  ctx.strokeStyle="#ffd166";ctx.lineWidth=3;ctx.stroke();
  ctx.beginPath();ctx.arc(gt[0],gt[1]+8,7+2*Math.sin(T*4),0,7);
  ctx.fillStyle="#ffd166";ctx.fill();}});
 // agente con estela luminosa
 items.push({depth:proj(agentXY[0],agentXY[1],0)[2]+0.03,fn:()=>{
  trail.forEach((p,i)=>{const q=proj(p[0],p[1],0.32);
   ctx.beginPath();ctx.arc(q[0],q[1],2+i*0.16,0,7);
   ctx.fillStyle=`rgba(76,201,240,${i/trail.length*0.55})`;ctx.fill();});
  const a=proj(agentXY[0],agentXY[1],0.55+0.1*Math.sin(T*6));
  const halo=ctx.createRadialGradient(a[0],a[1],1,a[0],a[1],52);
  halo.addColorStop(0,"rgba(140,230,255,.95)");halo.addColorStop(1,"transparent");
  ctx.fillStyle=halo;ctx.fillRect(a[0]-54,a[1]-54,108,108);
  const grd=ctx.createRadialGradient(a[0]-5,a[1]-6,2,a[0],a[1],17);
  grd.addColorStop(0,"#ffffff");grd.addColorStop(0.45,"#4cc9f0");grd.addColorStop(1,"#1668a8");
  ctx.beginPath();ctx.arc(a[0],a[1],16,0,7);ctx.fillStyle=grd;ctx.fill();
  ctx.beginPath();ctx.arc(a[0]-5,a[1]-6,4.5,0,7);ctx.fillStyle="#ffffffcc";ctx.fill();}});
 items.sort((a,b)=>a.depth-b.depth).forEach(it=>it.fn());
 // niebla atmosferica sobre la ciudad lejana
 const fog=ctx.createLinearGradient(0,H*0.42,0,H*0.78);
 fog.addColorStop(0,PAL[hora].fog+"0.34)");fog.addColorStop(1,PAL[hora].fog+"0)");
 ctx.fillStyle=fog;ctx.fillRect(0,H*0.42,W,H*0.36);
 // particulas de polvo / luciernagas
 for(let i=0;i<70;i++){const h=cellHash(i,99);
  const px=(h%W)+Math.sin(T*0.7+i)*16,py=H*0.35+((h>>5)%(H*0.55))+Math.cos(T+i)*9;
  ctx.beginPath();ctx.arc(px,py,1.6,0,7);
  ctx.fillStyle=hora==="dia"?"rgba(255,255,255,.5)":"rgba(255,220,150,.75)";ctx.fill();}
 // vineta cinematografica
 const vg=ctx.createRadialGradient(W/2,H/2,H*0.42,W/2,H/2,H*0.95);
 vg.addColorStop(0,"transparent");vg.addColorStop(1,"rgba(4,6,16,.5)");
 ctx.fillStyle=vg;ctx.fillRect(0,0,W,H);}
let last=performance.now();
function loop(now){const dt=Math.min(0.05,(now-last)/1000);last=now;
 tick(dt);draw();requestAnimationFrame(loop);}
weightsUI();hud();requestAnimationFrame(loop); // demo en marcha al abrir
document.getElementById("btn20").onclick=()=>{
 for(let i=0;i<20;i++){runEpisode(learner.w,epSeed+500+i,0.15,learner);
  episodios++;}weightsUI();hud();};
document.getElementById("btnPause").onclick=e=>{paused=!paused;
 e.target.textContent=paused?"Seguir":"Pausar";};
document.getElementById("btnCam").onclick=e=>{autoCam=!autoCam;
 e.target.textContent="Cámara: "+(autoCam?"automática":"manual");};
document.getElementById("hora").onchange=e=>{hora=e.target.value;};
cv.addEventListener("pointerdown",e=>{drag=[e.clientX,e.clientY];cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointermove",e=>{if(!drag)return;
 yaw+=(e.clientX-drag[0])*0.008;pitch=Math.max(0.25,Math.min(1.15,pitch+(e.clientY-drag[1])*0.005));
 drag=[e.clientX,e.clientY];});
cv.addEventListener("pointerup",()=>drag=null);
cv.addEventListener("wheel",e=>{e.preventDefault();
 zoom=Math.max(0.55,Math.min(2.4,zoom*(e.deltaY<0?1.09:0.92)));},{passive:false});
</script></body></html>
"""

out = HTML.replace("__CORE__", core)
path = os.path.join(HERE, "parche/docs/libro/mundo3d-calidad.html")
os.makedirs(os.path.dirname(path), exist_ok=True)
open(path, "w", encoding="utf-8").write(out)
print("pagina", len(out.encode()), "bytes")
