#!/usr/bin/env python3
"""Genera parche/docs/libro/mundo3d-aventura.html (byte-identico)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core.js"), encoding="utf-8").read()
core = core.split('if(typeof module')[0].rstrip() + "\n"

HTML = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mundo 3D aventura — la exploradora que aprende la ruina · WSPLang</title>
<style>
:root{color-scheme:dark}*{box-sizing:border-box}
body{margin:0;font-family:system-ui,Segoe UI,Roboto,sans-serif;background:#07130c;color:#eef7ee}
header{padding:16px 22px 4px}h1{margin:0;font-size:clamp(22px,3.4vw,36px)}
main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:14px;padding:10px 16px 20px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.stage{position:relative;border-radius:16px;overflow:hidden;box-shadow:0 18px 50px #000a;border:1px solid #ffffff22}
canvas{display:block;width:100%;height:auto;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.hud{position:absolute;left:12px;top:12px;background:#07130cb8;border:1px solid #ffffff2a;
border-radius:12px;padding:8px 12px;font-size:13px;line-height:1.5;backdrop-filter:blur(4px)}
.hud b{color:#ffd166}
.panel{background:#10241a;border:1px solid #ffffff1f;border-radius:16px;padding:14px}
.panel h2{margin:2px 0 10px;font-size:17px}
button{background:#ffd166;color:#201600;border:0;border-radius:10px;padding:9px 12px;
font-weight:700;cursor:pointer;margin:0 6px 8px 0}button.ghost{background:#1d3a2a;color:#eef7ee}
label{display:block;font-size:13px;color:#bcd8c0;margin:10px 0 4px}
input[type=range]{width:100%}select{width:100%;padding:8px;border-radius:8px}
.wrow{display:grid;grid-template-columns:104px 1fr 44px;gap:8px;align-items:center;font-size:12px;margin:5px 0}
.bar{height:10px;background:#07130c;border-radius:6px;position:relative;overflow:hidden}
.bar i{position:absolute;top:0;bottom:0;background:linear-gradient(90deg,#57cc99,#ffd166)}
.bar em{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#ffffff55}
.note{font-size:12.5px;color:#a9c8ae;line-height:1.55}
a{color:#8ecbff}
</style></head><body>
<header><h1>🗿 Mundo 3D aventura: la exploradora que aprende la ruina</h1></header>
<main>
<section class="stage">
<canvas id="cv" width="1100" height="720" aria-label="Aventura 3D en la selva"></canvas>
<div class="hud" id="hud">Demo en marcha…</div>
</section>
<aside class="panel">
<h2>El modelo vivo (10 pesos · 20 bytes)</h2>
<div id="weights"></div>
<button id="btn20">Vivir 20 expediciones</button>
<button id="btnPause" class="ghost">Pausar</button>
<button id="btnCam" class="ghost">Cámara: automática</button>
<label for="speed">Velocidad</label>
<input id="speed" type="range" min="1" max="10" value="4">
<label for="hora">Hora del día</label>
<select id="hora"><option value="amanecer" selected>Amanecer</option>
<option value="dia">Día</option><option value="noche">Noche</option></select>
<p class="note">Arrastra para girar la cámara orbital; rueda para zoom.
La exploradora, antorcha en mano, cruza la selva y la ruina
buscando el tesoro entre muros del templo, trampas rodantes
y guardianes en patrulla. Tras cada expedición reescribe sus
10 pesos por mínimos cuadrados cerrados, sin gradientes ni
maestro: míralos moverse a la izquierda. Mejoran cuanto más
se usan.</p>
<p class="note"><b>Sellado nunca vivido</b> (80 expediciones):
aprendiz <b>100 %</b> llega al tesoro · pesos cero 0 % · pesos
revueltos (mismos 20 bytes) 0 % · 0 ilegales. Ruina de
juguete 24×24, rasgos dados, voraz a 1 paso; 3D propio en
canvas sin WebGL ni texturas fotográficas: no es un mundo
abierto de gran producción, y no se maquilla.</p>
<p class="note"><a href="https://github.com/FiveTechSoft/weights">Repo en GitHub</a></p>
</aside></main>
<script>
// CORE-BEGIN
__CORE__
// CORE-END
"use strict";
// ===== Aventura: selva, templo, cascada, rio, niebla =====
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
const PAL={
 amanecer:{sky:["#173a2e","#2e6b4f","#e8a04c","#ffd98a"],sun:"#ffe3a3",fog:"rgba(220,240,210,",
  ground:"#2e5d3a",ground2:"#356b42",sendero:"#9a8a68",rio:"#2e7fa8"},
 dia:{sky:["#2e7fc2","#6fc3e8","#cdeffd","#f2fbff"],sun:"#fff6c9",fog:"rgba(220,245,230,",
  ground:"#3d7a44",ground2:"#478a4e",sendero:"#b3a27a",rio:"#35a0c8"},
 noche:{sky:["#04120c","#0a2a1e","#14402e","#1f5a3c"],sun:"#e8f4ff",fog:"rgba(30,70,50,",
  ground:"#1c3d28",ground2:"#22492f",sendero:"#6b5f46",rio:"#175a78"}};
let hora="amanecer";
let yaw=0.7,pitch=0.62,zoom=1,autoCam=true,drag=null;
const W=cv.width,H=cv.height;
function proj(x,y,z){ // camara orbital con perspectiva
 const cx=N/2,cy=N/2,dx=x-cx,dy=y-cy;
 const ca=Math.cos(yaw),sa=Math.sin(yaw);
 const rx=dx*ca-dy*sa, ry=dx*sa+dy*ca;
 const s=30*zoom*(1+ry*0.006);
 return [W/2+rx*s, H*0.68+(ry*Math.cos(pitch)-z*Math.sin(pitch))*s, ry, s];}
function poly(pts,fill){ctx.beginPath();ctx.moveTo(pts[0][0],pts[0][1]);
 for(let i=1;i<pts.length;i++)ctx.lineTo(pts[i][0],pts[i][1]);
 ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
function shade(hex,f){const n=parseInt(hex.slice(1),16);
 const r=Math.min(255,((n>>16)&255)*f),g=Math.min(255,((n>>8)&255)*f),b=Math.min(255,(n&255)*f);
 return `rgb(${r|0},${g|0},${b|0})`;}
const PIEDRA=["#a89a7c","#9c8f70","#b3a487","#8f8266","#aa9c7e"];
function muroH(x,y){return 1.6+(cellHash(x,y)%6)*0.85;} // altura del muro del templo
let T=0;
function drawSky(){const p=PAL[hora];
 const g=ctx.createLinearGradient(0,0,0,H*0.72);
 p.sky.forEach((c,i)=>g.addColorStop(i/(p.sky.length-1),c));
 ctx.fillStyle=g;ctx.fillRect(0,0,W,H);
 // sol con halo y rayos de sol entre copas
 const sx=W*0.8,sy=hora==="dia"?86:H*0.3;
 const halo=ctx.createRadialGradient(sx,sy,4,sx,sy,210);
 halo.addColorStop(0,p.sun);halo.addColorStop(0.25,p.sun+"88");halo.addColorStop(1,"transparent");
 ctx.fillStyle=halo;ctx.fillRect(sx-220,sy-220,440,440);
 ctx.beginPath();ctx.arc(sx,sy,hora==="noche"?24:34,0,7);ctx.fillStyle=p.sun;ctx.fill();
 if(hora!=="noche"){ctx.save();ctx.globalAlpha=0.13;ctx.fillStyle="#fff3c4";
  for(let i=0;i<6;i++){const a=0.5+i*0.24+Math.sin(T*0.2+i)*0.02;
   ctx.beginPath();ctx.moveTo(sx,sy);
   ctx.lineTo(sx+Math.cos(a)*900,sy+Math.sin(a)*900);
   ctx.lineTo(sx+Math.cos(a+0.07)*900,sy+Math.sin(a+0.07)*900);
   ctx.closePath();ctx.fill();}ctx.restore();}
 if(hora==="noche"){for(let i=0;i<130;i++){const h=cellHash(i,7);
   ctx.fillStyle=`rgba(255,255,255,${0.35+(h%60)/100})`;
   ctx.fillRect(h%W,(h>>4)%(H*0.5),2,2);}} // estrellas
 // nubes en deriva
 ctx.fillStyle=hora==="noche"?"rgba(16,44,34,.85)":"rgba(255,250,238,.85)";
 for(let i=0;i<8;i++){const cx=((i*197+T*6*(1+i%3))%(W+320))-160,cy=34+(i*43)%140,r=24+(i%4)*12;
  for(const [ox,oy,rr] of [[0,0,r],[r*0.9,6,r*0.72],[-r*0.9,8,r*0.66],[r*0.3,-r*0.42,r*0.6]]){
   ctx.beginPath();ctx.ellipse(cx+ox,cy+oy,rr*1.5,rr*0.52,0,0,7);ctx.fill();}}
 // volcan con humo y montanas de selva con niebla
 ctx.beginPath();ctx.moveTo(W*0.06,H*0.62);ctx.lineTo(W*0.2,H*0.3);
 ctx.lineTo(W*0.26,H*0.3);ctx.lineTo(W*0.4,H*0.62);ctx.closePath();
 ctx.fillStyle="rgba(38,74,56,.9)";ctx.fill(); // volcan
 ctx.fillStyle="rgba(255,120,60,.9)";
 ctx.beginPath();ctx.ellipse(W*0.23,H*0.3,26,7,0,0,7);ctx.fill();
 for(let i=0;i<6;i++){const hx=W*0.23+Math.sin(T*0.6+i)*10+i*7,hy=H*0.3-16-i*20;
  ctx.beginPath();ctx.arc(hx,hy,9+i*4,0,7);
  ctx.fillStyle=`rgba(230,235,230,${0.34-i*0.045})`;ctx.fill();}
 for(const [base,amp,col] of [[H*0.62,110,"rgba(30,80,58,.55)"],[H*0.66,74,"rgba(22,64,46,.8)"]]){
  ctx.beginPath();ctx.moveTo(0,base);
  for(let x=0;x<=W;x+=46){const h=cellHash(x/46,base|0)%amp;
   ctx.lineTo(x,base-26-h);}ctx.lineTo(W,base);ctx.closePath();
  ctx.fillStyle=col;ctx.fill();}
 // cascada lejana entre montanas
 const cx0=W*0.6;ctx.fillStyle="rgba(190,235,255,.85)";
 ctx.fillRect(cx0,H*0.4,13,H*0.24);
 ctx.fillStyle="rgba(255,255,255,.75)";
 for(let i=0;i<8;i++)ctx.fillRect(cx0+1+(i%3)*4,H*0.4+((T*90+i*26)%(H*0.24)),2.4,12);
 ctx.beginPath();ctx.ellipse(cx0+6,H*0.65,44,9,0,0,7);
 ctx.fillStyle="rgba(220,245,255,.55)";ctx.fill(); // espuma de la cascada
 // pajaros de colores (guacamayos)
 for(let i=0;i<7;i++){const bx=((i*223+T*30)%(W+120))-60,by=64+(i*51)%130+Math.sin(T*2+i)*6,
   f=Math.sin(T*10+i*2)*5;
  ctx.strokeStyle=["#e63946","#ffd166","#2a9d8f"][i%3];ctx.lineWidth=2.6;
  ctx.beginPath();ctx.moveTo(bx-10,by+f);ctx.quadraticCurveTo(bx-3,by-5,bx,by);
  ctx.quadraticCurveTo(bx+3,by-5,bx+10,by+f);ctx.stroke();}
}
function groundCell(x,y){const p=PAL[hora];
 const a=proj(x,y,0),b=proj(x+1,y,0),c=proj(x+1,y+1,0),d=proj(x,y+1,0);
 const esRio=(x===12);
 let col=(x+y)%2===0?p.ground:p.ground2;
 if(esRio)col=p.rio; else if(isRoad(x,y))col=p.sendero;
 else if(isBuilding(x,y))col=shade(p.sendero,0.8);
 poly([a,b,c,d],col);
 if(esRio){ // rio con corriente y espuma
  ctx.strokeStyle="rgba(255,255,255,.55)";ctx.lineWidth=Math.max(1,a[3]*0.06);
  for(let i=0;i<2;i++){const off=((T*0.7+i*0.5+y*0.37)%1);
   const m1=proj(x+0.15+i*0.55,y+off,0.01),m2=proj(x+0.15+i*0.55,y+off+0.3,0.01);
   ctx.beginPath();ctx.moveTo(m1[0],m1[1]);ctx.lineTo(m2[0],m2[1]);ctx.stroke();}
  if(y%6===0){ // puente de cuerda sobre el rio
   const p1=proj(x-0.7,y+0.5,0.42),p2=proj(x+1.7,y+0.5,0.42);
   ctx.strokeStyle="#7a5a34";ctx.lineWidth=Math.max(2,a[3]*0.16);
   ctx.beginPath();ctx.moveTo(p1[0],p1[1]);
   ctx.quadraticCurveTo((p1[0]+p2[0])/2,(p1[1]+p2[1])/2+a[3]*0.22,p2[0],p2[1]);ctx.stroke();
   ctx.strokeStyle="#a8824f";ctx.lineWidth=1.6;
   for(let i=0;i<=6;i++){const t=i/6,qx=p1[0]+(p2[0]-p1[0])*t,
     qy=p1[1]+(p2[1]-p1[1])*t+Math.sin(t*Math.PI)*a[3]*0.22;
    ctx.beginPath();ctx.moveTo(qx,qy-8);ctx.lineTo(qx,qy+3);ctx.stroke();}}
 } else if(isRoad(x,y)){ // sendero de losas de piedra
  ctx.strokeStyle="rgba(70,58,38,.55)";ctx.lineWidth=1.4;
  ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);
  ctx.lineTo(c[0],c[1]);ctx.lineTo(d[0],d[1]);ctx.closePath();ctx.stroke();
  const ctr=proj(x+0.5,y+0.5,0.01);
  ctx.beginPath();ctx.ellipse(ctr[0],ctr[1],a[3]*0.3,a[3]*0.16,0,0,7);
  ctx.strokeStyle="rgba(255,246,220,.35)";ctx.stroke();
  if(cellHash(x,y)%5===0){ // losa con glifo
   ctx.fillStyle="rgba(60,48,30,.8)";ctx.font=`${Math.max(9,a[3]*0.34)}px serif`;
   ctx.textAlign="center";ctx.fillText("✦",ctr[0],ctr[1]+4);}
 } else if(!isBuilding(x,y)){ // suelo de selva con helechos
  if(cellHash(x,y)%3===0){const ctr=proj(x+0.5,y+0.5,0);
   ctx.strokeStyle=hora==="noche"?"#1f5a38":"#3f9a52";ctx.lineWidth=2;
   for(let i=0;i<6;i++){const ang=i/6*Math.PI*2+cellHash(x,y)%3;
    ctx.beginPath();ctx.moveTo(ctr[0],ctr[1]);
    ctx.quadraticCurveTo(ctr[0]+Math.cos(ang)*a[3]*0.3,ctr[1]-a[3]*0.24,
     ctr[0]+Math.cos(ang)*a[3]*0.44,ctr[1]-a[3]*0.08);ctx.stroke();}}}
}
function box(x,y,w,d,h,col){ // bloque de piedra con sombra y oclusion
 const c000=proj(x,y,0),c100=proj(x+w,y,0),c110=proj(x+w,y+d,0),c010=proj(x,y+d,0);
 const c001=proj(x,y,h),c101=proj(x+w,y,h),c111=proj(x+w,y+d,h),c011=proj(x,y+d,h);
 poly([c000,c100,[c110[0]+h*6,c110[1]+h*2.2],[c010[0]+h*6,c010[1]+h*2.2]],
      "rgba(4,20,10,.34)"); // sombra proyectada
 poly([c010,c110,c111,c011],shade(col,0.8));       // cara sur
 poly([c100,c110,c111,c101],shade(col,0.6));       // cara este
 poly([c001,c101,c111,c011],shade(col,1.16));      // cima
 poly([c010,c110,proj(x+w,y+d,Math.min(0.3,h)),proj(x,y+d,Math.min(0.3,h))],
      "rgba(10,40,20,.4)"); // musgo y oclusion en la base
 return {c001,c101,c111,c011};}
function glifos(x,y,h,face){ // glifos tallados en el muro del templo
 ctx.fillStyle="rgba(52,42,26,.85)";ctx.textAlign="center";
 const syms=["☀","☽","✦","◉","♒","☘"];
 for(let f=0;f<Math.floor(h);f++)for(let i=0;i<2;i++){
  if(cellHash(x*11+i,y*7+f)%3!==0)continue;
  const u=0.28+i*0.44,v=f+0.62;
  const pt=face==="sur"?proj(x+u,y+1,v):proj(x+1,y+u,v);
  ctx.font=`${Math.max(10,pt[3]*0.4)}px serif`;
  ctx.fillText(syms[cellHash(x+i,y+f)%syms.length],pt[0],pt[1]);}}
function lianas(x,y,h){ // lianas colgando con hojas
 for(let i=0;i<3;i++){const u=0.15+i*0.34+((cellHash(x,y+i)%20)/100);
  const top=proj(x+u,y+1.02,h),len=h*(0.4+(cellHash(y,x+i)%40)/100);
  const bot=proj(x+u+Math.sin(T*1.3+x+i)*0.05,y+1.06,h-len);
  ctx.strokeStyle="#2e7a44";ctx.lineWidth=2.4;
  ctx.beginPath();ctx.moveTo(top[0],top[1]);
  ctx.quadraticCurveTo(top[0]+6,(top[1]+bot[1])/2,bot[0],bot[1]);ctx.stroke();
  for(let j=1;j<=3;j++){const t=j/4;
   ctx.beginPath();ctx.ellipse(top[0]+(bot[0]-top[0])*t+5,top[1]+(bot[1]-top[1])*t,
    5,2.8,0.7,0,7);ctx.fillStyle="#43a85c";ctx.fill();}}}
function templo(x,y){const h=muroH(x,y),col=PIEDRA[cellHash(x,y)%PIEDRA.length];
 box(x+0.05,y+0.05,0.9,0.9,h,col);
 glifos(x+0.05,y+0.05,h,"sur");glifos(x+0.05,y+0.05,h,"este");
 // columnas en las esquinas con capiteles
 for(const [cx,cy] of [[x+0.1,y+0.95],[x+0.9,y+0.95]]){
  box(cx-0.07,cy-0.07,0.14,0.14,h+0.34,shade(col,1.08)); // columna
  box(cx-0.13,cy-0.13,0.26,0.26,h+0.5,shade(col,1.2));} // capitel
 // escalinata frontal en muros altos
 if(h>3.4)for(let s=0;s<3;s++)
  box(x+0.22,y+0.95+s*0.16,0.56,0.16,0.34*(3-s),shade(col,0.92)); // escalinata
 lianas(x+0.05,y+0.05,h);
 const hh=cellHash(x*3,y*5)%3;
 if(hh===0){ // idolo de piedra en la cima con ojos brillantes
  const c=proj(x+0.5,y+0.5,h);
  ctx.fillStyle=shade(col,0.72);
  ctx.fillRect(c[0]-13,c[1]-40,26,40);
  ctx.beginPath();ctx.moveTo(c[0]-17,c[1]-40);ctx.lineTo(c[0],c[1]-60);
  ctx.lineTo(c[0]+17,c[1]-40);ctx.closePath();ctx.fill(); // corona del idolo
  const glow=0.6+0.4*Math.sin(T*3+x*2+y);
  ctx.fillStyle=`rgba(255,190,60,${glow})`;
  ctx.beginPath();ctx.arc(c[0]-6,c[1]-28,3,0,7);ctx.fill();
  ctx.beginPath();ctx.arc(c[0]+6,c[1]-28,3,0,7);ctx.fill();
  ctx.fillRect(c[0]-7,c[1]-16,14,3.4);} // boca del idolo
 else if(hh===1){ // palmera creciendo en la cima
  palmera(x+0.5,y+0.5,h,0.8);}
 else{ // altar con gema
  box(x+0.32,y+0.32,0.36,0.36,h+0.3,shade(col,0.88));
  const c=proj(x+0.5,y+0.5,h+0.62);
  ctx.beginPath();ctx.moveTo(c[0],c[1]-12);ctx.lineTo(c[0]+8,c[1]);
  ctx.lineTo(c[0],c[1]+12);ctx.lineTo(c[0]-8,c[1]);ctx.closePath();
  ctx.fillStyle="#37e0b0";ctx.fill();}
}
function palmera(px,py,z0,s){const base=proj(px,py,z0),top=proj(px+0.14,py,z0+1.25*s);
 ctx.strokeStyle="#7a5a34";ctx.lineWidth=Math.max(2.4,base[3]*0.1*s);
 ctx.beginPath();ctx.moveTo(base[0],base[1]);
 ctx.quadraticCurveTo(base[0]+4,(base[1]+top[1])/2,top[0],top[1]);ctx.stroke();
 for(let i=0;i<8;i++){const ang=i/8*Math.PI*2+Math.sin(T*1.1+px)*0.05;
  const ex=top[0]+Math.cos(ang)*base[3]*0.62*s,ey=top[1]+Math.sin(ang)*base[3]*0.2*s+base[3]*0.24*s;
  ctx.strokeStyle=hora==="noche"?"#1f6b3c":"#35a052";ctx.lineWidth=3;
  ctx.beginPath();ctx.moveTo(top[0],top[1]);
  ctx.quadraticCurveTo(top[0]+Math.cos(ang)*base[3]*0.4*s,top[1]-base[3]*0.26*s,ex,ey);
  ctx.stroke();} // hojas de palmera
 ctx.fillStyle="#8a6a34";
 ctx.beginPath();ctx.arc(top[0]-4,top[1]+5,4,0,7);ctx.fill();
 ctx.beginPath();ctx.arc(top[0]+5,top[1]+6,4,0,7);ctx.fill();} // cocos
function arbolSelva(x,y){const s=0.9+(cellHash(x,y)%40)/55;
 const base=proj(x+0.5,y+0.5,0),top=proj(x+0.5,y+0.5,0.95*s);
 ctx.strokeStyle="#4a3423";ctx.lineWidth=Math.max(2.6,base[3]*0.12);
 ctx.beginPath();ctx.moveTo(base[0],base[1]);ctx.lineTo(top[0],top[1]);ctx.stroke();
 const r=base[3]*0.5*s; // copa de selva con volumen
 for(const [ox,oy,rr,col] of [[-0.45,0.16,0.78,"#1f6b3c"],[0.46,0.1,0.84,"#27804a"],
   [0,-0.46,1.0,"#2f9955"],[-0.2,-0.16,0.58,"#43b364"],[0.3,-0.3,0.5,"#57cc7a"]]){
  ctx.beginPath();ctx.arc(top[0]+ox*r,top[1]+oy*r,rr*r,0,7);
  ctx.fillStyle=hora==="noche"?shade(col,0.5):col;ctx.fill();}
 if(cellHash(x,y)%4===0){ // flores entre la copa
  ctx.fillStyle="#ff7ab0";
  for(let i=0;i<5;i++){const h=cellHash(x+i,y*3);
   ctx.beginPath();ctx.arc(top[0]+(h%40-20)/20*r*0.7,top[1]+((h>>4)%30-15)/15*r*0.4,2.6,0,7);ctx.fill();}}}
function antorcha(x,y){const b=proj(x,y,0),t=proj(x,y,1.15);
 ctx.strokeStyle="#5d4030";ctx.lineWidth=3.4;ctx.beginPath();
 ctx.moveTo(b[0],b[1]);ctx.lineTo(t[0],t[1]);ctx.stroke(); // poste de antorcha
 const fl=1+Math.sin(T*11+x*3+y)*0.22;
 const halo=ctx.createRadialGradient(t[0],t[1]-6,1,t[0],t[1]-6,52*fl);
 halo.addColorStop(0,"rgba(255,190,90,.95)");halo.addColorStop(1,"transparent");
 ctx.fillStyle=halo;ctx.fillRect(t[0]-54,t[1]-60,108,108);
 ctx.beginPath();ctx.ellipse(t[0],t[1]-8*fl,5.4,10*fl,Math.sin(T*9+x)*0.18,0,7);
 ctx.fillStyle="#ff9a3c";ctx.fill(); // llama de antorcha
 ctx.beginPath();ctx.ellipse(t[0],t[1]-6*fl,2.8,6*fl,0,0,7);
 ctx.fillStyle="#ffe9a8";ctx.fill();}
function trampaRodante(x,y,dir){const c=proj(x,y,0.42),r=c[3]*0.42;
 ctx.beginPath();ctx.ellipse(c[0],proj(x,y,0)[1],r*1.05,r*0.4,0,0,7);
 ctx.fillStyle="rgba(4,20,10,.35)";ctx.fill();
 const grd=ctx.createRadialGradient(c[0]-r*0.35,c[1]-r*0.4,2,c[0],c[1],r);
 grd.addColorStop(0,"#cfc4a4");grd.addColorStop(0.6,"#9c8f70");grd.addColorStop(1,"#665c44");
 ctx.beginPath();ctx.arc(c[0],c[1],r,0,7);ctx.fillStyle=grd;ctx.fill(); // bola de piedra
 ctx.save();ctx.beginPath();ctx.arc(c[0],c[1],r,0,7);ctx.clip();
 ctx.strokeStyle="rgba(70,60,40,.8)";ctx.lineWidth=2.6;
 const rot=T*3.4*(dir?1:-1);
 for(let i=0;i<5;i++){const a=rot+i*Math.PI*2/5;
  ctx.beginPath();ctx.moveTo(c[0]+Math.cos(a)*r*0.25,c[1]+Math.sin(a)*r*0.25);
  ctx.lineTo(c[0]+Math.cos(a)*r,c[1]+Math.sin(a)*r);ctx.stroke();}
 ctx.strokeStyle="rgba(46,122,68,.9)"; // musgo en la trampa rodante
 for(let i=0;i<4;i++){const a=rot*0.7+i*1.7;
  ctx.beginPath();ctx.arc(c[0]+Math.cos(a)*r*0.66,c[1]+Math.sin(a)*r*0.66,r*0.17,0,7);
  ctx.fillStyle="rgba(46,122,68,.75)";ctx.fill();}
 ctx.restore();
 ctx.fillStyle="#ff5252";ctx.font=`${Math.max(11,r*0.5)}px serif`;
 ctx.textAlign="center";ctx.fillText("☠",c[0],c[1]+r*0.18);}
function guardian(x,y,dir){const paso=Math.sin(T*7+x+y)*0.08;
 const b=proj(x,y,0),s=b[3];
 ctx.beginPath();ctx.ellipse(b[0],b[1],s*0.34,s*0.15,0,0,7);
 ctx.fillStyle="rgba(4,20,10,.4)";ctx.fill();
 ctx.fillStyle="#7d7159"; // piernas de piedra del guardian
 ctx.fillRect(b[0]-s*0.2+paso*s,b[1]-s*0.42,s*0.16,s*0.42);
 ctx.fillRect(b[0]+s*0.05-paso*s,b[1]-s*0.42,s*0.16,s*0.42);
 ctx.fillStyle="#968a6c"; // torso tallado
 ctx.beginPath();ctx.moveTo(b[0]-s*0.3,b[1]-s*0.42);ctx.lineTo(b[0]-s*0.24,b[1]-s*0.98);
 ctx.lineTo(b[0]+s*0.24,b[1]-s*0.98);ctx.lineTo(b[0]+s*0.3,b[1]-s*0.42);
 ctx.closePath();ctx.fill();
 ctx.strokeStyle="#7d7159";ctx.lineWidth=Math.max(3,s*0.13); // brazos
 ctx.beginPath();ctx.moveTo(b[0]-s*0.26,b[1]-s*0.92);
 ctx.lineTo(b[0]-s*0.42,b[1]-s*0.5+paso*s);ctx.stroke();
 ctx.beginPath();ctx.moveTo(b[0]+s*0.26,b[1]-s*0.92);
 ctx.lineTo(b[0]+s*0.42,b[1]-s*0.5-paso*s);ctx.stroke();
 ctx.fillStyle="#a89a7c"; // cabeza del guardian con corona
 ctx.fillRect(b[0]-s*0.19,b[1]-s*1.34,s*0.38,s*0.38);
 ctx.beginPath();ctx.moveTo(b[0]-s*0.24,b[1]-s*1.34);ctx.lineTo(b[0],b[1]-s*1.58);
 ctx.lineTo(b[0]+s*0.24,b[1]-s*1.34);ctx.closePath();ctx.fill();
 const glow=0.65+0.35*Math.sin(T*4+x);
 ctx.fillStyle=`rgba(255,84,60,${glow})`; // ojos del guardian
 ctx.beginPath();ctx.arc(b[0]-s*0.09,b[1]-s*1.18,Math.max(2,s*0.045),0,7);ctx.fill();
 ctx.beginPath();ctx.arc(b[0]+s*0.09,b[1]-s*1.18,Math.max(2,s*0.045),0,7);ctx.fill();
 ctx.fillStyle="rgba(52,42,26,.9)";ctx.font=`${Math.max(10,s*0.3)}px serif`;
 ctx.textAlign="center";ctx.fillText("◉",b[0],b[1]-s*0.62);}
function exploradora(x,y,face){const b=proj(x,y,0),s=b[3];
 const paso=Math.sin(T*10)*0.1;
 ctx.beginPath();ctx.ellipse(b[0],b[1],s*0.3,s*0.13,0,0,7);
 ctx.fillStyle="rgba(4,20,10,.45)";ctx.fill(); // sombra
 ctx.strokeStyle="#3a4a3a";ctx.lineWidth=Math.max(3,s*0.13); // piernas en marcha
 ctx.beginPath();ctx.moveTo(b[0],b[1]-s*0.46);
 ctx.lineTo(b[0]-s*0.14+paso*s,b[1]);ctx.stroke();
 ctx.beginPath();ctx.moveTo(b[0],b[1]-s*0.46);
 ctx.lineTo(b[0]+s*0.14-paso*s,b[1]);ctx.stroke();
 ctx.fillStyle="#2a9d8f"; // camiseta de la exploradora
 ctx.beginPath();ctx.moveTo(b[0]-s*0.17,b[1]-s*0.46);ctx.lineTo(b[0]-s*0.15,b[1]-s*0.92);
 ctx.lineTo(b[0]+s*0.15,b[1]-s*0.92);ctx.lineTo(b[0]+s*0.17,b[1]-s*0.46);
 ctx.closePath();ctx.fill();
 ctx.fillStyle="#8a5a34"; // mochila
 ctx.fillRect(b[0]-s*0.3,b[1]-s*0.9,s*0.17,s*0.42);
 ctx.fillStyle="#c98a4b";ctx.fillRect(b[0]-s*0.3,b[1]-s*0.9,s*0.17,s*0.12);
 ctx.strokeStyle="#e8b08a";ctx.lineWidth=Math.max(2.6,s*0.1); // brazos
 ctx.beginPath();ctx.moveTo(b[0]-s*0.15,b[1]-s*0.86);
 ctx.lineTo(b[0]-s*0.3,b[1]-s*0.56-paso*s);ctx.stroke();
 const hx=b[0]+s*0.34,hy=b[1]-s*0.78; // mano con antorcha
 ctx.beginPath();ctx.moveTo(b[0]+s*0.15,b[1]-s*0.86);ctx.lineTo(hx,hy);ctx.stroke();
 ctx.strokeStyle="#5d4030";ctx.lineWidth=3;
 ctx.beginPath();ctx.moveTo(hx,hy+s*0.12);ctx.lineTo(hx+s*0.05,hy-s*0.24);ctx.stroke();
 const fl=1+Math.sin(T*12)*0.25;
 const halo=ctx.createRadialGradient(hx+s*0.05,hy-s*0.3,1,hx+s*0.05,hy-s*0.3,s*1.15*fl);
 halo.addColorStop(0,"rgba(255,200,100,.9)");halo.addColorStop(1,"transparent");
 ctx.fillStyle=halo;ctx.fillRect(hx-s*1.2,hy-s*1.5,s*2.4,s*2.4);
 ctx.beginPath();ctx.ellipse(hx+s*0.05,hy-s*0.32,s*0.09,s*0.17*fl,0.15,0,7);
 ctx.fillStyle="#ff9a3c";ctx.fill(); // llama en mano
 ctx.beginPath();ctx.ellipse(hx+s*0.05,hy-s*0.3,s*0.045,s*0.1*fl,0.15,0,7);
 ctx.fillStyle="#ffe9a8";ctx.fill();
 ctx.beginPath();ctx.arc(b[0],b[1]-s*1.08,s*0.17,0,7);
 ctx.fillStyle="#e8b08a";ctx.fill(); // cabeza
 ctx.strokeStyle="#4a2c1a";ctx.lineWidth=Math.max(3,s*0.12); // coleta
 ctx.beginPath();ctx.moveTo(b[0]-s*0.1,b[1]-s*1.2);
 ctx.quadraticCurveTo(b[0]-s*0.34,b[1]-s*1.02+paso*s,b[0]-s*0.3,b[1]-s*0.72);
 ctx.stroke();
 ctx.beginPath();ctx.arc(b[0],b[1]-s*1.16,s*0.175,Math.PI,0);
 ctx.fillStyle="#4a2c1a";ctx.fill(); // pelo
 ctx.fillStyle="#223"; // ojos mirando al tesoro
 ctx.beginPath();ctx.arc(b[0]+face*s*0.06,b[1]-s*1.08,Math.max(1.6,s*0.028),0,7);ctx.fill();}
function tesoro(x,y){const g=proj(x,y,0),gt=proj(x,y,7),s=g[3];
 const grad=ctx.createLinearGradient(g[0],g[1],gt[0],gt[1]);
 grad.addColorStop(0,"rgba(255,209,102,.85)");grad.addColorStop(1,"rgba(255,209,102,0)");
 ctx.fillStyle=grad;const wdt=s*(0.36+0.08*Math.sin(T*4));
 ctx.fillRect(g[0]-wdt/2,gt[1],wdt,g[1]-gt[1]); // columna de luz del tesoro
 ctx.beginPath();ctx.ellipse(g[0],g[1],s*0.58,s*0.28,0,0,7);
 ctx.strokeStyle="#ffd166";ctx.lineWidth=3;ctx.stroke();
 // cofre abierto con oro
 ctx.fillStyle="#6b4423";ctx.fillRect(g[0]-s*0.34,g[1]-s*0.34,s*0.68,s*0.34);
 ctx.fillStyle="#8a5a34";ctx.fillRect(g[0]-s*0.34,g[1]-s*0.4,s*0.68,s*0.1);
 ctx.save();ctx.translate(g[0]-s*0.34,g[1]-s*0.4);ctx.rotate(-0.7);
 ctx.fillStyle="#7a4e28";ctx.fillRect(0,-s*0.22,s*0.68,s*0.22);ctx.restore(); // tapa
 ctx.fillStyle="#ffd166"; // oro rebosando
 for(let i=0;i<9;i++){const h=cellHash(i,3);
  ctx.beginPath();ctx.arc(g[0]+(h%50-25)/50*s*0.55,g[1]-s*0.4-((h>>3)%14)/14*s*0.16,
   Math.max(2.4,s*0.07),0,7);ctx.fill();}
 ctx.fillStyle="#37e0b0"; // gema en el oro
 ctx.beginPath();ctx.moveTo(g[0],g[1]-s*0.72);ctx.lineTo(g[0]+s*0.1,g[1]-s*0.55);
 ctx.lineTo(g[0],g[1]-s*0.4);ctx.lineTo(g[0]-s*0.1,g[1]-s*0.55);
 ctx.closePath();ctx.fill();
 for(let i=0;i<10;i++){const a=T*1.6+i*Math.PI*2/10; // destellos
  const dx=g[0]+Math.cos(a)*s*0.55,dy=g[1]-s*0.5+Math.sin(a*2)*s*0.24;
  ctx.strokeStyle="rgba(255,230,150,.95)";ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(dx-5,dy);ctx.lineTo(dx+5,dy);
  ctx.moveTo(dx,dy-5);ctx.lineTo(dx,dy+5);ctx.stroke();}
 ctx.beginPath();ctx.arc(gt[0],gt[1]+8,7+2*Math.sin(T*4),0,7);
 ctx.fillStyle="#ffd166";ctx.fill();}
// ===== Estado vivo: demo en marcha al abrir =====
const LABELS=["cerca tesoro","progreso","choque muro","trampa","trampa cerca",
 "sendero","revisita","borde selva","selva","recto"];
const learner=new Learner();
for(let i=0;i<120;i++)runEpisode(learner.w,2000+i,0.2,learner); // infancia
let run=createRun(31000),epSeed=31000,episodios=120,llegadas=0,paused=false;
let agentXY=[run.pos[0]+0.5,run.pos[1]+0.5],trail=[],face=1;
const patrullas=[];for(let i=0;i<16;i++)patrullas.push(
 {lane:6*(i%4),t:(i*3.9)%N,dir:i%2,speed:0.8+(i%5)*0.2,guardian:i%2===1});
function weightsUI(){const el=document.getElementById("weights");el.innerHTML="";
 LABELS.forEach((n,i)=>{const v=learner.w[i],pct=Math.min(50,Math.abs(v)/11*50);
  const row=document.createElement("div");row.className="wrow";
  row.innerHTML=`<span>${n}</span><span class="bar"><em></em><i style="${
   v>=0?`left:50%;width:${pct}%`:`left:${50-pct}%;width:${pct}%`}"></i></span><b>${v.toFixed(2)}</b>`;
  el.appendChild(row);});}
function hud(){document.getElementById("hud").innerHTML=
 `Expedición <b>${episodios}</b> · tesoros <b>${llegadas}</b><br>`+
 `pasos ${run.steps} · tesoro a ${Math.abs(run.pos[0]-run.goal[0])+
  Math.abs(run.pos[1]-run.goal[1])} · pesos reescribiéndose`;}
function nextEpisode(){finishRun(run,learner);episodios++;
 if(run.success)llegadas++;epSeed++;run=createRun(epSeed);
 agentXY=[run.pos[0]+0.5,run.pos[1]+0.5];trail=[];weightsUI();hud();}
let stepAcc=0;
function tick(dt){T+=dt;if(autoCam&&!drag)yaw+=dt*0.05; // camara orbital
 for(const c of patrullas){c.t=(c.t+dt*c.speed*2)%N;} // patrullas en marcha
 if(paused)return;
 const speed=+document.getElementById("speed").value;
 stepAcc+=dt*speed*1.6;
 while(stepAcc>=1){stepAcc-=1;const antes=[...run.pos];stepRun(run,learner.w);
  if(run.pos[0]!==antes[0])face=run.pos[0]>antes[0]?1:-1;
  trail.push([...agentXY]);if(trail.length>40)trail.shift();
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
   if(isBuilding(x,y))templo(x,y);
   else if(!isRoad(x,y)&&x!==12){const h=cellHash(x,y)%10;
    if(h<3)arbolSelva(x,y);else if(h===3)palmera(x+0.5,y+0.5,0,1);}
   if(isRoad(x,y)&&x%6===0&&x!==12&&y%3===0)antorcha(x+0.1,y+0.5);
   if(isRoad(x,y)&&y%6===0&&x%3===1&&x!==12)antorcha(x+0.5,y+0.1);}});}
 for(const c of patrullas){const x=c.dir?c.t:c.lane+0.5,y=c.dir?c.lane+0.5:c.t;
  if(Math.round(x)===12)continue; // nadie patrulla el rio
  items.push({depth:proj(x,y,0)[2]+0.01,fn:()=>
   c.guardian?guardian(x,y,c.dir):trampaRodante(x,y,c.dir)});}
 items.push({depth:proj(run.goal[0]+0.5,run.goal[1]+0.5,0)[2]+0.02,
  fn:()=>tesoro(run.goal[0]+0.5,run.goal[1]+0.5)});
 items.push({depth:proj(agentXY[0],agentXY[1],0)[2]+0.03,fn:()=>{
  trail.forEach((p,i)=>{const q=proj(p[0],p[1],0.06);
   ctx.beginPath();ctx.ellipse(q[0],q[1],3+i*0.14,(3+i*0.14)*0.45,0,0,7);
   ctx.fillStyle=`rgba(60,44,26,${i/trail.length*0.4})`;ctx.fill();}); // huellas
  exploradora(agentXY[0],agentXY[1],face);}});
 items.sort((a,b)=>a.depth-b.depth).forEach(it=>it.fn());
 // niebla baja sobre la selva lejana
 const fog=ctx.createLinearGradient(0,H*0.4,0,H*0.8);
 fog.addColorStop(0,PAL[hora].fog+"0.36)");fog.addColorStop(1,PAL[hora].fog+"0)");
 ctx.fillStyle=fog;ctx.fillRect(0,H*0.4,W,H*0.4);
 for(let i=0;i<5;i++){const fy=H*0.55+i*36+Math.sin(T*0.4+i)*6; // bancos de niebla
  ctx.beginPath();ctx.ellipse((i*271+T*14)%(W+300)-150,fy,190,20,0,0,7);
  ctx.fillStyle=PAL[hora].fog+"0.16)";ctx.fill();}
 // mariposas
 for(let i=0;i<9;i++){const h=cellHash(i,55);
  const bx=(h%W)+Math.sin(T*0.9+i*2)*42,by=H*0.42+((h>>5)%(H*0.4))+Math.cos(T*1.7+i)*16;
  const ala=Math.abs(Math.sin(T*14+i))*7+2;
  ctx.fillStyle=["#ff7ab0","#ffd166","#57cc99","#6fc3e8"][i%4];
  ctx.beginPath();ctx.ellipse(bx-ala/2,by,ala/2,4.4,-0.5,0,7);ctx.fill();
  ctx.beginPath();ctx.ellipse(bx+ala/2,by,ala/2,4.4,0.5,0,7);ctx.fill();}
 // particulas de polen y luciernagas
 for(let i=0;i<80;i++){const h=cellHash(i,99);
  const px=(h%W)+Math.sin(T*0.7+i)*16,py=H*0.32+((h>>5)%(H*0.58))+Math.cos(T+i)*9;
  ctx.beginPath();ctx.arc(px,py,1.7,0,7);
  ctx.fillStyle=hora==="dia"?"rgba(255,250,210,.65)":"rgba(255,230,150,.85)";ctx.fill();}
 // vineta cinematografica y hojas en primer plano
 const vg=ctx.createRadialGradient(W/2,H/2,H*0.42,W/2,H/2,H*0.95);
 vg.addColorStop(0,"transparent");vg.addColorStop(1,"rgba(2,14,6,.55)");
 ctx.fillStyle=vg;ctx.fillRect(0,0,W,H);
 ctx.fillStyle="rgba(10,44,24,.85)";
 for(const [lx,ly,rot] of [[-30,-16,0.7],[W+24,-20,-0.7],[-36,H+18,2.4],[W+30,H+14,-2.4]])
  for(let i=0;i<5;i++){ctx.save();ctx.translate(lx,ly);ctx.rotate(rot+i*0.34);
   ctx.beginPath();ctx.ellipse(74,0,82,17,0,0,7);ctx.fill();ctx.restore();}}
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
path = os.path.join(HERE, "parche/docs/libro/mundo3d-aventura.html")
os.makedirs(os.path.dirname(path), exist_ok=True)
open(path, "w", encoding="utf-8").write(out)
print("pagina", len(out.encode()), "bytes")
