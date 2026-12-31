#!/usr/bin/env python3
"""Genera parche/docs/libro/piloto-logistica-3d.html (byte-identico)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
CORE = open("/home/hatch/workspace/weights-improvement/"
            "lateral-pilotos-categorias-web-20261231/core.js",
            encoding="utf-8").read()

HTML = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Piloto Logística 3D — el puerto que anticipa · WSP-Lang</title>
<style>
:root{color-scheme:dark;--bg:#070d18;--panel:#0e1a2c;--line:#24365a;
--txt:#eef4ff;--mut:#9db4d8;--acc:#39c2ff;--acc2:#ffb454}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);
font-family:system-ui,"Segoe UI",sans-serif;line-height:1.5}
.wrap{max-width:1120px;margin:0 auto;padding:1rem}
nav{display:flex;gap:1.2rem;flex-wrap:wrap;padding:.6rem 0}
nav a{color:var(--mut);text-decoration:none;font-weight:600}
nav a:hover{color:var(--acc)}
h1{font-size:clamp(1.6rem,4vw,2.6rem);margin:.4rem 0 .2rem}
.frase{font-size:clamp(1.05rem,2.6vw,1.5rem);font-weight:700;color:var(--acc2)}
.slogan{color:var(--mut);margin:.2rem 0 1rem}
canvas{width:100%;height:auto;display:block;border:1px solid var(--line);
border-radius:14px;background:#0a1626;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin-top:1rem}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);
border-radius:14px;padding:1rem}
.panel h2{margin:.1rem 0 .7rem;font-size:1.05rem}
label{display:grid;grid-template-columns:9.5rem 1fr 2.6rem;gap:.6rem;
align-items:center;margin:.45rem 0;color:var(--mut);font-size:.92rem}
input[type=range]{width:100%;accent-color:var(--acc)}
button{background:var(--acc);color:#04263b;border:0;border-radius:10px;
padding:.6rem 1rem;font-weight:700;cursor:pointer;margin-right:.5rem}
button.sec{background:transparent;color:var(--acc);
border:1px solid var(--acc)}
.gauge{height:20px;background:#122540;border-radius:10px;overflow:hidden;
border:1px solid var(--line)}
.gauge i{display:block;height:100%;width:0;background:linear-gradient(90deg,
#2ee6a8,#ffd166,#ff5c5c);transition:width .35s}
.big{font-size:1.9rem;font-weight:800}
.wrow{display:grid;grid-template-columns:9.5rem 1fr 3.4rem;gap:.6rem;
align-items:center;margin:.3rem 0;font-size:.9rem;color:var(--mut)}
.wbar{height:12px;background:#122540;border-radius:6px;position:relative}
.wbar i{position:absolute;top:0;height:100%;border-radius:6px}
table{width:100%;border-collapse:collapse;font-size:.92rem}
td,th{padding:.35rem .4rem;border-bottom:1px solid var(--line);text-align:right}
td:first-child,th:first-child{text-align:left}
.note{color:var(--mut);font-size:.9rem}
</style></head><body><div class="wrap">
<nav><a href="https://github.com/FiveTechSoft/weights">GitHub</a>
<span style="color:var(--mut)">Libro · Ejemplos en vivo · Pilotos</span></nav>
<h1>Piloto Logística 3D — el puerto que anticipa</h1>
<p class="frase">Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.</p>
<p class="slogan">Tecnología para mejorar la vida de todos · Arrastra para girar la cámara, rueda para acercar. La demo ya está en marcha: el modelo vive turnos del puerto y reescribe sus 7 pesos (14 bytes) delante de ti, sin entrenamiento costoso.</p>
<canvas id="cv" width="1080" height="600" aria-label="Puerto 3D en vivo"></canvas>
<div class="grid">
<section class="panel"><h2>El turno de hoy — mueve los rasgos</h2>
<div id="sliders"></div>
<p style="margin:.8rem 0 .3rem">Cuello de botella previsto</p>
<div class="gauge"><i id="gfill"></i></div>
<p><span class="big" id="pred">—</span> <span class="note" id="veredicto"></span></p>
<button id="vivir">Vivir 20 episodios</button>
<button id="pausa" class="sec">Pausar demo</button>
<p class="note" id="estado"></p></section>
<section class="panel"><h2>Pesos vivos (se reescriben al vivir)</h2>
<div id="pesos"></div>
<h2 style="margin-top:1rem">Sellado: 120 turnos nunca vividos</h2>
<table><tr><th>Brazo (14 bytes)</th><th>R²</th><th>Error</th></tr>
<tr><td>Modelo vivo WSP-Lang</td><td>0,990</td><td>0,014</td></tr>
<tr><td>Pesos revueltos</td><td>−0,666</td><td>0,179</td></tr>
<tr><td>Media estática</td><td>−0,014</td><td>0,140</td></tr>
<tr><td>Pesos cero</td><td>−7,709</td><td>0,469</td></tr></table>
<p class="note">Datos simulados declarados: ley lineal construida + ruido, rasgos dados. Mecanismo real medido; aún sin datos reales de un puerto. Las grúas mueven contenedores de verdad en la escena y su ritmo, los camiones, el viento y la noche obedecen a los rasgos y a la predicción.</p>
</section></div></div>
<script>
/*CORE-BEGIN*/__CORE__/*CORE-END*/
</script>
<script>
"use strict";
/* calidad:cielo nubes mar-olas reflejos barco puente gruas-sts
   spreader-mueve contenedores-corrugado camiones ruedas
   reach-stacker farolas faro-haz gaviotas viento noche-focos
   cola-barcos sombras niebla muelle demo-en-marcha */
var cfg=PILOTOS.logistica, rng=mulberry32(cfg.semilla), vida=[],
  pesos=new Array(7).fill(0), episodios=0, lotes=0;
var rasgos=[0.55,0.5,0.45,0.3,0.6,0.25];
var cv=document.getElementById("cv"), ctx=cv.getContext("2d");
var yaw=-0.55, pitch=0.42, zoom=1, drag=null, autoCam=true, t=0;
var demo=true;
function vivir(n){for(var i=0;i<n;i++){vida.push(episodio(cfg,rng));
  episodios++;if(episodios%20===0){pesos=ridge(vida,0.001);lotes++;}}
  pintarPesos();actualizar();}
function prediccion(){return predecir(pesos,rasgos);}
var sl=document.getElementById("sliders");
cfg.rasgos.forEach(function(nombre,i){
  var lab=document.createElement("label");
  lab.innerHTML="<span>"+nombre+"</span>";
  var inp=document.createElement("input");
  inp.type="range";inp.min=0;inp.max=100;inp.value=rasgos[i]*100;
  var val=document.createElement("span");val.textContent=rasgos[i].toFixed(2);
  inp.oninput=function(){rasgos[i]=inp.value/100;
    val.textContent=rasgos[i].toFixed(2);actualizar();};
  lab.appendChild(inp);lab.appendChild(val);sl.appendChild(lab);});
function pintarPesos(){
  var nombres=cfg.rasgos.concat(["Sesgo"]),html="";
  pesos.forEach(function(w,i){
    var pct=Math.min(50,Math.abs(w)*130),izq=w<0?50-pct:50;
    html+='<div class="wrow"><span>'+nombres[i]+'</span>'+
      '<div class="wbar"><i style="left:'+izq+'%;width:'+pct+'%;background:'+
      (w<0?"#ff7eb6":"#39c2ff")+'"></i></div><span>'+w.toFixed(3)+
      "</span></div>";});
  document.getElementById("pesos").innerHTML=html;}
function actualizar(){
  var p=prediccion();
  document.getElementById("gfill").style.width=(p*100)+"%";
  document.getElementById("pred").textContent=p.toFixed(2);
  document.getElementById("veredicto").textContent=
    p<0.4?"— puerto fluido":p<0.65?"— tensión en el muelle":
    "— cuello de botella: refuerza grúas y turnos";
  document.getElementById("estado").textContent=
    "Episodios vividos: "+episodios+" · reescrituras de pesos: "+lotes+
    " · modelo de 14 bytes · demo en marcha: "+(demo?"sí":"pausada");}
document.getElementById("vivir").onclick=function(){vivir(20);};
document.getElementById("pausa").onclick=function(){
  demo=!demo;this.textContent=demo?"Pausar demo":"Reanudar demo";
  actualizar();};
cv.addEventListener("pointerdown",function(e){drag=[e.clientX,e.clientY];
  autoCam=false;cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointermove",function(e){if(!drag)return;
  yaw+=(e.clientX-drag[0])*0.006;
  pitch=Math.max(0.12,Math.min(1.1,pitch+(e.clientY-drag[1])*0.005));
  drag=[e.clientX,e.clientY];});
cv.addEventListener("pointerup",function(){drag=null;});
cv.addEventListener("wheel",function(e){e.preventDefault();
  zoom=Math.max(0.6,Math.min(1.9,zoom*(e.deltaY<0?1.08:0.93)));},
  {passive:false});

/* ---------- proyeccion 3D propia ---------- */
var W=1080,H=600;
function proj(x,y,z){
  var cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  var X=x*cy-z*sy, Z=x*sy+z*cy, Y=y*cp-Z*sp, D=Z*cp+y*sp+95;
  var s=820*zoom/D;
  return [W/2+X*s, H*0.62-Y*s, D];}
var caras=[];
function cara(pts,fill,extra){var d=0,p=pts.map(function(q){
  var r=proj(q[0],q[1],q[2]);d+=r[2];return r;});
  caras.push({p:p,d:d/pts.length,fill:fill,extra:extra||null});}
function shade(hex,f){var n=parseInt(hex.slice(1),16),
  r=Math.min(255,((n>>16)&255)*f),g=Math.min(255,((n>>8)&255)*f),
  b=Math.min(255,(n&255)*f);
  return "rgb("+(r|0)+","+(g|0)+","+(b|0)+")";}
function caja(x,y,z,w,h,d,col,extra){
  var x2=x+w,y2=y+h,z2=z+d;
  cara([[x,y2,z],[x2,y2,z],[x2,y2,z2],[x,y2,z2]],shade(col,1.18),extra);
  cara([[x,y,z2],[x2,y,z2],[x2,y2,z2],[x,y2,z2]],shade(col,0.92),extra);
  cara([[x2,y,z],[x2,y,z2],[x2,y2,z2],[x2,y2,z]],shade(col,0.72),extra);
  cara([[x,y,z],[x,y,z2],[x,y2,z2],[x,y2,z]],shade(col,0.82),extra);
  cara([[x,y,z],[x2,y,z],[x2,y2,z],[x,y2,z]],shade(col,0.6),extra);}
function viga(x1,y1,z1,x2,y2,z2,grosor,col){
  var dx=x2-x1,dy=y2-y1,dz=z2-z1,L=Math.sqrt(dx*dx+dy*dy+dz*dz)||1;
  var nx=-dz/L*grosor,nz=dx/L*grosor;
  cara([[x1-nx,y1,z1-nz],[x1+nx,y1,z1+nz],[x2+nx,y2,z2+nz],
        [x2-nx,y2,z2-nz]],shade(col,1.05));
  cara([[x1,y1-grosor,z1],[x1,y1+grosor,z1],[x2,y2+grosor,z2],
        [x2,y2-grosor,z2]],shade(col,0.8));}
var COLORES=["#d64541","#2471a3","#229954","#ca6f1e","#7d3c98",
  "#b03a2e","#148f77","#b7950b","#2e86c1","#935116"];
function contenedor(x,y,z,dir,col){
  /* dir 0: largo en x ; dir 1: largo en z. Corrugado en cara frontal */
  var w=dir?2.4:6,d=dir?6:2.4;
  caja(x,y,z,w,2.5,d,col,{corr:[x,y,z,w,2.5,d,dir]});}
function sombra(x,z,rx,rz){
  var p=proj(x,0.06,z),p2=proj(x+rx,0.06,z+rz);
  ctx.fillStyle="rgba(0,0,0,0.30)";ctx.beginPath();
  ctx.ellipse(p[0],p[1],Math.max(4,Math.abs(p2[0]-p[0])),
    Math.max(2,Math.abs(p2[1]-p[1])*0.7+3),0,0,7);ctx.fill();}

/* ---------- escena ---------- */
function dibujar(){
  t+=0.016;
  if(autoCam)yaw=-0.55+Math.sin(t*0.07)*0.16;
  var cong=prediccion(), noche=rasgos[5], viento=rasgos[3];
  /* cielo atardecer -> noche segun turno */
  var g=ctx.createLinearGradient(0,0,0,H*0.66);
  g.addColorStop(0,shade("#2b4a7a",1-noche*0.75));
  g.addColorStop(0.55,shade("#7d6a9e",1-noche*0.7));
  g.addColorStop(1,shade("#f2a65a",1-noche*0.65));
  ctx.fillStyle=g;ctx.fillRect(0,0,W,H);
  /* sol bajo + halo */
  var sol=proj(-55,10+noche*-4,-120);
  var hg=ctx.createRadialGradient(sol[0],sol[1],4,sol[0],sol[1],150);
  hg.addColorStop(0,"rgba(255,190,90,"+(0.85-noche*0.7)+")");
  hg.addColorStop(1,"rgba(255,190,90,0)");
  ctx.fillStyle=hg;ctx.fillRect(sol[0]-160,sol[1]-160,320,320);
  ctx.fillStyle="rgba(255,214,140,"+(0.95-noche*0.85)+")";
  ctx.beginPath();ctx.arc(sol[0],sol[1],17,0,7);ctx.fill();
  if(noche>0.25){ctx.fillStyle="rgba(255,255,240,"+(noche*0.9)+")";
    for(var s=0;s<70;s++){var sx=(s*173)%W,sy=(s*97)%230;
      ctx.fillRect(sx,sy,1.6,1.6);}}
  /* nubes en deriva con viento */
  ctx.fillStyle="rgba(255,220,200,"+(0.35-noche*0.2)+")";
  for(var c=0;c<7;c++){var cx=((c*211+t*(4+viento*22))%(W+260))-130,
      cy2=36+c*26;
    ctx.beginPath();ctx.ellipse(cx,cy2,72,13,0,0,7);
    ctx.ellipse(cx+42,cy2+5,52,10,0,0,7);ctx.fill();}
  /* montanas + skyline con niebla */
  ctx.fillStyle="rgba(52,64,102,"+(0.75-noche*0.3)+")";
  ctx.beginPath();ctx.moveTo(0,H*0.55);
  for(var m=0;m<=12;m++)ctx.lineTo(m*W/12,H*0.55-((m*53)%70)-18);
  ctx.lineTo(W,H*0.62);ctx.lineTo(0,H*0.62);ctx.fill();
  ctx.fillStyle="rgba(190,205,235,0.20)";ctx.fillRect(0,H*0.5,W,H*0.14);
  caras=[];
  /* mar */
  cara([[-95,-0.4,-95],[95,-0.4,-95],[95,-0.4,-7],[-95,-0.4,-7]],
    shade("#17557e",1-noche*0.55));
  /* muelle y explanada */
  caja(-52,-1.2,-7,104,1.2,9,"#5d6d7e");
  caja(-52,0,2,104,0.12,26,"#4a5568");
  /* carretera del muelle */
  cara([[-52,0.16,3.4],[52,0.16,3.4],[52,0.16,7.6],[-52,0.16,7.6]],
    "#2f3742");
  /* barcos en espera en el horizonte segun rasgo */
  var espera=Math.round(rasgos[0]*4);
  for(var b=0;b<espera;b++){var bx=-62+b*34+Math.sin(t*0.3+b)*1.5;
    caja(bx,0,-72-b*6,17,2.2,4,"#33415c");
    caja(bx+12,2.2,-71.4-b*6,3,3.4,2.8,"#8fa3bf");
    for(var k=0;k<4;k++)contenedor(bx+1+k*3.2,2.2,-71.6-b*6,1,
      COLORES[(b+k)%10]);}
  /* barco principal: balanceo con viento */
  var bob=Math.sin(t*0.7)*0.16*(0.4+viento),escora=Math.sin(t*0.5)*0.3*viento;
  var sy2=bob;
  cara([[-30,sy2,-19],[24,sy2,-19],[31,sy2+2.4,-15.5],[24,sy2+3.4,-12],
        [-30,sy2+3.4,-12]],shade("#27354d",1-noche*0.3));
  cara([[-30,sy2,-19],[24,sy2,-19],[31,sy2+2.4,-15.5],[24,sy2,-12],
        [-30,sy2,-12]],"#8e2f26");
  caja(-29,sy2+3.4,-18.6,55,0.5,6.2,"#3d4c63");
  /* superestructura puente + chimenea */
  caja(-28.5,sy2+3.9,-18.2,5,9,5.4,"#dfe6ee");
  for(var f=0;f<4;f++)caja(-28.4,sy2+5+f*2,-12.75,4.8,0.9,0.12,
    noche>0.4?"#ffd98a":"#7fb6d9");
  caja(-27.6,sy2+12.9,-17.6,3.2,2.6,3.4,"#c0392b");
  caja(-27.6,sy2+14.6,-17.6,3.2,0.9,3.4,"#1c1c22");
  /* contenedores en cubierta */
  for(var i=0;i<8;i++)for(var j=0;j<3;j++){
    var alt=2+((i*7+j*3)%3);
    for(var a=0;a<alt;a++)
      contenedor(-21+i*6.3+escora*a,sy2+3.9+a*2.5,-18.3+j*2.55,0,
        COLORES[(i*3+j+a)%10]);}
  /* pilas en explanada segun contenedores */
  var pilas=4+Math.round(rasgos[4]*8);
  for(var p2=0;p2<pilas;p2++){
    var px=-46+(p2%6)*15.5,pz=13+Math.floor(p2/6)*7.5,
        hh=1+((p2*5)%4);
    for(var a2=0;a2<hh;a2++)
      contenedor(px,a2*2.5,pz,0,COLORES[(p2*2+a2)%10]);}
  /* gruas STS: spreader mueve contenedor barco<->muelle */
  var ritmo=0.55+rasgos[2]*0.9;
  [-17,0,17].forEach(function(gx,gi){
    var col="#e8eef4";
    [[-4.6,-3.4],[4.6,-3.4],[-4.6,2.6],[4.6,2.6]].forEach(function(o){
      viga(gx+o[0],0,o[1],gx+o[0],21,o[1],0.42,col);});
    viga(gx-5.4,21,-3.4,gx+5.4,21,-3.4,0.5,col);
    viga(gx-5.4,21,2.6,gx+5.4,21,2.6,0.5,col);
    viga(gx,21.6,-19,gx,21.6,4.5,0.55,"#f5b041");
    viga(gx,26,-0.5,gx,21.6,-19,0.13,"#cfd8e3");
    viga(gx,26,-0.5,gx,21.6,4.5,0.13,"#cfd8e3");
    viga(gx,21,-0.5,gx,26,-0.5,0.4,col);
    viga(gx-5,10.5,-3.4,gx+5,10.5,-3.4,0.22,col);
    viga(gx-5,0,-3.4,gx+5,10.5,-3.4,0.15,col);
    viga(gx+5,0,-3.4,gx-5,10.5,-3.4,0.15,col);
    /* ciclo: 0 baja al barco,1 sube,2 viaja,3 baja,4 sube,5 vuelve */
    var cyc=((t*ritmo*0.14)+gi*0.37)%1, tz, ty;
    if(cyc<0.18){tz=-15.5;ty=20.6-(cyc/0.18)*11;}
    else if(cyc<0.36){tz=-15.5;ty=9.6+((cyc-0.18)/0.18)*11;}
    else if(cyc<0.55){tz=-15.5+((cyc-0.36)/0.19)*20;ty=20.6;}
    else if(cyc<0.72){tz=4.5;ty=20.6-((cyc-0.55)/0.17)*16.5;}
    else if(cyc<0.86){tz=4.5;ty=4.1+((cyc-0.72)/0.14)*16.5;}
    else{tz=4.5-((cyc-0.86)/0.14)*20;ty=20.6;}
    caja(gx-1.1,20.2,tz-1.1,2.2,1.5,2.2,"#2c3e50");
    viga(gx-2.6,20.2,tz,gx-2.6,ty,tz,0.07,"#1a1a1a");
    viga(gx+2.6,20.2,tz,gx+2.6,ty,tz,0.07,"#1a1a1a");
    caja(gx-3.1,ty-0.45,tz-1.25,6.2,0.45,2.5,"#f39c12");
    if(cyc>=0.18&&cyc<0.72)
      contenedor(gx-3,ty-2.95,tz-1.2,0,COLORES[(gi*3+2)%10]);
    /* foco de grua de noche */
    if(noche>0.3){var fp=proj(gx,21,tz);
      var fg=ctx.createRadialGradient(fp[0],fp[1],2,fp[0],fp[1],90);
      fg.addColorStop(0,"rgba(255,220,150,"+(noche*0.5)+")");
      fg.addColorStop(1,"rgba(255,220,150,0)");
      ctx.fillStyle=fg;ctx.fillRect(fp[0]-95,fp[1]-95,190,190);}
  });
  /* camiones segun camiones + congestion */
  var ncam=2+Math.round(rasgos[1]*5),vel=7-cong*4.5;
  for(var c2=0;c2<ncam;c2++){
    var dir=c2%2?1:-1,lane=dir>0?4.6:6.4;
    var tx=(((t*vel*dir)+c2*23)%116+116)%116-58;
    if(dir<0)tx=-tx;
    caja(tx,0.85,lane-1,2.6,1.9,2,"#eef2f6");
    caja(tx+(dir>0?1.9:-0.7),1.15,lane-0.9,0.8,1.1,1.8,"#7fb6d9");
    contenedor(tx+(dir>0?-6.4:2.8),0.95,lane-1.1,0,COLORES[c2%10]);
    [[tx+0.5],[tx+2.1],[tx+(dir>0?-5.4:7.6)]].forEach(function(wx){
      var wp=proj(wx[0],0.45,lane+1.05);
      ctx.fillStyle="#14181f";ctx.beginPath();
      ctx.arc(wp[0],wp[1],Math.max(2,wp[2]*0.09),0,7);ctx.fill();
      ctx.strokeStyle="#9db4d8";ctx.beginPath();
      var ang=t*vel*2;
      ctx.moveTo(wp[0],wp[1]);
      ctx.lineTo(wp[0]+Math.cos(ang)*wp[2]*0.09,
                 wp[1]+Math.sin(ang)*wp[2]*0.09);ctx.stroke();});
    if(noche>0.3){var hp=proj(tx+(dir>0?2.7:-0.1),1,lane);
      ctx.fillStyle="rgba(255,230,160,"+(noche*0.35)+")";
      ctx.beginPath();ctx.moveTo(hp[0],hp[1]);
      ctx.lineTo(hp[0]+dir*70,hp[1]+16);
      ctx.lineTo(hp[0]+dir*70,hp[1]+30);ctx.fill();}
  }
  /* reach stacker */
  var rx=26+Math.sin(t*0.22)*7;
  caja(rx,0.8,10.5,5.5,1.8,2.6,"#f39c12");
  caja(rx+3.6,2.6,11,1.7,1.9,2,"#2c3e50");
  viga(rx+4.6,3.4,11.8,rx-3.4,8.6,11.8,0.34,"#e67e22");
  contenedor(rx-6.4,5.6,10.6,0,"#2471a3");
  /* farolas */
  for(var l=0;l<6;l++){var lx=-45+l*18;
    viga(lx,0,1.6,lx,7.5,1.6,0.13,"#aebfd4");
    viga(lx,7.5,1.6,lx,7.9,3.1,0.11,"#aebfd4");
    if(noche>0.2){var lp=proj(lx,7.9,3.1);
      var lg=ctx.createRadialGradient(lp[0],lp[1],1,lp[0],lp[1],55);
      lg.addColorStop(0,"rgba(255,214,140,"+(noche*0.85)+")");
      lg.addColorStop(1,"rgba(255,214,140,0)");
      ctx.fillStyle=lg;ctx.fillRect(lp[0]-58,lp[1]-58,116,116);}}
  /* bollards y defensas del muelle */
  for(var bo=0;bo<9;bo++){caja(-44+bo*11,0,-6.4,0.7,0.9,0.7,"#22262e");
    caja(-44+bo*11,-1.1,-7.25,1.4,1.1,0.3,"#15181d");}
  /* faro en el espigon + haz giratorio */
  caja(47,-0.5,-26,10,1,4,"#4a5568");
  for(var fb=0;fb<5;fb++)
    caja(50.6,fb*2.4,-25.2,1.9,2.4,1.9,fb%2?"#c0392b":"#eef2f6");
  caja(50.4,12,-25.4,2.3,1.6,2.3,"#2c3e50");
  var haz=proj(51.5,12.8,-24.3),ang2=t*0.55;
  ctx.fillStyle="rgba(255,240,180,"+(0.10+noche*0.30)+")";
  ctx.beginPath();ctx.moveTo(haz[0],haz[1]);
  ctx.lineTo(haz[0]+Math.cos(ang2)*330,haz[1]+Math.sin(ang2)*46-26);
  ctx.lineTo(haz[0]+Math.cos(ang2)*330,haz[1]+Math.sin(ang2)*46+26);
  ctx.fill();
  /* banderas segun viento */
  [-38,38].forEach(function(fx,fi){
    viga(fx,0,0.6,fx,10,0.6,0.09,"#dfe6ee");
    var onda=Math.sin(t*(3+viento*9)+fi)*0.5*(0.3+viento);
    cara([[fx,10,0.6],[fx+3.4,9.6+onda,0.6],[fx+3.4,8.6+onda,0.6],
          [fx,8.9,0.6]],fi?"#f5b041":"#39c2ff");});
  /* pintar caras ordenadas por profundidad */
  caras.sort(function(a,b){return b.d-a.d;});
  caras.forEach(function(f){
    ctx.fillStyle=f.fill;ctx.beginPath();
    f.p.forEach(function(q,i){i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]);});
    ctx.closePath();ctx.fill();
    ctx.strokeStyle="rgba(8,14,24,0.35)";ctx.lineWidth=1;ctx.stroke();
    if(f.extra&&f.extra.corr){
      var cc=f.extra.corr;
      ctx.strokeStyle="rgba(0,0,0,0.28)";
      for(var v=1;v<7;v++){var fr=v/7,a,b;
        if(cc[6]===0){a=proj(cc[0]+cc[3]*fr,cc[1],cc[2]+cc[5]);
          b=proj(cc[0]+cc[3]*fr,cc[1]+cc[4],cc[2]+cc[5]);}
        else{a=proj(cc[0]+cc[3],cc[1],cc[2]+cc[5]*fr);
          b=proj(cc[0]+cc[3],cc[1]+cc[4],cc[2]+cc[5]*fr);}
        ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);
        ctx.stroke();}}});
  /* olas y reflejos sobre el mar */
  ctx.lineWidth=1.4;
  for(var w2=0;w2<46;w2++){
    var wz=-10-(w2%9)*8.5,wx=-85+((w2*37+t*(3+viento*14))%170);
    var p1=proj(wx,-0.25,wz),p2=proj(wx+3.5+viento*3,-0.25,wz);
    ctx.strokeStyle="rgba(190,225,255,"+(0.20+viento*0.35)+")";
    ctx.beginPath();ctx.moveTo(p1[0],p1[1]);
    ctx.quadraticCurveTo((p1[0]+p2[0])/2,p1[1]-2-viento*3,p2[0],p2[1]);
    ctx.stroke();}
  for(var rf=0;rf<26;rf++){
    var rp=proj(-46+rf*3.7+Math.sin(t*2+rf)*0.7,-0.2,-9.5-(rf%4)*2.2);
    ctx.strokeStyle="rgba(255,190,110,"+(0.30-noche*0.1)+")";
    ctx.beginPath();ctx.moveTo(rp[0]-7,rp[1]);ctx.lineTo(rp[0]+7,rp[1]);
    ctx.stroke();}
  /* marcas viales */
  ctx.strokeStyle="rgba(255,255,255,0.55)";ctx.setLineDash([8,7]);
  var r1=proj(-52,0.2,5.5),r2=proj(52,0.2,5.5);
  ctx.beginPath();ctx.moveTo(r1[0],r1[1]);ctx.lineTo(r2[0],r2[1]);
  ctx.stroke();ctx.setLineDash([]);
  /* gaviotas */
  ctx.strokeStyle="rgba(255,255,255,"+(0.85-noche*0.5)+")";
  ctx.lineWidth=2;
  for(var gv=0;gv<7;gv++){
    var gx2=((gv*149+t*(16+viento*26))%(W+120))-60,
        gy=64+gv*17+Math.sin(t*1.4+gv)*7,fl=Math.sin(t*7+gv*2)*5;
    ctx.beginPath();ctx.moveTo(gx2-9,gy-fl);
    ctx.quadraticCurveTo(gx2,gy+3,gx2,gy);
    ctx.quadraticCurveTo(gx2,gy+3,gx2+9,gy-fl);ctx.stroke();}
  /* velo de noche */
  if(noche>0.05){ctx.fillStyle="rgba(4,8,24,"+(noche*0.34)+")";
    ctx.fillRect(0,0,W,H);}
  requestAnimationFrame(dibujar);}
vivir(60);
setInterval(function(){if(demo)vivir(1);},420);
requestAnimationFrame(dibujar);
</script></body></html>
"""

out = HTML.replace("__CORE__", CORE)
dest = os.path.join(HERE, "parche/docs/libro/piloto-logistica-3d.html")
os.makedirs(os.path.dirname(dest), exist_ok=True)
open(dest, "w", encoding="utf-8").write(out)
print(dest, len(out.encode()))
