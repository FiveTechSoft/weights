#!/usr/bin/env python3
"""Genera parche/docs/libro/piloto-movilidad-3d.html: escena 3D
propia (canvas, sin red ni librerias) con el mismo nucleo de
aprendizaje del piloto de movilidad ya medido (core.js de
lateral-pilotos-categorias-web-20261231, verbatim entre
marcadores CORE-BEGIN/CORE-END). Regeneracion byte-identica."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = open(os.path.join(
    HERE, "..", "lateral-pilotos-categorias-web-20261231", "core.js"),
    encoding="utf-8").read()

HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Piloto Movilidad 3D — el corredor que aprende · WSP-Lang</title>
<style>
:root{color-scheme:dark;--bg:#070b16;--panel:#0e1628;--line:#22335c;
--txt:#eef2ff;--mut:#9fb0d8;--acc:#ff7eb6;--acc2:#7c5cff;--ok:#2ee6a8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);
font-family:system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.55}
.wrap{max-width:1120px;margin:0 auto;padding:1rem}
nav{display:flex;gap:1.1rem;flex-wrap:wrap;padding:.6rem 0}
nav a{color:var(--mut);text-decoration:none;font-weight:600}
nav a:hover{color:var(--txt)}
.hero{border:1px solid var(--line);border-radius:20px;padding:1.6rem;
background:radial-gradient(900px 320px at 15% -10%,#3b2a7a 0,transparent 60%),
radial-gradient(700px 300px at 95% 0,#7a2450 0,transparent 55%),var(--panel)}
.kicker{letter-spacing:.14em;text-transform:uppercase;color:var(--acc);
font-weight:800;font-size:.78rem;margin:0}
h1{font-size:clamp(1.7rem,4.5vw,2.7rem);margin:.35rem 0;line-height:1.12}
.lead{color:var(--mut);max-width:62ch;margin:.4rem 0}
.frase{font-size:1.12rem;font-weight:700;margin:.9rem 0 0}
.slogan{color:var(--acc);font-weight:800;margin:.2rem 0 0}
.stage{position:relative;margin-top:1rem;border:1px solid var(--line);
border-radius:20px;overflow:hidden;background:#05070f}
canvas{display:block;width:100%;height:auto;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.hud{position:absolute;left:14px;top:12px;background:rgba(5,8,18,.72);
border:1px solid var(--line);border-radius:14px;padding:.6rem .9rem;
backdrop-filter:blur(4px)}
.hud b{font-size:1.5rem}.hud span{display:block;color:var(--mut);
font-size:.8rem}
.hint{position:absolute;right:14px;bottom:10px;color:#cdd8ff;
background:rgba(5,8,18,.6);border-radius:999px;padding:.25rem .8rem;
font-size:.8rem}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:1rem;margin-top:1rem}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);
border-radius:18px;padding:1.1rem 1.2rem}
h2{margin:.1rem 0 .7rem;font-size:1.15rem}
label{display:flex;justify-content:space-between;gap:1rem;margin:.55rem 0 .15rem;
color:var(--mut);font-weight:600}
input[type=range]{width:100%;accent-color:var(--acc)}
button{background:linear-gradient(135deg,var(--acc),var(--acc2));color:#fff;
border:0;border-radius:12px;padding:.75rem 1.15rem;font-size:1rem;
font-weight:800;cursor:pointer;margin:.4rem .4rem 0 0}
button.ghost{background:transparent;border:1px solid var(--line);color:var(--txt)}
.barra{height:12px;background:#1a2747;border-radius:6px;margin:2px 0 8px;
overflow:hidden}.barra i{display:block;height:100%;border-radius:6px;
background:linear-gradient(90deg,var(--acc2),var(--acc));transition:width .5s}
.peso{display:flex;justify-content:space-between;color:var(--mut);
font-size:.9rem}.peso b{color:var(--txt);font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:.45rem .5rem;text-align:left}
th{color:var(--mut)} .win{color:var(--ok);font-weight:800}
.nota{color:var(--mut)} code{background:#16223f;padding:.1rem .4rem;border-radius:6px}
</style>
</head>
<body>
<div class="wrap">
<nav><a href="index.html">Libro</a><a href="en-vivo.html">Ejemplos en vivo</a>
<a href="ejemplos.html">Probar online</a>
<a href="https://github.com/FiveTechSoft/weights">GitHub</a></nav>
<section class="hero">
<p class="kicker">Piloto en vivo · Movilidad 3D</p>
<h1>El corredor que aprende</h1>
<p class="lead">Una ciudad en 3D que respira: mueve la hora punta, la lluvia o
las obras y mira cómo cambia el tráfico. El modelo que predice la congestión
no viene entrenado de fábrica: nace aquí, vive episodios y reescribe sus
7 pesos (14 bytes) con una fórmula cerrada, sin gradientes ni hardware costoso.</p>
<p class="frase">Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.</p>
<p class="slogan">Tecnología para mejorar la vida de todos</p>
</section>

<div class="stage">
<canvas id="escena" width="1120" height="560" aria-label="Corredor urbano 3D con tráfico en vivo"></canvas>
<div class="hud"><span>Congestión predicha</span><b id="pred">—</b>
<span id="estado">0 episodios vividos · pesos a cero</span></div>
<div class="hint">Arrastra para girar la cámara</div>
</div>

<div class="grid">
<section class="panel">
<h2>Rasgos de hoy (muévelos y mira la ciudad)</h2>
<div id="rasgos"></div>
<button id="vivir">Vivir 20 episodios y reescribir pesos</button>
<button id="auto" class="ghost">Vivir en automático</button>
<button id="reiniciar" class="ghost">Reiniciar</button>
<p class="nota">Cada lote de 20 episodios reescribe los pesos delante de ti:
las barras se mueven y la predicción se afina. Datos simulados declarados
(la ley oculta y el ruido están en el código de esta página); lo que se
demuestra es el mecanismo, medido abajo en sellado contra controles.</p>
</section>
<section class="panel">
<h2>Pesos del modelo vivo (14 bytes)</h2>
<div id="pesos"></div>
<h2 style="margin-top:1.2rem">Hechos: prueba sellada</h2>
<p class="nota">120 episodios nunca vividos, a igual coste de bytes:</p>
<table>
<tr><th>Modelo</th><th>R² sellado</th><th>Error medio</th></tr>
<tr><td class="win">Aprendiz WSP-Lang vivo</td><td class="win">0,986</td><td>0,015</td></tr>
<tr><td>Pesos revueltos (mismos bytes)</td><td>0,538</td><td>0,079</td></tr>
<tr><td>Predecir la media (estático)</td><td>−0,057</td><td>0,129</td></tr>
<tr><td>Pesos cero</td><td>−8,609</td><td>0,438</td></tr>
</table>
<p class="nota">Reprodúcelo: <code>python3 examples/pilotos_categorias.py --quick</code>.
Límites honestos: ley lineal construida, rasgos dados, datos simulados;
no afirma resultados reales de calle. El paso al mundo real es el piloto
con datos reales, medido con la misma puerta.</p>
</section>
</div>
</div>
<script>
/*CORE-BEGIN*/
__CORE__
/*CORE-END*/
"use strict";
var cfg=PILOTOS.movilidad;
var rasgosEl=document.getElementById("rasgos");
var sliders=cfg.rasgos.map(function(nombre,i){
  var lab=document.createElement("label");
  lab.innerHTML="<span>"+nombre+"</span><span id='rv"+i+"'></span>";
  var inp=document.createElement("input");
  inp.type="range";inp.min=0;inp.max=100;inp.value=[70,25,30,20,55,35][i];
  inp.setAttribute("aria-label",nombre);
  rasgosEl.appendChild(lab);rasgosEl.appendChild(inp);
  inp.addEventListener("input",actualizar);
  return inp;});
function rasgosHoy(){return sliders.map(function(s){return s.value/100;});}
var w=new Array(7).fill(0),vida=[],rng=mulberry32(cfg.semilla),vividos=0;
var pesosEl=document.getElementById("pesos");
function pintarPesos(){
  var nombres=cfg.rasgos.concat(["Sesgo"]),html="";
  for(var i=0;i<7;i++){
    var pct=Math.min(100,Math.abs(w[i])*220);
    html+="<div class='peso'><span>"+nombres[i]+"</span><b>"+
      w[i].toFixed(3)+"</b></div><div class='barra'><i style='width:"+
      pct+"%'></i></div>";}
  pesosEl.innerHTML=html;}
function actualizar(){
  var x=rasgosHoy();
  x.forEach(function(v,i){
    document.getElementById("rv"+i).textContent=Math.round(v*100)+"%";});
  var p=predecir(w,x);
  document.getElementById("pred").textContent=Math.round(p*100)+"%";
  congestion=p;}
var congestion=0;
function vivir(){
  for(var i=0;i<20;i++)vida.push(episodio(cfg,rng));
  vividos+=20;w=ridge(vida,0.001);
  document.getElementById("estado").textContent=
    vividos+" episodios vividos · pesos reescritos";
  pintarPesos();actualizar();}
document.getElementById("vivir").addEventListener("click",vivir);
var autoTimer=null;
document.getElementById("auto").addEventListener("click",function(){
  if(autoTimer){clearInterval(autoTimer);autoTimer=null;
    this.textContent="Vivir en automático";}
  else{autoTimer=setInterval(vivir,900);
    this.textContent="Parar automático";}});
document.getElementById("reiniciar").addEventListener("click",function(){
  w=new Array(7).fill(0);vida=[];vividos=0;rng=mulberry32(cfg.semilla);
  document.getElementById("estado").textContent=
    "0 episodios vividos · pesos a cero";
  pintarPesos();actualizar();});
pintarPesos();actualizar();

/* ---------- Escena 3D propia: proyeccion con yaw/pitch ---------- */
var cv=document.getElementById("escena"),ctx=cv.getContext("2d");
var yaw=-0.32,pitch=0.42,arrastrando=false,px=0,py=0,tocado=false;
cv.addEventListener("pointerdown",function(e){arrastrando=true;tocado=true;
  px=e.clientX;py=e.clientY;cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointermove",function(e){if(!arrastrando)return;
  yaw+=(e.clientX-px)*0.005;pitch+=(e.clientY-py)*0.004;
  pitch=Math.max(0.12,Math.min(1.1,pitch));px=e.clientX;py=e.clientY;});
cv.addEventListener("pointerup",function(){arrastrando=false;});
function proj(x,y,z){
  var cy=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  var X=x*cy-z*sy,Z=x*sy+z*cy,Y=y*cp-Z*sp,Z2=y*sp+Z*cp;
  var d=95,f=900/(d+Z2);
  return[cv.width/2+X*f*7.2,cv.height*0.62-Y*f*7.2,Z2,f];}
function poly(pts,color){ctx.fillStyle=color;ctx.beginPath();
  pts.forEach(function(p,i){if(i)ctx.lineTo(p[0],p[1]);else ctx.moveTo(p[0],p[1]);});
  ctx.closePath();ctx.fill();}
var caras=[];
function caja(x,y,z,dx,dy,dz,colores){
  var v=[[x,y,z],[x+dx,y,z],[x+dx,y,z+dz],[x,y,z+dz],
         [x,y+dy,z],[x+dx,y+dy,z],[x+dx,y+dy,z+dz],[x,y+dy,z+dz]];
  var idx=[[4,5,6,7,0],[0,1,5,4,1],[1,2,6,5,2],[2,3,7,6,3],[3,0,4,7,4]];
  idx.forEach(function(f){
    var pts=f.slice(0,4).map(function(i){return proj(v[i][0],v[i][1],v[i][2]);});
    var zmed=pts.reduce(function(s,p){return s+p[2];},0)/4;
    caras.push({z:zmed,pts:pts,color:colores[f[4]]});});}
function sombra(x,y,z,dx,dz,color){
  var pts=[[x,y,z],[x+dx,y,z],[x+dx,y,z+dz],[x,y,z+dz]].map(
    function(p){return proj(p[0],p[1],p[2]);});
  var zmed=pts.reduce(function(s,p){return s+p[2];},0)/4;
  caras.push({z:zmed+0.01,pts:pts,color:color});}
/* ciudad determinista */
var ciudad=[],rngC=mulberry32(777);
for(var lado=-1;lado<=1;lado+=2)for(var i=0;i<15;i++){
  ciudad.push({x:lado*(12+rngC()*7),z:-58+i*8+rngC()*3,
    w:5+rngC()*4,d:5+rngC()*3,h:7+rngC()*20,
    tono:0.75+rngC()*0.5,sem:Math.floor(rngC()*1e6)});}
var coches=[],rngV=mulberry32(4242);
var coloresCoche=["#ff7eb6","#7c5cff","#2ee6a8","#ffd166","#4cc9f0",
  "#f72585","#eef2ff","#ff9f1c"];
for(var i=0;i<46;i++)coches.push({
  carril:[-4.6,-1.55,1.55,4.6][i%4],z:-60+rngV()*120,
  v:0.55+rngV()*0.7,color:coloresCoche[i%coloresCoche.length],
  bus:i%9===0});
var t=0;
function tono(hex,f){var n=parseInt(hex.slice(1),16);
  var r=Math.min(255,((n>>16)&255)*f),g=Math.min(255,((n>>8)&255)*f),
      b=Math.min(255,(n&255)*f);
  return "rgb("+(r|0)+","+(g|0)+","+(b|0)+")";}
function dibujar(){
  t+=0.016;if(!tocado)yaw=-0.32+Math.sin(t*0.12)*0.14;
  var x=rasgosHoy(),lluvia=x[1],obras=x[3],evento=x[2];
  var g=ctx.createLinearGradient(0,0,0,cv.height);
  g.addColorStop(0,"#0b1030");g.addColorStop(0.55,"#1b1450");
  g.addColorStop(1,"#3a1450");ctx.fillStyle=g;
  ctx.fillRect(0,0,cv.width,cv.height);
  /* luna y estrellas */
  ctx.fillStyle="#f5f0ff";ctx.beginPath();
  ctx.arc(cv.width*0.84,cv.height*0.14,26,0,7);ctx.fill();
  ctx.fillStyle="rgba(255,255,255,.75)";
  var rngE=mulberry32(99);
  for(var i=0;i<90;i++){ctx.fillRect(rngE()*cv.width,rngE()*cv.height*0.4,2,2);}
  caras=[];
  /* suelo y carretera */
  sombra(-34,-0.02,-64,68,128,"#0d1530");
  sombra(-7.4,0,-64,14.8,128,"#141c38");
  sombra(-7.4,0.01,-64,0.35,128,"#ffd166");
  sombra(7.05,0.01,-64,0.35,128,"#ffd166");
  for(var z=-62;z<62;z+=6)for(var l=-1;l<=1;l+=2)
    sombra(l*3.05-0.09,0.01,z,0.18,3,"rgba(238,242,255,.55)");
  /* edificios con ventanas */
  ciudad.forEach(function(b){
    var base="#2a3a75";
    caja(b.x-(b.x<0?b.w:0),0,b.z,b.w,b.h,b.d,
      [tono(base,1.25*b.tono),tono(base,0.8*b.tono),tono(base,1.05*b.tono),
       tono(base,0.65*b.tono),tono(base,0.95*b.tono)]);
    var rngW=mulberry32(b.sem);
    var frente=b.x<0?b.x:b.x-b.w;
    for(var fy=1.6;fy<b.h-1;fy+=2.1)for(var fz=0.7;fz<b.d-0.6;fz+=1.3){
      if(rngW()<0.55+evento*0.3){
        var p=proj(frente+(b.x<0?0.06:-0.06),fy,b.z+fz);
        if(p[3]>0)caras.push({z:p[2]-0.02,pts:null,punto:p,
          color:rngW()<0.25?"#ff7eb6":"#ffd98a",r:Math.max(1,p[3]*2.4)});}}
  });
  /* farolas */
  for(var z2=-56;z2<60;z2+=14)for(var l2=-1;l2<=1;l2+=2){
    caja(l2*8.1-0.09,0,z2,0.18,5.4,0.18,
      ["#8fa3d9","#5a6ea8","#7288c4","#46598c","#647bb5"]);
    var pf=proj(l2*8.1,5.6,z2);
    caras.push({z:pf[2]-0.03,pts:null,punto:pf,color:"#ffe9a8",
      r:Math.max(1.5,pf[3]*4),glow:true});}
  /* conos de obras */
  var nConos=Math.round(obras*10);
  for(var c=0;c<nConos;c++)
    caja(3.9,0,-30+c*6,0.55,0.95,0.55,
      ["#ff9f1c","#e07b00","#ff9f1c","#c96a00","#ff9f1c"]);
  /* coches: densidad y velocidad segun congestion predicha */
  var activos=Math.round(8+congestion*38);
  coches.forEach(function(coche,idx){
    var dir=coche.carril<0?1:-1;
    var vel=coche.v*(1.25-congestion*0.95)*(lluvia>0.6?0.75:1);
    coche.z+=dir*vel*0.55;
    if(coche.z>64)coche.z=-64;if(coche.z<-64)coche.z=64;
    if(idx>=activos)return;
    var largo=coche.bus?6.4:3.1,ancho=coche.bus?2.3:1.8,
        alto=coche.bus?2.5:1.05;
    sombra(coche.carril-ancho/2,0.02,coche.z-largo/2,ancho,largo,
      "rgba(0,0,0,.45)");
    caja(coche.carril-ancho/2,0.32,coche.z-largo/2,ancho,alto,largo,
      [tono(coche.color,1.2),tono(coche.color,0.75),tono(coche.color,1),
       tono(coche.color,0.6),tono(coche.color,0.9)]);
    if(!coche.bus)caja(coche.carril-ancho/2+0.22,0.32+alto,
      coche.z-largo/4,ancho-0.44,0.62,largo/2,
      ["#bfe3ff","#7fb6e8","#a8d4f5","#5f97c9","#93c4ee"]);
    /* faros / pilotos segun sentido */
    var zf=coche.z+dir*largo/2;
    [-0.55,0.55].forEach(function(off){
      var p=proj(coche.carril+off,0.75,zf);
      caras.push({z:p[2]-0.04,pts:null,punto:p,
        color:dir>0?"#fff3b0":"#ff3355",r:Math.max(1.2,p[3]*3),glow:true});});
  });
  caras.sort(function(a,b){return b.z-a.z;});
  caras.forEach(function(c){
    if(c.pts)poly(c.pts,c.color);
    else{ctx.fillStyle=c.color;ctx.beginPath();
      if(c.glow){ctx.shadowColor=c.color;ctx.shadowBlur=14;}
      ctx.arc(c.punto[0],c.punto[1],c.r,0,7);ctx.fill();ctx.shadowBlur=0;}});
  /* lluvia */
  if(lluvia>0.08){ctx.strokeStyle="rgba(160,200,255,.55)";ctx.lineWidth=1.4;
    ctx.beginPath();var rngR=mulberry32(31337),n=Math.round(lluvia*260);
    for(var r=0;r<n;r++){var rx=rngR()*cv.width,
      ry=(rngR()*cv.height+t*620)%cv.height;
      ctx.moveTo(rx,ry);ctx.lineTo(rx-5,ry+15);}
    ctx.stroke();}
  requestAnimationFrame(dibujar);}
requestAnimationFrame(dibujar);
</script>
</body>
</html>
"""

out = HTML.replace("__CORE__", CORE.rstrip("\n"))
dest = os.path.join(HERE, "parche", "docs", "libro",
                    "piloto-movilidad-3d.html")
os.makedirs(os.path.dirname(dest), exist_ok=True)
with open(dest, "w", encoding="utf-8") as f:
    f.write(out)
print(dest, len(out.encode("utf-8")))
