#!/usr/bin/env python3
"""Genera parche/docs/libro/piloto-agrotech-3d.html (byte-identico).

Invernadero realista: mismo nucleo exacto del piloto agro,
solo cambia el dibujo (cristal, condensacion, tomate con
hojas dentadas, sombras proyectadas, luz volumetrica).
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
CORE = open(os.path.join(HERE, "..", "lateral-pilotos-categorias-web-20261231",
                         "core.js"), encoding="utf-8").read()
HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>El invernadero que aprende su clima — realista · WSP-Lang</title>
<style>
:root{color-scheme:dark;--bg:#07130c;--panel:#0d2014;--line:#245236;
--txt:#eef7ee;--mut:#a9c8ae;--acc:#7ee08a;--acc2:#2bb3a3;--ok:#2ee6a8;--warm:#ffd166}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);
font-family:system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.55}
.wrap{max-width:1120px;margin:0 auto;padding:1rem}
nav{display:flex;gap:1.1rem;flex-wrap:wrap;padding:.6rem 0}
nav a{color:var(--mut);text-decoration:none;font-weight:600}nav a:hover{color:var(--txt)}
.hero{border:1px solid var(--line);border-radius:20px;padding:1.6rem;
background:radial-gradient(900px 320px at 15% -10%,#14532d 0,transparent 60%),
radial-gradient(700px 300px at 95% 0,#7a5a12 0,transparent 55%),var(--panel)}
.kicker{letter-spacing:.14em;text-transform:uppercase;color:var(--acc);font-weight:800;font-size:.78rem;margin:0}
h1{font-size:clamp(1.7rem,4.5vw,2.7rem);margin:.35rem 0;line-height:1.12}
.lead{color:var(--mut);max-width:64ch;margin:.4rem 0}
.frase{font-size:1.12rem;font-weight:700;margin:.9rem 0 0}
.slogan{color:var(--warm);font-weight:800;margin:.2rem 0 0}
.stage{position:relative;margin-top:1rem;border:1px solid var(--line);
border-radius:20px;overflow:hidden;background:#0a1a10;box-shadow:0 24px 60px rgba(0,0,0,.45)}
canvas{display:block;width:100%;height:auto;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.hud{position:absolute;left:14px;top:12px;background:rgba(4,18,9,.74);
border:1px solid var(--line);border-radius:14px;padding:.6rem .9rem;backdrop-filter:blur(4px)}
.hud b{font-size:1.5rem}.hud span{display:block;color:var(--mut);font-size:.8rem}
.hint{position:absolute;right:14px;bottom:10px;color:#dff5df;background:rgba(4,18,9,.62);
border-radius:999px;padding:.25rem .8rem;font-size:.8rem}
.grid{display:grid;grid-template-columns:1.15fr .85fr;gap:1rem;margin-top:1rem}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:1.1rem 1.2rem}
h2{margin:.1rem 0 .7rem;font-size:1.15rem}
label{display:flex;justify-content:space-between;gap:1rem;margin:.55rem 0 .15rem;color:var(--mut);font-weight:600}
input[type=range]{width:100%;accent-color:var(--acc)}
button{background:linear-gradient(135deg,var(--acc2),var(--acc));color:#04150a;border:0;
border-radius:12px;padding:.75rem 1.15rem;font-size:1rem;font-weight:800;cursor:pointer;margin:.4rem .4rem 0 0}
button.ghost{background:transparent;border:1px solid var(--line);color:var(--txt)}
.barra{height:12px;background:#17351f;border-radius:6px;margin:2px 0 8px;overflow:hidden}
.barra i{display:block;height:100%;border-radius:6px;background:linear-gradient(90deg,var(--acc2),var(--acc));transition:width .5s}
.peso{display:flex;justify-content:space-between;color:var(--mut);font-size:.9rem}
.peso b{color:var(--txt);font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:.45rem .5rem;text-align:left}
th{color:var(--mut)}.win{color:var(--ok);font-weight:800}
.nota{color:var(--mut)}code{background:#14301c;padding:.1rem .4rem;border-radius:6px}
</style>
</head>
<body>
<div class="wrap">
<nav><a href="index.html">Libro</a><a href="en-vivo.html">Ejemplos en vivo</a>
<a href="ejemplos.html">Probar online</a>
<a href="https://github.com/FiveTechSoft/weights">GitHub</a></nav>
<section class="hero">
<p class="kicker">Piloto en vivo · invernadero realista · demo en marcha</p>
<h1>El invernadero que aprende su clima</h1>
<p class="lead">Un invernadero de cristal en 3D ya en marcha al abrirlo: condensación
en los paneles, ventilación cenital que abre con el calor, tomateras con hojas
dentadas y racimos madurando, nebulización y goteo que responden al riego que
predice el modelo. Mueve temperatura, humedad, sol o suelo seco y mira la escena
obedecer. El modelo no viene entrenado de fábrica: nace aquí, vive episodios y
reescribe sus 7 pesos (14 bytes) con una fórmula cerrada, sin gradientes ni
hardware costoso.</p>
<p class="frase">Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.</p>
<p class="slogan">Tecnología para mejorar la vida de todos</p>
</section>
<div class="stage">
<canvas id="escena" width="1120" height="560" aria-label="Invernadero realista 3D con tomateras y riego en vivo"></canvas>
<div class="hud"><span>Necesidad de riego predicha</span><b id="pred">—</b>
<span id="estado">0 episodios vividos · pesos a cero</span></div>
<div class="hint">Demo en marcha · arrastra para girar · rueda para acercar</div>
</div>
<div class="grid">
<section class="panel"><h2>El clima de hoy</h2><div id="rasgos"></div>
<button id="vivir">Vivir 20 episodios</button>
<button id="pausa" class="ghost">Pausar demo</button>
<p class="nota">Datos simulados declarados (la ley oculta y el ruido están en el
código de esta página); lo que se demuestra es el mecanismo, medido abajo en
sellado contra controles. Aún sin datos reales de invernadero.</p></section>
<section class="panel"><h2>Pesos del modelo vivo (14 bytes)</h2><div id="pesos"></div>
<h2 style="margin-top:1.2rem">Hecho: prueba sellada</h2>
<p class="nota">120 episodios nunca vividos, a igual coste de bytes:</p>
<table><tr><th>Modelo</th><th>R² sellado</th><th>Error medio</th></tr>
<tr><td class="win">Aprendiz WSP-Lang vivo</td><td class="win">0,983</td><td>0,015</td></tr>
<tr><td>Pesos revueltos (mismos bytes)</td><td>−1,333</td><td>0,163</td></tr>
<tr><td>Predecir la media (estático)</td><td>−0,001</td><td>0,105</td></tr>
<tr><td>Pesos cero</td><td>−9,110</td><td>0,398</td></tr></table>
<p class="nota">Reproducirlo: <code>python3 examples/pilotos_categorias.py --quick</code>.
Límites honestos: ley lineal construida, rasgos dados, render realista propio en
canvas sin WebGL ni texturas fotográficas.</p></section>
</div></div>
<script>
//CORE-BEGIN
__CORE__
//CORE-END
</script>
<script>
"use strict";
var cfg=PILOTOS.agro, cv=document.getElementById("escena"), c=cv.getContext("2d");
/* dpr-alta-resolucion: lienzo nitido en pantallas retina */
var DPR=Math.min(2,(typeof devicePixelRatio!=="undefined"?devicePixelRatio:1)||1);
cv.width=1120*DPR; cv.height=560*DPR; c.setTransform(DPR,0,0,DPR,0,0);
var W=1120,H=560,yaw=-0.42,pitch=0.34,zoom=1,t0=performance.now(),userCam=false;
var rasgos=[0.62,0.34,0.72,0.30,0.66,0.52], pesos=new Array(7).fill(0);
var vida=[],episodios=0,rng=mulberry32(cfg.semilla),playing=true,lastLive=0;
var nombres=cfg.rasgos.concat(["Sesgo"]);
var rasgosEl=document.getElementById("rasgos"),pesosEl=document.getElementById("pesos");
cfg.rasgos.forEach(function(n,i){
  var l=document.createElement("label");l.innerHTML="<span>"+n+"</span><span id='rv"+i+"'></span>";
  var inp=document.createElement("input");inp.type="range";inp.min=0;inp.max=100;
  inp.value=Math.round(rasgos[i]*100);inp.id="r"+i;
  inp.oninput=function(){rasgos[i]=inp.value/100;sync();};
  rasgosEl.appendChild(l);rasgosEl.appendChild(inp);});
nombres.forEach(function(n,i){
  var d=document.createElement("div");
  d.innerHTML="<div class='peso'><span>"+n+"</span><b id='pv"+i+"'>0,000</b></div>"+
    "<div class='barra'><i id='pb"+i+"' style='width:0%'></i></div>";
  pesosEl.appendChild(d);});
function fmt(v){return v.toFixed(3).replace(".",",").replace("-","−");}
function pred(){return predecir(pesos,rasgos);}
function sync(){
  rasgos.forEach(function(v,i){document.getElementById("rv"+i).textContent=Math.round(v*100)+"%";});
  pesos.forEach(function(v,i){document.getElementById("pv"+i).textContent=fmt(v);
    document.getElementById("pb"+i).style.width=Math.min(100,Math.abs(v)*220)+"%";});
  document.getElementById("pred").textContent=Math.round(pred()*100)+"%";
  document.getElementById("estado").textContent=episodios+" episodios vividos · pesos reescribiéndose";}
function vivir(){
  for(var i=0;i<20;i++){vida.push(episodio(cfg,rng));episodios++;}
  pesos=ridge(vida,0.001);sync();}
document.getElementById("vivir").onclick=vivir;
document.getElementById("pausa").onclick=function(){playing=!playing;
  this.textContent=playing?"Pausar demo":"Seguir demo";};
var drag=null;
cv.addEventListener("pointerdown",function(e){drag={x:e.clientX,y:e.clientY};userCam=true;cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointermove",function(e){if(!drag)return;
  yaw+=(e.clientX-drag.x)*0.006;pitch=Math.max(0.08,Math.min(1.05,pitch+(e.clientY-drag.y)*0.005));
  drag={x:e.clientX,y:e.clientY};});
cv.addEventListener("pointerup",function(){drag=null;});
cv.addEventListener("wheel",function(e){e.preventDefault();
  zoom=Math.max(0.65,Math.min(1.7,zoom*(e.deltaY<0?1.08:0.93)));},{passive:false});
/* Proyeccion 3D propia: yaw/pitch, perspectiva, profundidad. */
function P(x,y,z){
  var cz=z-7,cx=x,cy=y-1.6;
  var x1=cx*Math.cos(yaw)-cz*Math.sin(yaw), z1=cx*Math.sin(yaw)+cz*Math.cos(yaw);
  var y2=cy*Math.cos(pitch)-z1*Math.sin(pitch), z2=cy*Math.sin(pitch)+z1*Math.cos(pitch);
  var s=zoom*560/(16+z2); return [W/2+x1*s,H*0.62-y2*s,z2,s];}
function poly(pts,fill,stroke,lw){c.beginPath();pts.forEach(function(p,i){
  i?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]);});c.closePath();
  if(fill){c.fillStyle=fill;c.fill();}
  if(stroke){c.strokeStyle=stroke;c.lineWidth=lw||1;c.stroke();}}
function line(a,b,style,lw){c.beginPath();c.moveTo(a[0],a[1]);c.lineTo(b[0],b[1]);
  c.strokeStyle=style;c.lineWidth=lw||1;c.stroke();}
function ell(p,rx,ry,fill,rot){c.beginPath();c.ellipse(p[0],p[1],Math.max(.5,rx),Math.max(.5,ry),rot||0,0,7);
  c.fillStyle=fill;c.fill();}
function rnd(n){var x=Math.sin(n*127.1+311.7)*43758.5453;return x-Math.floor(x);}
function archPt(a,z){return P(Math.cos(a)*5.2,Math.sin(a)*3.6,z);}
/* hojas-dentadas: foliolo con borde serrado y nervio central */
function foliolo(x,y,len,ang,shade){
  var dx=Math.cos(ang),dy=Math.sin(ang),px=-dy,py=dx;
  c.beginPath();c.moveTo(x,y);
  for(var i=1;i<=3;i++){var f=i/3,w=Math.sin(f*Math.PI)*len*0.30*(i%2?0.72:1);
    c.lineTo(x+dx*len*f+px*w,y+dy*len*f+py*w);}
  for(var j=2;j>=1;j--){var f2=j/3,w2=Math.sin(f2*Math.PI)*len*0.30*(j%2?0.72:1);
    c.lineTo(x+dx*len*f2-px*w2,y+dy*len*f2-py*w2);}
  c.closePath();c.fillStyle=shade;c.fill();
  line([x,y],[x+dx*len,y+dy*len],"rgba(20,70,25,.55)",1);}
/* racimos-tomates con brillo-especular y caliz */
function tomate(x,y,r,ripe){
  var col=ripe>0.75?"#d92b20":ripe>0.5?"#e85d1f":ripe>0.3?"#e8a13a":"#7fae4c";
  ell([x,y+r*0.12],r,r*0.92,"rgba(90,10,5,.35)");
  ell([x,y],r,r*0.92,col);
  ell([x-r*0.34,y-r*0.36],r*0.30,r*0.18,"rgba(255,255,255,.75)",-0.6);
  ell([x+r*0.25,y+r*0.35],r*0.42,r*0.22,"rgba(120,15,5,.28)",0.4);
  for(var k=0;k<5;k++){var a=-Math.PI/2+(k-2)*0.55;
    line([x,y-r*0.85],[x+Math.cos(a)*r*0.75,y-r*0.85+Math.sin(a)*r*0.45],"#2e7d32",Math.max(1,r*0.14));}}
function draw(now){
  var t=(now-t0)/1000,p=pred(),temp=rasgos[0],hum=rasgos[1],sol=rasgos[2],
      viento=rasgos[3],seco=rasgos[4];
  /* deriva-camara suave hasta que el visitante arrastra */
  if(!userCam){yaw=-0.42+Math.sin(t*0.07)*0.09;pitch=0.34+Math.sin(t*0.05)*0.03;}
  /* cielo-fisico: degradado segun sol, horizonte calido */
  var g=c.createLinearGradient(0,0,0,H);
  g.addColorStop(0,sol>0.5?"#4f9fd8":"#7d9bb5");
  g.addColorStop(.45,"#bcd9c8");g.addColorStop(.72,"#f2dfae");g.addColorStop(1,"#e8cf9a");
  c.fillStyle=g;c.fillRect(0,0,W,H);
  var sunX=W*(0.16+0.62*sol),sunY=H*(0.36-0.22*sol);
  var sg=c.createRadialGradient(sunX,sunY,4,sunX,sunY,260);
  sg.addColorStop(0,"rgba(255,240,180,"+(0.65+0.35*sol)+")");
  sg.addColorStop(.25,"rgba(255,226,150,"+(0.28*sol)+")");sg.addColorStop(1,"rgba(255,236,170,0)");
  c.fillStyle=sg;c.fillRect(0,0,W,H);
  ell([sunX,sunY],24,24,"#fff6c8"); ell([sunX,sunY],17,17,"#fffdf0");
  /* rayos-volumetricos desde el sol */
  c.save();c.globalCompositeOperation="lighter";
  for(var ry=0;ry<7;ry++){var ra=0.5+ry*0.16+Math.sin(t*0.1+ry)*0.02;
    poly([[sunX,sunY],[sunX+Math.cos(ra)*760,sunY+Math.sin(ra)*760],
          [sunX+Math.cos(ra+0.045)*760,sunY+Math.sin(ra+0.045)*760]],
         "rgba(255,230,160,"+(0.05*sol)+")");}
  c.restore();
  /* nubes-multicapa sombreadas en deriva con el viento */
  for(var i=0;i<7;i++){var nx=((i*215+t*(5+viento*26))%(W+320))-160,
      ny=36+i*24,cs=0.7+rnd(i*3)*0.7;
    ell([nx,ny+10*cs],62*cs,15*cs,"rgba(150,170,185,.55)");
    ell([nx,ny],58*cs,17*cs,"rgba(255,255,255,.92)");
    ell([nx+40*cs,ny+5*cs],44*cs,13*cs,"rgba(248,250,252,.88)");
    ell([nx-38*cs,ny+7*cs],38*cs,11*cs,"rgba(240,246,250,.85)");
    ell([nx+8*cs,ny-9*cs],34*cs,13*cs,"rgba(255,255,255,.95)");}
  /* pajaros lejanos */
  c.strokeStyle="rgba(50,70,80,.7)";c.lineWidth=1.6;
  for(var bd=0;bd<5;bd++){var bx=((bd*260+t*22)%(W+120))-60,by=70+bd*22+Math.sin(t+bd)*5,
      fl=Math.sin(t*7+bd*2)*4;
    c.beginPath();c.moveTo(bx-8,by-fl);c.quadraticCurveTo(bx,by+3,bx,by);
    c.quadraticCurveTo(bx,by+3,bx+8,by-fl);c.stroke();}
  /* montanas-atmosfera: dos cordilleras con niebla de distancia */
  poly([[0,H*.52],[150,H*.33],[310,H*.5],[480,H*.29],[660,H*.5],[840,H*.35],[W,H*.52],[W,H*.62],[0,H*.62]],
       "rgba(96,128,128,.50)");
  poly([[0,H*.57],[210,H*.42],[420,H*.56],[640,H*.4],[880,H*.55],[W,H*.47],[W,H*.64],[0,H*.64]],
       "rgba(84,122,92,.62)");
  poly([[0,H*.60],[W,H*.57],[W,H],[0,H]],"#7da65c");
  c.fillStyle="rgba(242,248,240,"+(0.08+hum*0.20)+")";c.fillRect(0,H*.5,W,H*.15);
  /* campo exterior: franjas de cultivo y arboles */
  for(var fs=0;fs<9;fs++)poly([[fs*140,H*.63],[fs*140+70,H*.63],[fs*140+30,H],[fs*140-90,H]],
    fs%2?"rgba(90,140,60,.35)":"rgba(150,180,90,.30)");
  for(var tr=0;tr<8;tr++){var tx2=40+tr*150+rnd(tr)*40,ty2=H*0.615;
    line([tx2,ty2],[tx2,ty2-16],"#5a4632",3);
    ell([tx2,ty2-24],17,14,"rgba(52,105,55,.9)");ell([tx2-9,ty2-16],11,9,"rgba(70,130,66,.9)");}
  /* suelo interior: surcos segun sequedad */
  var soil="rgb("+Math.round(92+seco*92)+","+Math.round(64+seco*38)+",38)";
  poly([P(-6.4,0,-1),P(6.4,0,-1),P(6.4,0,15),P(-6.4,0,15)],soil);
  for(var r=-3;r<=3;r++){var x=r*1.8;
    poly([P(x-.68,.02,-.6),P(x+.68,.02,-.6),P(x+.68,.02,14.6),P(x-.68,.02,14.6)],
         r%2?"rgba(58,92,40,.38)":"rgba(124,164,72,.32)");
    line(P(x-.68,.03,-.6),P(x-.68,.03,14.6),"rgba(50,35,18,.55)",1);}
  /* textura-suelo: motas deterministicas de tierra y perlita */
  for(var sp=0;sp<420;sp++){var sx=-6+rnd(sp*1.3)*12,sz=rnd(sp*2.7)*14.5,
      spp=P(sx,.035,sz);
    ell(spp,Math.max(.6,spp[3]*.035),Math.max(.4,spp[3]*.018),
        sp%5?"rgba(60,42,22,.5)":"rgba(240,240,230,.65)");}
  if(seco>0.45){for(var k=0;k<30;k++){var gx=-5.4+rnd(k*7)*10.8,gz=rnd(k*13)*13.5;
      line(P(gx,.04,gz),P(gx+.4,.04,gz+.32),"rgba(40,26,12,.7)",1.3);
      line(P(gx+.18,.04,gz+.14),P(gx+.34,.04,gz-.12),"rgba(40,26,12,.55)",1);}} /* grietas */
  /* pasillo-hormigon central con juntas y desgaste */
  poly([P(-.95,.045,-.8),P(.95,.045,-.8),P(.95,.045,14.7),P(-.95,.045,14.7)],"#b7b3a6");
  poly([P(-.95,.05,-.8),P(-.8,.05,-.8),P(-.8,.05,14.7),P(-.95,.05,14.7)],"rgba(90,88,80,.6)");
  for(var jt=0;jt<10;jt++)line(P(-.95,.055,jt*1.6),P(.95,.055,jt*1.6),"rgba(90,88,80,.65)",1.4);
  for(var ws=0;ws<130;ws++){var wp=P(-.9+rnd(ws*3.1)*1.8,.055,rnd(ws*5.3)*14.5);
    ell(wp,Math.max(.6,wp[3]*.04),Math.max(.4,wp[3]*.02),"rgba(100,98,90,.45)");}
  /* charcos-reflejo si el riego predicho es alto */
  if(p>0.35)for(var pu=0;pu<6;pu++){var pp2=P(-.55+rnd(pu*9)*1.1,.06,1.6+pu*2.2);
    ell(pp2,pp2[3]*.5,pp2[3]*.13,"rgba(150,205,235,.72)");
    ell([pp2[0]-pp2[3]*.16,pp2[1]-2],pp2[3]*.2,pp2[3]*.05,"rgba(255,255,255,.8)");}
  /* sombras-proyectadas de la estructura segun el sol */
  var shx=(0.5-sol)*2.2;
  for(var zs2=0;zs2<6;zs2++)line(P(-5.2+shx,.06,zs2*2.8+.6),P(5.2+shx,.06,zs2*2.8+.6),
    "rgba(25,45,20,.20)",5);
  /* tanque + bomba-filtros + tuberias + manometro (derecha) */
  var tk=P(6.9,0,3),tkT=P(6.9,2.4,3);
  ell([tk[0]+8,tk[1]+4],36,8,"rgba(20,40,18,.35)");
  poly([[tk[0]-30,tk[1]],[tk[0]+30,tk[1]],[tkT[0]+30,tkT[1]],[tkT[0]-30,tkT[1]]],"#c3d5de","#5d7d8c",2);
  for(var tb=0;tb<4;tb++)line([tk[0]-30,tk[1]-(tk[1]-tkT[1])*tb/4],
    [tk[0]+30,tk[1]-(tk[1]-tkT[1])*tb/4],"rgba(93,125,140,.55)",1.4);
  var lvl=tk[1]-(tk[1]-tkT[1])*(0.25+0.65*(1-p));
  c.fillStyle="rgba(38,138,220,.78)";c.fillRect(tk[0]-28,lvl,56,tk[1]-lvl);
  ell(tkT,30,8,"#e2eef4");ell([tkT[0]-8,tkT[1]-2],12,3.5,"rgba(255,255,255,.85)");
  var bp0=P(6.15,0,5.2);
  poly([[bp0[0]-24,bp0[1]],[bp0[0]+24,bp0[1]],[bp0[0]+24,bp0[1]-26],[bp0[0]-24,bp0[1]-26]],
       "#3f7f9e","#26566e",2); /* bomba */
  ell([bp0[0]-8,bp0[1]-13],9,9,"#26566e");ell([bp0[0]-8,bp0[1]-13],4,4,"#bfe3f2");
  [-2,10].forEach(function(fo){poly([[bp0[0]+fo,bp0[1]],[bp0[0]+fo+9,bp0[1]],
    [bp0[0]+fo+9,bp0[1]-34],[bp0[0]+fo,bp0[1]-34]],"#e8eef0","#7d99a8",1.5);}); /* filtros */
  var mg=P(6.15,1.15,5.2);
  ell(mg,10,10,"#f4f7f8");c.beginPath();c.arc(mg[0],mg[1],10,0,7);
  c.strokeStyle="#33505e";c.lineWidth=2;c.stroke(); /* manometro */
  line(mg,[mg[0]+Math.cos(-2.4+p*3.4)*8,mg[1]+Math.sin(-2.4+p*3.4)*8],"#d92b20",2);
  line(P(6.9,.25,3),P(5.2,.25,3),"#8fb0c0",6);line(P(6.9,.25,3),P(5.2,.25,3),"#d7e6ee",2);
  line(P(5.2,.25,3),P(5.2,.25,13),"#8fb0c0",5); /* tuberias */
  /* pared fondo: paneles y ventiladores-rejilla */
  poly([archPt(0,14.4),archPt(Math.PI/2,14.4),archPt(Math.PI,14.4),
        P(-5.2,0,14.4),P(5.2,0,14.4)],"rgba(205,232,242,.30)");
  [-3.2,0,3.2].forEach(function(fx){var fp=P(fx,2.5,14.2),fr=fp[3]*.44;
    poly([[fp[0]-fr*1.15,fp[1]+fr*1.15],[fp[0]+fr*1.15,fp[1]+fr*1.15],
          [fp[0]+fr*1.15,fp[1]-fr*1.15],[fp[0]-fr*1.15,fp[1]-fr*1.15]],
         "rgba(225,238,244,.9)","#5d7d8c",2);
    c.beginPath();c.arc(fp[0],fp[1],fr,0,7);c.fillStyle="#dfeaf0";c.fill();
    c.strokeStyle="#476b7a";c.lineWidth=2;c.stroke();
    for(var bl=0;bl<3;bl++)for(var gh=0;gh<3;gh++){
      var a=t*(1+temp*10)+bl*2.09-gh*0.14; /* aspas-desenfoque */
      ell([fp[0]+Math.cos(a)*fr*.55,fp[1]+Math.sin(a)*fr*.55],
          fr*.42,fr*.20,"rgba(90,130,150,"+(0.55-gh*0.16)+")",a);}
    for(var gr=1;gr<=3;gr++){c.beginPath();c.arc(fp[0],fp[1],fr*gr/3.4,0,7);
      c.strokeStyle="rgba(90,120,135,.65)";c.lineWidth=1;c.stroke();} /* rejilla */
    for(var gs=0;gs<8;gs++){var ga=gs*Math.PI/4;
      line(fp,[fp[0]+Math.cos(ga)*fr,fp[1]+Math.sin(ga)*fr],"rgba(90,120,135,.5)",1);}
    /* cono-aire hacia el cultivo */
    poly([[fp[0]-fr*.7,fp[1]],[fp[0]+fr*.7,fp[1]],
          [fp[0]+fr*2.1,fp[1]+fr*2.6],[fp[0]-fr*2.1,fp[1]+fr*2.6]],
         "rgba(220,245,255,"+(0.05+temp*0.10)+")");});
  /* pantalla-termica enrollable bajo la cubierta */
  var screenOpen=0.25+sol*0.65;
  poly([P(-4.7,3.05,1),P(4.7,3.05,1),P(4.7,3.05,1+13*screenOpen),P(-4.7,3.05,1+13*screenOpen)],
       "rgba(235,240,225,.30)");
  for(var sc=0;sc<16;sc++)line(P(-4.7,3.06,1+sc*0.85*screenOpen),
    P(4.7,3.06,1+sc*0.85*screenOpen),"rgba(190,200,180,.35)",1);
  line(P(-4.7,3.08,1+13*screenOpen),P(4.7,3.08,1+13*screenOpen),"#8a9a8a",4);
  /* alambres de tutorado cenitales */
  [-3.6,-1.8,1.8,3.6].forEach(function(rx){
    line(P(rx,3.0,.8),P(rx,3.0,13.8),"rgba(70,80,75,.75)",1.4);});
  /* hileras: sacos-sustrato, canaleta, tomateras */
  var objs=[];
  [-3.6,-1.8,1.8,3.6].forEach(function(rx,ri){
    for(var zi=0;zi<8;zi++)objs.push({x:rx,z:1.3+zi*1.62,ri:ri,zi:zi});});
  objs.sort(function(a,b){return P(b.x,0,b.z)[2]-P(a.x,0,a.z)[2];});
  objs.forEach(function(o){
    var base=P(o.x,0,o.z),s=base[3],
        sway=Math.sin(t*2.0+o.z*1.3+o.ri)*viento*.14,
        grow=0.8+p*0.45+((o.ri*3+o.zi)%3)*0.09,ph=s*1.85*grow,
        topX=base[0]+sway*s,topY=base[1]-ph;
    /* sombra-contacto + sombra proyectada de la planta */
    ell([base[0]+s*.30+shx*s*.18,base[1]+3],s*.55,s*.12,"rgba(18,38,14,.38)");
    /* canaleta metalica */
    poly([P(o.x-.62,.10,o.z-.7),P(o.x+.62,.10,o.z-.7),P(o.x+.62,.10,o.z+.7),P(o.x-.62,.10,o.z+.7)],
         "#9fb4ba","#647d85",1);
    /* sacos-sustrato blancos con perlita y suelo-humedo */
    var bw=s*.62,bh=s*.30;
    poly([[base[0]-bw,base[1]],[base[0]+bw,base[1]],[base[0]+bw*.92,base[1]-bh],
          [base[0]-bw*.92,base[1]-bh]],"#eef1ea","#a9b3a4",1.2);
    ell([base[0],base[1]-bh],bw*.92,bh*.30,p>0.4?"#4a3520":"#6e5233");
    for(var pe=0;pe<9;pe++)ell([base[0]-bw*.7+rnd(o.ri*40+o.zi*9+pe)*bw*1.4,
      base[1]-bh+(rnd(pe*7+o.zi)-.5)*bh*.3],Math.max(.7,s*.022),Math.max(.5,s*.014),
      "rgba(250,250,245,.9)"); /* perlita */
    /* hilos-tutores hasta el alambre */
    var wire=P(o.x,3.0,o.z);
    line([base[0],base[1]-bh],wire,"rgba(245,245,240,.85)",1.1);
    /* tallo segmentado que serpentea por el hilo */
    var prev=[base[0],base[1]-bh];
    for(var sg2=1;sg2<=6;sg2++){var f=sg2/6,
        px2=base[0]+(topX-base[0])*f+Math.sin(f*9+o.zi)*s*.05,
        py2=base[1]-bh-(ph-bh)*f;
      line(prev,[px2,py2],sg2%2?"#3c7a34":"#4c8a3c",Math.max(1.4,s*.045));prev=[px2,py2];}
    /* hojas compuestas: foliolos dentados sombreados por el sol */
    for(var lf=0;lf<7;lf++){var f3=0.16+lf*0.12,side=lf%2?1:-1,
        lx0=base[0]+(topX-base[0])*f3,ly0=base[1]-bh-(ph-bh)*f3,
        lang=(side>0?0.15:Math.PI-0.15)+sway*0.7+(rnd(lf*11+o.zi*3+o.ri)-.5)*0.5,
        llen=s*(0.85+rnd(lf+o.zi*7)*0.4)*grow;
      line([lx0,ly0],[lx0+Math.cos(lang)*llen*.45,ly0+Math.sin(lang)*llen*.45+llen*.10],
           "#3c7a34",Math.max(1,s*.025));
      for(var fo=0;fo<5;fo++){var ff=0.25+fo*0.19,
          fx2=lx0+Math.cos(lang)*llen*ff,
          fy2=ly0+Math.sin(lang)*llen*ff+llen*ff*ff*0.22,
          fa=lang+(fo%2?0.85:-0.85)*side+0.25,
          lit=0.55+sol*0.45*(fo%2?1:0.55);
        foliolo(fx2,fy2,llen*0.34,fa,
          "rgb("+Math.round(34*lit+18)+","+Math.round(118*lit+26)+","+Math.round(44*lit+16)+")");}
      foliolo(lx0+Math.cos(lang)*llen,ly0+Math.sin(lang)*llen+llen*.22,
              llen*0.38,lang+0.35,"rgb(46,138,58)");}
    /* flores-amarillas */
    for(var fl2=0;fl2<3;fl2++){var f4=0.45+fl2*0.2,
        fx3=base[0]+(topX-base[0])*f4+(fl2%2?s*.3:-s*.3),
        fy3=base[1]-bh-(ph-bh)*f4;
      for(var pt=0;pt<5;pt++){var pa=pt/5*Math.PI*2+t*0.2;
        ell([fx3+Math.cos(pa)*s*.055,fy3+Math.sin(pa)*s*.055],s*.045,s*.028,"#ffd23f",pa);}
      ell([fx3,fy3],s*.03,s*.03,"#e8a13a");}
    /* racimos de tomates madurando */
    for(var rc=0;rc<2;rc++){var f5=0.30+rc*0.34,
        cx2=base[0]+(topX-base[0])*f5+(rc?s*.34:-s*.34),
        cy2=base[1]-bh-(ph-bh)*f5;
      line([base[0]+(topX-base[0])*f5,cy2-s*.12],[cx2,cy2],"#3c7a34",Math.max(1,s*.022));
      for(var tm=0;tm<5;tm++)tomate(cx2+(rnd(tm*13+o.zi+rc*7)-.5)*s*.42,
        cy2+tm*s*.13,s*(0.085+rnd(tm+o.ri)*0.035),
        Math.min(1,0.25+p*0.6+rnd(tm*3+o.zi)*0.35-rc*0.18));}
  });
  /* sensores-led: estacion de clima en el pasillo */
  [-4.6,4.6].forEach(function(sx,si){[3.5,9.5].forEach(function(sz){
    var sp=P(sx,0,sz),tp=P(sx,1.25,sz);
    ell([sp[0]+4,sp[1]+2],10,3,"rgba(18,38,14,.35)");
    line(sp,tp,"#e6edf0",3.5);line(sp,tp,"#8aa5b5",1.2);
    poly([[tp[0]-9,tp[1]-16],[tp[0]+9,tp[1]-16],[tp[0]+9,tp[1]+2],[tp[0]-9,tp[1]+2]],
         "#f2f5f6","#7d99a8",1.4);
    ell([tp[0],tp[1]-7],3.4,3.4,(Math.sin(t*4+si+sz)>0)?"#2ee6a8":"#ffd166");
    line([tp[0]-6,tp[1]-1],[tp[0]+6,tp[1]-1],"#9db8c6",2);});});
  /* goteo-goteros: tuberia, goteros y gotas segun riego */
  [-3.6,-1.8,1.8,3.6].forEach(function(rx){
    line(P(rx,.34,.8),P(rx,.34,13.6),"rgba(28,28,28,.85)",2.4);
    for(var dr=0;dr<8;dr++){var dp0=P(rx,.34,1.3+dr*1.62);
      ell(dp0,2.6,2.6,"#222");}});
  var nd=Math.round(p*110);
  for(var d=0;d<nd;d++){var dx=[-3.6,-1.8,1.8,3.6][d%4],
      dz=1.1+((d*1.37)%12.2),dy=1.7-((t*1.5+d*0.37)%1.6);
    var dp=P(dx,dy,dz);ell(dp,2.1,3.6,"rgba(90,190,255,.92)");
    ell([dp[0]-.7,dp[1]-1.2],.8,1.2,"rgba(255,255,255,.9)");} /* gotas */
  /* nebulizacion cenital: boquillas, particulas-niebla, arcoiris */
  line(P(0,3.35,.8),P(0,3.35,13.8),"#8fb0c0",3);
  for(var nz=0;nz<9;nz++){var np=P(0,3.35,1.4+nz*1.5);
    ell(np,3,4.5,"#5d7d8c");}
  if(p>0.38){
    for(var mi=0;mi<130;mi++){var mph=(mi/130+t*0.14)%1,
        mx=(rnd(mi*3.7)-.5)*7.5*(0.4+mph),mz=1.2+rnd(mi*6.1)*12.4,
        my=3.3-mph*2.5,mp=P(mx,my,mz);
      ell(mp,mp[3]*(0.10+mph*0.30),mp[3]*(0.05+mph*0.13),
          "rgba(240,250,255,"+(0.20*(1-mph)*p)+")");}
    if(sol>0.45){c.lineWidth=7;
      ["rgba(255,90,90,.20)","rgba(255,190,80,.20)","rgba(120,220,120,.20)","rgba(90,160,255,.20)"]
      .forEach(function(col,ci){c.beginPath();
        c.arc(W*.63,H*.80,200-ci*9,Math.PI*1.08,Math.PI*1.72);
        c.strokeStyle=col;c.stroke();});}} /* arcoiris */
  /* humedad-niebla baja entre hileras */
  if(hum>0.22)for(var m2=0;m2<9;m2++){
    var mp2=P(-4.4+m2*1.1,.65+((m2*29)%10)/16,2.6+m2*1.35);
    ell(mp2,mp2[3]*1.25,mp2[3]*.26,"rgba(245,252,248,"+(hum*0.20)+")");}
  /* abejas polinizadoras con alas */
  for(var be=0;be<6;be++){var bx2=Math.sin(t*.9+be*1.7)*3.8,
      bz2=3.6+be*1.7+Math.cos(t*.7+be)*.8,
      bp2=P(bx2,1.7+Math.sin(t*3.1+be)*.3,bz2);
    ell([bp2[0],bp2[1]+14],5,2,"rgba(18,38,14,.25)");
    ell(bp2,5,3.6,"#f2b705");
    line([bp2[0]-1.5,bp2[1]-3],[bp2[0]-1.5,bp2[1]+3],"#3a2c10",2);
    line([bp2[0]+2,bp2[1]-3],[bp2[0]+2,bp2[1]+3],"#3a2c10",2);
    var wing=Math.sin(t*40+be*3)*3;
    ell([bp2[0]-2,bp2[1]-5-wing*.4],5.5,2.2,"rgba(255,255,255,.75)",-0.5);
    ell([bp2[0]+3,bp2[1]-5+wing*.4],5.5,2.2,"rgba(255,255,255,.65)",0.5);}
  /* paneles-cristal con marco-aluminio y juntas (encima) */
  var zs=[0.6,3.4,6.2,9,11.8,14.4];
  for(var zi2=0;zi2<zs.length-1;zi2++)
    for(var ai=0;ai<12;ai++){var a1=ai/12*Math.PI,a2=(ai+1)/12*Math.PI,
        facing=Math.sin((a1+a2)/2),
        alpha=0.05+facing*0.10*sol+(ai>=5&&ai<=7?0.05:0);
      poly([archPt(a1,zs[zi2]),archPt(a2,zs[zi2]),archPt(a2,zs[zi2+1]),archPt(a1,zs[zi2+1])],
           "rgba(196,234,248,"+alpha+")","rgba(214,232,240,.38)",1);}
  /* ventilacion-cenital: lucernarios que abren segun temperatura */
  var vent=temp*0.55;
  for(var vz=0;vz<5;vz++){var z0=1.2+vz*2.8;
    poly([archPt(Math.PI*0.40,z0),archPt(Math.PI*0.60,z0),
          P(Math.cos(Math.PI*0.60)*5.2,Math.sin(Math.PI*0.60)*3.6+vent,z0+2.2),
          P(Math.cos(Math.PI*0.40)*5.2,Math.sin(Math.PI*0.40)*3.6+vent,z0+2.2)],
         "rgba(220,244,252,"+(0.28+vent*0.3)+")","#dfeaf0",2);
    line(archPt(Math.PI*0.5,z0),P(0,3.6+vent,z0+2.2),"rgba(190,215,228,.8)",2);}
  /* arcos + correas + canalon + pilares + tirantes */
  zs.forEach(function(z){c.beginPath();
    for(var ai2=0;ai2<=24;ai2++){var pp3=archPt(ai2/24*Math.PI,z);
      ai2?c.lineTo(pp3[0],pp3[1]):c.moveTo(pp3[0],pp3[1]);}
    c.strokeStyle="rgba(238,248,252,.95)";c.lineWidth=3.4;c.stroke();
    c.strokeStyle="rgba(140,170,185,.8)";c.lineWidth=1.2;c.stroke();});
  for(var ai3=1;ai3<12;ai3++){var aa=ai3/12*Math.PI;
    line(archPt(aa,zs[0]),archPt(aa,zs[zs.length-1]),"rgba(225,242,250,.65)",1.8);} /* correas */
  [-5.2,5.2].forEach(function(cx3){
    line(P(cx3,.12,.4),P(cx3,.12,14.6),"#7d99a8",6);
    line(P(cx3,.20,.4),P(cx3,.20,14.6),"#cfe0e8",2);}); /* canalon */
  zs.forEach(function(z){[-5.2,5.2].forEach(function(px3){
    line(P(px3,0,z),P(px3,1.1,z),"#dfeaf0",4);});}); /* pilares */
  for(var ti=0;ti<5;ti++){line(archPt(0.35,1+ti*3),archPt(Math.PI-0.35,1+ti*3),
    "rgba(200,220,232,.45)",1.2);} /* tirantes */
  /* condensacion: gotitas en el cristal frontal que escurren */
  var cond=0.25+hum*0.75;
  for(var cd=0;cd<190;cd++){var ca=rnd(cd*1.9)*Math.PI,
      cz2=0.7+rnd(cd*4.3)*2.6,cp=archPt(ca,cz2),
      drip=((t*0.05*(0.4+rnd(cd)))+rnd(cd*8))%1;
    if(rnd(cd*2.2)>cond)continue;
    ell([cp[0],cp[1]+drip*26],1.5+rnd(cd*5)*1.6,2+rnd(cd*6)*2,
        "rgba(235,250,255,.75)");
    if(drip>0.15)line([cp[0],cp[1]],[cp[0],cp[1]+drip*26],
        "rgba(235,250,255,.28)",1.4);}
  /* reflejo-especular movil segun sol y camara */
  c.save();c.globalAlpha=0.08+sol*0.17;c.fillStyle="#ffffff";
  var rx0=W*(0.24+sol*0.22)+Math.sin(yaw)*40;
  poly([[rx0,H*.06],[rx0+130,H*.06],[rx0-40,H*.64],[rx0-150,H*.64]],"#ffffff");
  poly([[rx0+230,H*.04],[rx0+290,H*.04],[rx0+150,H*.56],[rx0+100,H*.56]],"#ffffff");
  c.restore();
  /* luz calida interior segun sol y calor */
  c.fillStyle="rgba(255,168,58,"+(temp*sol*0.09)+")";c.fillRect(0,0,W,H);
  /* primer-plano-desenfocado: hojas cercanas en las esquinas */
  c.save();c.globalAlpha=0.55;
  for(var fg=0;fg<7;fg++){foliolo(-30+fg*16,H+24,190+fg*22,-1.15+fg*0.13,
      "rgba(28,92,38,.85)");}
  for(var fg2=0;fg2<7;fg2++){foliolo(W+30-fg2*16,H+24,180+fg2*20,-1.95+fg2*0.13,
      "rgba(24,84,34,.85)");}
  c.restore();
  /* vineta + grano sutil de pelicula */
  var vg=c.createRadialGradient(W/2,H/2,H*0.42,W/2,H/2,H*0.95);
  vg.addColorStop(0,"rgba(0,0,0,0)");vg.addColorStop(1,"rgba(4,18,8,.42)");
  c.fillStyle=vg;c.fillRect(0,0,W,H);
  for(var gn=0;gn<260;gn++)ell([rnd(gn*3.3+Math.floor(t*8))*W,
    rnd(gn*7.9+Math.floor(t*8))*H],.8,.8,"rgba(255,255,255,.05)");
  if(playing&&now-lastLive>1100){lastLive=now;vivir();}
  requestAnimationFrame(draw);}
sync();vivir(); /* demo en marcha al abrir */
requestAnimationFrame(draw);
</script>
</body>
</html>
"""
out = HTML.replace("__CORE__", CORE.rstrip("\n"))
path = os.path.join(HERE, "parche/docs/libro/piloto-agrotech-3d.html")
os.makedirs(os.path.dirname(path), exist_ok=True)
open(path, "w", encoding="utf-8").write(out)
print(path, len(out.encode()))
