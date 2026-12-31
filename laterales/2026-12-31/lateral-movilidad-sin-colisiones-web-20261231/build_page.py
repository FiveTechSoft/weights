#!/usr/bin/env python3
"""Genera piloto-movilidad-3d.html: red de calles WebGL.

Trafico sin colisiones (fases, distancia de seguridad,
cruces protegidos) + angulo aereo diagonal por defecto (captura de Antonio:
avenida en diagonal desde arriba) + 4 calles
transversales con cruces + 2 paralelas, trafico en todas.

Nucleo de aprendizaje identico byte a byte al piloto realista
positivo (se extrae de su pagina); solo cambia el render:
WebGL con iluminacion por pixel, texturas procedurales en
shader, sombras, niebla, emisivos y antialiasing DPR.
"""
import hashlib, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "lateral-movilidad-realismo-web-20261231",
                   "parche/docs/libro/piloto-movilidad-3d.html")
OUT = os.path.join(HERE, "parche/docs/libro/piloto-movilidad-3d.html")
src = open(SRC, encoding="utf-8").read()
core = src.split("/*CORE-BEGIN*/")[1].split("/*CORE-END*/")[0]
assert hashlib.sha256(core.encode()).hexdigest() == \
    "de92f54e255edb3f034ed09facb17735e5587152d3c0d84b094175db673c75d0"

PAGE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Piloto Movilidad 3D — red de calles, avenida principal · WSP-Lang</title>
<style>
:root{color-scheme:dark;--bg:#05070f;--panel:rgba(13,20,40,.82);--line:#26365f;
--txt:#f2f5ff;--mut:#a7b6da;--acc:#ff7eb6;--acc2:#7c5cff;--ok:#2ee6a8;--gold:#ffd166}
*{box-sizing:border-box}
body{margin:0;color:var(--txt);line-height:1.55;
font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
background:radial-gradient(1100px 520px at 12% -8%,#33236e 0,transparent 60%),
radial-gradient(900px 460px at 96% 0,#5e1d44 0,transparent 55%),
linear-gradient(180deg,#070b1a,#05070f 60%)}
.wrap{max-width:1180px;margin:0 auto;padding:1rem 1rem 2.4rem}
nav{display:flex;gap:1.2rem;flex-wrap:wrap;padding:.65rem 0}
nav a{color:var(--mut);text-decoration:none;font-weight:650}
nav a:hover{color:var(--txt)}
.hero{border:1px solid var(--line);border-radius:24px;padding:1.7rem 1.8rem;
background:linear-gradient(135deg,rgba(43,32,96,.72),rgba(94,29,68,.5) 55%,rgba(13,20,40,.86));
box-shadow:0 24px 60px rgba(0,0,0,.45),inset 0 1px 0 rgba(255,255,255,.08)}
.kicker{letter-spacing:.16em;text-transform:uppercase;color:var(--acc);
font-weight:800;font-size:.76rem;margin:0}
h1{font-size:clamp(1.9rem,4.6vw,3rem);margin:.35rem 0;line-height:1.08;
background:linear-gradient(92deg,#fff,#ffc7dd 55%,#b9a7ff);
-webkit-background-clip:text;background-clip:text;color:transparent}
.lead{color:#c9d4f2;max-width:68ch;margin:.4rem 0}
.frase{font-size:1.14rem;font-weight:750;margin:.95rem 0 0}
.slogan{color:var(--gold);font-weight:800;margin:.25rem 0 0}
.badges{display:flex;gap:.5rem;flex-wrap:wrap;margin-top:1rem}
.badges span{border:1px solid rgba(255,255,255,.22);border-radius:999px;
padding:.28rem .75rem;font-size:.8rem;font-weight:700;color:#e7ecff;
background:rgba(255,255,255,.07);backdrop-filter:blur(6px)}
.stage{position:relative;margin-top:1.1rem;border:1px solid var(--line);
border-radius:24px;overflow:hidden;background:#0a0f22;
box-shadow:0 30px 80px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.07)}
canvas{display:block;width:100%;aspect-ratio:16/8.6;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}
.hud{position:absolute;left:16px;top:14px;background:rgba(5,8,20,.68);
border:1px solid rgba(255,255,255,.16);border-radius:16px;padding:.65rem 1rem;
backdrop-filter:blur(10px);box-shadow:0 12px 32px rgba(0,0,0,.4)}
.hud b{font-size:1.75rem;line-height:1;font-variant-numeric:tabular-nums}
.hud span{display:block;color:var(--mut);font-size:.79rem}
.hint{position:absolute;right:16px;bottom:12px;color:#dbe4ff;font-size:.8rem;
background:rgba(5,8,20,.62);border:1px solid rgba(255,255,255,.14);
border-radius:999px;padding:.3rem .85rem;backdrop-filter:blur(8px)}
.live{position:absolute;right:16px;top:14px;display:flex;align-items:center;gap:.45rem;
background:rgba(5,8,20,.62);border:1px solid rgba(255,255,255,.14);
border-radius:999px;padding:.32rem .85rem;font-size:.8rem;font-weight:750;
backdrop-filter:blur(8px)}
.live i{width:9px;height:9px;border-radius:50%;background:var(--ok);
box-shadow:0 0 12px var(--ok);animation:pulso 1.6s infinite}
@keyframes pulso{50%{opacity:.35}}
#fallback{display:none;padding:2.2rem 1.6rem;color:#ffd7e6;font-weight:650}
.grid{display:grid;grid-template-columns:1.12fr .88fr;gap:1rem;margin-top:1rem}
@media(max-width:840px){.grid{grid-template-columns:1fr}canvas{aspect-ratio:4/3.4}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:20px;
padding:1.15rem 1.25rem;backdrop-filter:blur(8px);
box-shadow:0 18px 44px rgba(0,0,0,.35)}
h2{margin:.1rem 0 .7rem;font-size:1.14rem}
label{display:flex;justify-content:space-between;gap:1rem;margin:.6rem 0 .15rem;
color:var(--mut);font-weight:650}
label span:last-child{color:var(--txt);font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--acc);height:1.35rem}
button{background:linear-gradient(135deg,var(--acc),var(--acc2));color:#fff;
border:0;border-radius:13px;padding:.78rem 1.2rem;font-size:1rem;font-weight:800;
cursor:pointer;margin:.5rem .45rem 0 0;box-shadow:0 10px 26px rgba(124,92,255,.35)}
button:hover{filter:brightness(1.1)}
button.ghost{background:rgba(255,255,255,.05);border:1px solid var(--line);
color:var(--txt);box-shadow:none}
.barra{height:12px;background:#18264a;border-radius:6px;margin:2px 0 8px;overflow:hidden}
.barra i{display:block;height:100%;border-radius:6px;
background:linear-gradient(90deg,var(--acc2),var(--acc),var(--gold));
transition:width .55s cubic-bezier(.2,.8,.2,1)}
.peso{display:flex;justify-content:space-between;color:var(--mut);font-size:.9rem}
.peso b{color:var(--txt);font-variant-numeric:tabular-nums}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:.48rem .5rem;text-align:left}
th{color:var(--mut)} .win{color:var(--ok);font-weight:800}
.nota{color:var(--mut)} code{background:#16223f;padding:.12rem .45rem;border-radius:6px}
</style>
</head>
<body>
<div class="wrap">
<nav><a href="index.html">Libro</a><a href="en-vivo.html">Ejemplos en vivo</a>
<a href="ejemplos.html">Probar online</a>
<a href="https://github.com/FiveTechSoft/weights">GitHub</a></nav>
<section class="hero">
<p class="kicker">Piloto en vivo · Movilidad 3D · red de calles · demo en marcha</p>
<h1>El corredor que aprende</h1>
<p class="lead">Una red de calles al atardecer en 3D WebGL de alta calidad,
ya en marcha al abrirla y en ángulo aéreo diagonal por defecto, como la
captura de Antonio: la avenida principal cruza el encuadre en diagonal
desde arriba, con cuatro calles transversales con sus cruces y dos calles paralelas,
con tráfico circulando por todas. Iluminación por píxel, texturas
procedurales, sombras, niebla, reflejos de asfalto mojado, semáforos por fases que
detienen el tráfico sin colisiones: cada vehículo guarda su distancia
de seguridad, cede en los cruces y nunca entra en un cruce ocupado,
peatones, ciclista y bus. El modelo que predice la congestión no viene
entrenado de fábrica: nace aquí, vive episodios y reescribe sus 7 pesos
(14 bytes) con una fórmula cerrada, sin gradientes ni hardware costoso.
Sus pesos se ven también como holograma dentro de la escena.</p>
<p class="frase">Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.</p>
<p class="slogan">Tecnología para mejorar la vida de todos</p>
<div class="badges"><span>7 calles · cruces reales</span><span>Sin colisiones · distancia de seguridad</span><span>Ángulo aéreo diagonal</span><span>WebGL · antialiasing</span>
<span>R² sellado 0,986</span><span>14 bytes</span><span>Sin red · sin librerías</span></div>
</section>

<div class="stage">
<canvas id="escena" aria-label="Red de calles 3D en ángulo aéreo diagonal con la avenida principal y tráfico en vivo"></canvas>
<div id="fallback">Tu navegador no ofrece WebGL, así que la escena 3D no puede
dibujarse aquí. Los controles y los pesos del modelo vivo siguen funcionando
debajo; prueba en un navegador con WebGL para ver la avenida.</div>
<div class="hud"><span>Congestión predicha</span><b id="pred">—</b>
<span id="estado">0 episodios vividos · pesos a cero</span></div>
<div class="live"><i></i>Demo en marcha</div>
<div class="hint">Arrastra para girar · rueda o pellizca para acercar</div>
</div>

<div class="grid">
<section class="panel">
<h2>Rasgos de hoy (muévelos y mira la ciudad)</h2>
<div id="rasgos"></div>
<button id="vivir">Vivir 20 episodios y reescribir pesos</button>
<button id="auto" class="ghost">Vivir en automático</button>
<button id="reiniciar" class="ghost">Reiniciar</button>
<p class="nota">Cada lote de 20 episodios reescribe los pesos delante de ti:
las barras se mueven, el holograma de la escena crece y la predicción se
afina. Datos simulados declarados (la ley oculta y el ruido están en el
código de esta página); lo que se demuestra es el mecanismo, medido abajo
en sellado contra controles a igual coste de bytes.</p>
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
/*CORE-BEGIN*/__CORE__/*CORE-END*/
"use strict";
/*calidad:webgl*/ /*calidad:antialias-dpr*/ /*calidad:iluminacion-pixel*/
/*calidad:especular*/ /*calidad:hemisferica*/ /*calidad:niebla*/
/*calidad:gamma*/ /*calidad:textura-asfalto*/ /*calidad:textura-fachada*/
/*calidad:textura-acera*/ /*calidad:emisivos*/ /*calidad:conos-luz*/
/*calidad:reflejos-mojado*/ /*calidad:sombras-suaves*/
/*calidad:esferas-suaves*/ /*calidad:cilindros*/ /*calidad:balcones*/
/*calidad:locales*/ /*calidad:toldos*/ /*calidad:arboles*/
/*calidad:farolas-halo*/ /*calidad:semaforos*/ /*calidad:ruedas*/
/*calidad:faros*/ /*calidad:pilotos*/ /*calidad:intermitentes*/
/*calidad:bus*/ /*calidad:peatones*/ /*calidad:ciclista*/
/*calidad:nubes*/ /*calidad:skyline*/ /*calidad:sol-halo*/
/*calidad:lluvia*/ /*calidad:charcos*/ /*calidad:cebra*/
/*calidad:carril-bici*/ /*calidad:senales*/ /*calidad:parada-bus*/
/*calidad:fallback-webgl*/ /*calidad:holograma-pesos*/
/*calidad:demo-en-marcha*/ /*calidad:niebla-atmosferica*/
/*calidad:calles-transversales*/ /*calidad:calles-paralelas*/
/*calidad:cruces*/ /*calidad:trafico-calles*/ /*calidad:foco-principal*/
/*calidad:angulo-aereo-diagonal*/ /*calidad:sin-colisiones*/
/*calidad:distancia-seguridad*/ /*calidad:fases-semaforo*/
/*calidad:senales-calle*/ /*calidad:manzanas*/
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
var congestion=0;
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
/* Demo en marcha al abrir: vive episodios sola y reescribe pesos. */
var btnAuto=document.getElementById("auto");
autoTimer=setInterval(function(){vivir();
  if(vividos>=480){vida=[];vividos=0;rng=mulberry32(cfg.semilla);}},1500);
btnAuto.textContent="Parar automático (demo en marcha)";
"""

PAGE += r"""
/* ================= WebGL alta calidad ================= */
var cv=document.getElementById("escena");
var gl=null;
try{gl=cv.getContext("webgl",{antialias:true,alpha:false,powerPreference:"high-performance"})||
       cv.getContext("experimental-webgl",{antialias:true});}catch(e){gl=null;}
var yaw=0.78,pitch=0.82,zoom=1,arrastrando=false,px=0,py=0,tocado=false;
cv.addEventListener("pointerdown",function(e){arrastrando=true;tocado=true;
  px=e.clientX;py=e.clientY;if(cv.setPointerCapture)cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointermove",function(e){if(!arrastrando)return;
  yaw+=(e.clientX-px)*0.005;pitch+=(e.clientY-py)*0.004;
  pitch=Math.max(0.08,Math.min(1.25,pitch));px=e.clientX;py=e.clientY;});
cv.addEventListener("pointerup",function(){arrastrando=false;});
cv.addEventListener("wheel",function(e){e.preventDefault();tocado=true;
  zoom=Math.max(0.65,Math.min(1.9,zoom*(e.deltaY<0?1.09:0.92)));},{passive:false});

var VS=[
"attribute vec3 aPos;attribute vec3 aNor;attribute vec3 aCol;",
"attribute vec2 aUv;attribute float aMat;attribute float aEmis;attribute float aAlpha;",
"uniform mat4 uMVP;",
"varying vec3 vPos;varying vec3 vNor;varying vec3 vCol;varying vec2 vUv;",
"varying float vMat;varying float vEmis;varying float vAlpha;",
"void main(){vPos=aPos;vNor=aNor;vCol=aCol;vUv=aUv;vMat=aMat;",
"vEmis=aEmis;vAlpha=aAlpha;gl_Position=uMVP*vec4(aPos,1.0);}"].join("\n");
var FS=[
"precision highp float;",
"varying vec3 vPos;varying vec3 vNor;varying vec3 vCol;varying vec2 vUv;",
"varying float vMat;varying float vEmis;varying float vAlpha;",
"uniform vec3 uCam;uniform vec3 uSun;uniform float uWet;uniform float uHora;",
"uniform float uEvento;uniform float uTime;",
"float hash21(vec2 p){p=fract(p*vec2(234.34,435.345));",
"p+=dot(p,p+34.23);return fract(p.x*p.y);}",
"float ruido(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.0-2.0*f);",
"float a=hash21(i),b=hash21(i+vec2(1,0)),c=hash21(i+vec2(0,1)),d=hash21(i+vec2(1,1));",
"return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);}",
"void main(){",
"vec3 N=normalize(vNor);vec3 V=normalize(uCam-vPos);",
"float dist=length(uCam-vPos);",
"vec3 base=vCol;float emis=vEmis;float alpha=vAlpha;float shin=24.0;float specK=0.18;",
"if(vMat>9.5&&vMat<10.5){", /* cielo */
"vec3 dir=normalize(vPos-uCam);float h=clamp(dir.y*1.6+0.18,0.0,1.0);",
"vec3 hor=mix(vec3(1.0,0.55,0.30),vec3(0.55,0.25,0.38),uHora);",
"vec3 mid=mix(vec3(0.48,0.34,0.66),vec3(0.20,0.14,0.42),uHora);",
"vec3 zen=mix(vec3(0.13,0.24,0.55),vec3(0.03,0.05,0.20),uHora);",
"vec3 sky=mix(hor,mid,smoothstep(0.0,0.38,h));",
"sky=mix(sky,zen,smoothstep(0.34,0.95,h));",
"float sd=max(dot(dir,normalize(uSun)),0.0);",
"sky+=vec3(1.0,0.55,0.25)*pow(sd,18.0)*0.55;",
"sky+=vec3(1.0,0.75,0.45)*pow(sd,220.0)*1.6;",
"sky+=vec3(1.0,0.9,0.7)*smoothstep(0.9993,0.9997,sd)*2.2;",
"float star=step(0.9985,hash21(floor(dir.xz/max(0.12,dir.y)*90.0)))*uHora*smoothstep(0.25,0.7,dir.y);",
"sky+=vec3(star);gl_FragColor=vec4(pow(sky,vec3(0.9)),1.0);return;}",
"if(vMat>8.5&&vMat<9.5){", /* halo radial */
"float r=length(vUv-vec2(0.5))*2.0;",
"float a=pow(max(0.0,1.0-r),2.4)*alpha;",
"gl_FragColor=vec4(vCol*(1.0+emis),a);return;}",
"if(vMat>0.5&&vMat<1.5){", /* asfalto */
"float n=ruido(vUv*7.0)*0.55+ruido(vUv*34.0)*0.45;",
"float mota=step(0.93,hash21(floor(vUv*90.0)));",
"base*=0.72+n*0.55+mota*0.35;",
"base=mix(base,base*vec3(0.55,0.62,0.85),uWet*0.65);",
"shin=mix(18.0,140.0,uWet);specK=mix(0.10,0.85,uWet);}",
"else if(vMat>1.5&&vMat<2.5){", /* fachada con ventanas */
"vec2 cell=vec2(1.75,2.45);vec2 id=floor(vUv/cell);vec2 f=fract(vUv/cell);",
"float grano=ruido(vUv*3.0)*0.16+ruido(vUv*22.0)*0.08;",
"base*=0.86+grano;",
"float marco=step(f.x,0.06)+step(0.94,f.x)+step(f.y,0.05)+step(0.95,f.y);",
"base*=1.0-clamp(marco,0.0,1.0)*0.22;",
"float enVentana=step(0.20,f.x)*step(f.x,0.80)*step(0.30,f.y)*step(f.y,0.86);",
"float lit=step(hash21(id*1.37+7.0),0.34+0.34*uEvento+0.22*uHora);",
"vec3 cristal=mix(vec3(0.10,0.16,0.30),vec3(0.45,0.62,0.85),ruido(id*3.1));",
"vec3 encendida=mix(vec3(1.0,0.72,0.38),vec3(1.0,0.86,0.58),hash21(id+3.0));",
"vec3 ventana=mix(cristal,encendida,lit);",
"float tienda=step(vUv.y,3.1);",
"ventana=mix(ventana,vec3(1.0,0.80,0.52),tienda*0.85);",
"lit=max(lit,tienda);",
"base=mix(base,ventana,enVentana);",
"emis+=enVentana*lit*1.15;shin=90.0;specK=0.35;}",
"else if(vMat>2.5&&vMat<3.5){", /* acera losas */
"vec2 g=abs(fract(vUv/1.5)-0.5);",
"float junta=smoothstep(0.46,0.5,max(g.x,g.y));",
"base*=0.82+ruido(vUv*16.0)*0.30;base*=1.0-junta*0.35;",
"base=mix(base,base*vec3(0.6,0.68,0.9),uWet*0.5);",
"shin=mix(14.0,80.0,uWet);specK=mix(0.06,0.4,uWet);}",
"else if(vMat>3.5&&vMat<4.5){", /* cesped */
"base*=0.7+ruido(vUv*9.0)*0.5+ruido(vUv*44.0)*0.25;}",
"else if(vMat>4.5&&vMat<5.5){", /* cristal */
"float fres=pow(1.0-max(dot(N,V),0.0),2.0);",
"base=mix(base,vec3(0.65,0.78,0.98),0.35+fres*0.5);",
"shin=160.0;specK=0.9;emis+=0.06;}",
"else if(vMat>6.5&&vMat<7.5){base*=0.8+ruido(vUv*5.0)*0.3;}", /* tejado */
"else if(vMat>10.5&&vMat<11.5){", /* follaje */
"float n=ruido(vPos.xz*4.0+vPos.y*2.0)*0.6+ruido(vPos.xy*11.0)*0.4;",
"base*=0.55+n*0.95;}",
"else if(vMat>11.5&&vMat<12.5){", /* charco espejo */
"float fres=pow(1.0-max(dot(N,V),0.0),1.5);",
"base=mix(vec3(0.16,0.22,0.38),vec3(1.0,0.62,0.38),0.25+fres*0.55);",
"emis+=0.25+fres*0.5;shin=220.0;specK=1.2;}",
"else if(vMat>12.5){shin=120.0;specK=0.75;}", /* metal/pintura coche */
"vec3 L=normalize(uSun);",
"float dif=max(dot(N,L),0.0);",
"float wrap=pow(clamp((dot(N,L)+0.55)/1.55,0.0,1.0),1.6);",
"vec3 hemi=mix(vec3(0.16,0.14,0.22),vec3(0.42,0.46,0.68),N.y*0.5+0.5);",
"vec3 sunCol=mix(vec3(1.25,0.72,0.45),vec3(0.75,0.45,0.55),uHora);",
"vec3 col=base*(hemi*(0.75-0.3*uHora)+sunCol*(dif*0.85+wrap*0.38)*(1.0-0.45*uHora));",
"vec3 H=normalize(L+V);",
"col+=sunCol*pow(max(dot(N,H),0.0),shin)*specK;",
"col+=base*emis*1.7;",
"float fogF=1.0-exp(-dist*dist*0.000055);",
"vec3 fogCol=mix(vec3(0.98,0.58,0.42),vec3(0.30,0.22,0.44),uHora);",
"col=mix(col,fogCol,clamp(fogF,0.0,0.92));",
"col=pow(col,vec3(0.88));",
"gl_FragColor=vec4(col,alpha);}"].join("\n");

var prog=null,loc={},uni={},buf=null;
function compilar(tipo,src){
  var s=gl.createShader(tipo);gl.shaderSource(s,src);gl.compileShader(s);
  if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))return null;return s;}
if(gl){
  var vs=compilar(gl.VERTEX_SHADER,VS),fs=compilar(gl.FRAGMENT_SHADER,FS);
  if(vs&&fs){prog=gl.createProgram();gl.attachShader(prog,vs);
    gl.attachShader(prog,fs);gl.linkProgram(prog);
    if(!gl.getProgramParameter(prog,gl.LINK_STATUS))prog=null;}
  if(prog){
    gl.useProgram(prog);
    ["aPos","aNor","aCol","aUv","aMat","aEmis","aAlpha"].forEach(function(n){
      loc[n]=gl.getAttribLocation(prog,n);});
    ["uMVP","uCam","uSun","uWet","uHora","uEvento","uTime"].forEach(function(n){
      uni[n]=gl.getUniformLocation(prog,n);});
    buf=gl.createBuffer();
    gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);
  }
}
if(!prog){document.getElementById("fallback").style.display="block";
  cv.style.display="none";}

/* ---------- geometria (buffers preasignados, plantillas) ---------- */
function bufNuevo(){return{a:new Float32Array(1<<21),n:0};}
var O=bufNuevo(),T=bufNuevo(),A=bufNuevo(),dest=O;
var camRight=[1,0,0],camUp=[0,1,0],camPos=[0,10,40];
var cacheCol={};
function C(hex){if(cacheCol[hex])return cacheCol[hex];
  var n=parseInt(hex.slice(1),16);
  var c=[((n>>16)&255)/255,((n>>8)&255)/255,(n&255)/255];
  cacheCol[hex]=c;return c;}
function rot(p,r){if(!r)return p;var x=p[0],y=p[1],z=p[2],c,s,t;
  if(r.x){c=Math.cos(r.x);s=Math.sin(r.x);t=y*c-z*s;z=y*s+z*c;y=t;}
  if(r.y){c=Math.cos(r.y);s=Math.sin(r.y);t=x*c+z*s;z=-x*s+z*c;x=t;}
  if(r.z){c=Math.cos(r.z);s=Math.sin(r.z);t=x*c-y*s;y=x*s+y*c;x=t;}
  return[x,y,z];}
function vert(x,y,z,nx,ny,nz,col,u,v,mat,emis,alpha){
  if(dest.n+14>dest.a.length){var na=new Float32Array(dest.a.length*2);
    na.set(dest.a);dest.a=na;}
  var a=dest.a,i=dest.n;dest.n=i+14;
  a[i]=x;a[i+1]=y;a[i+2]=z;a[i+3]=nx;a[i+4]=ny;a[i+5]=nz;
  a[i+6]=col[0];a[i+7]=col[1];a[i+8]=col[2];a[i+9]=u;a[i+10]=v;
  a[i+11]=mat||0;a[i+12]=emis||0;a[i+13]=alpha==null?1:alpha;}
function quad(p1,p2,p3,p4,n,col,u1,v1,u2,v2,u3,v3,u4,v4,mat,emis,alpha){
  vert(p1[0],p1[1],p1[2],n[0],n[1],n[2],col,u1,v1,mat,emis,alpha);
  vert(p2[0],p2[1],p2[2],n[0],n[1],n[2],col,u2,v2,mat,emis,alpha);
  vert(p3[0],p3[1],p3[2],n[0],n[1],n[2],col,u3,v3,mat,emis,alpha);
  vert(p1[0],p1[1],p1[2],n[0],n[1],n[2],col,u1,v1,mat,emis,alpha);
  vert(p3[0],p3[1],p3[2],n[0],n[1],n[2],col,u3,v3,mat,emis,alpha);
  vert(p4[0],p4[1],p4[2],n[0],n[1],n[2],col,u4,v4,mat,emis,alpha);}
function caja(cx,cy,cz,sx,sy,sz,col,mat,emis,alpha,r,matTop){
  var hx=sx/2,hy=sy/2,hz=sz/2,off=cx*0.37+cz*0.61;
  var esq=[[-hx,-hy,-hz],[hx,-hy,-hz],[hx,-hy,hz],[-hx,-hy,hz],
           [-hx,hy,-hz],[hx,hy,-hz],[hx,hy,hz],[-hx,hy,hz]];
  var P=esq.map(function(p){var q=rot(p,r);return[cx+q[0],cy+q[1],cz+q[2]];});
  var y0=cy-hy,y1=cy+hy;
  quad(P[3],P[2],P[6],P[7],rot([0,0,1],r),col,
    off+cx-hx,y0,off+cx+hx,y0,off+cx+hx,y1,off+cx-hx,y1,mat,emis,alpha);
  quad(P[1],P[0],P[4],P[5],rot([0,0,-1],r),col,
    off+cx+hx,y0,off+cx-hx,y0,off+cx-hx,y1,off+cx+hx,y1,mat,emis,alpha);
  quad(P[2],P[1],P[5],P[6],rot([1,0,0],r),col,
    off+cz+hz,y0,off+cz-hz,y0,off+cz-hz,y1,off+cz+hz,y1,mat,emis,alpha);
  quad(P[0],P[3],P[7],P[4],rot([-1,0,0],r),col,
    off+cz-hz,y0,off+cz+hz,y0,off+cz+hz,y1,off+cz-hz,y1,mat,emis,alpha);
  quad(P[7],P[6],P[5],P[4],rot([0,1,0],r),col,
    cx-hx,cz+hz,cx+hx,cz+hz,cx+hx,cz-hz,cx-hx,cz-hz,
    matTop!=null?matTop:mat,emis,alpha);
  quad(P[0],P[1],P[2],P[3],rot([0,-1,0],r),col,
    cx-hx,cz-hz,cx+hx,cz-hz,cx+hx,cz+hz,cx-hx,cz+hz,mat,emis,alpha);}
function suelo(cx,cz,sx,sz,col,mat,emis,alpha,y){
  y=y||0;
  quad([cx-sx/2,y,cz+sz/2],[cx+sx/2,y,cz+sz/2],[cx+sx/2,y,cz-sz/2],
    [cx-sx/2,y,cz-sz/2],[0,1,0],col,
    cx-sx/2,cz+sz/2,cx+sx/2,cz+sz/2,cx+sx/2,cz-sz/2,cx-sx/2,cz-sz/2,
    mat,emis,alpha);}
var trigCache={};
function trig(seg){if(trigCache[seg])return trigCache[seg];
  var co=[],si=[];for(var i=0;i<=seg;i++){var a=i/seg*Math.PI*2;
    co.push(Math.cos(a));si.push(Math.sin(a));}
  trigCache[seg]={co:co,si:si};return trigCache[seg];}
function cilindro(cx,cy,cz,r,h,col,mat,emis,alpha,eje,seg,r2,abierto){
  seg=seg||12;if(r2==null)r2=r;
  var w=eje==="x"?[1,0,0]:eje==="z"?[0,0,1]:[0,1,0];
  var u=eje==="y"?[1,0,0]:[0,1,0];
  var v=eje==="x"?[0,0,1]:eje==="z"?[1,0,0]:[0,0,1];
  var tr=trig(seg),hh=h/2;
  for(var i=0;i<seg;i++){
    var c1=tr.co[i],s1=tr.si[i],c2=tr.co[i+1],s2=tr.si[i+1];
    var n1x=u[0]*c1+v[0]*s1,n1y=u[1]*c1+v[1]*s1,n1z=u[2]*c1+v[2]*s1;
    var n2x=u[0]*c2+v[0]*s2,n2y=u[1]*c2+v[1]*s2,n2z=u[2]*c2+v[2]*s2;
    var p1x=cx+u[0]*c1*r+v[0]*s1*r-w[0]*hh,p1y=cy+u[1]*c1*r+v[1]*s1*r-w[1]*hh,
        p1z=cz+u[2]*c1*r+v[2]*s1*r-w[2]*hh;
    var p2x=cx+u[0]*c2*r+v[0]*s2*r-w[0]*hh,p2y=cy+u[1]*c2*r+v[1]*s2*r-w[1]*hh,
        p2z=cz+u[2]*c2*r+v[2]*s2*r-w[2]*hh;
    var p3x=cx+u[0]*c2*r2+v[0]*s2*r2+w[0]*hh,p3y=cy+u[1]*c2*r2+v[1]*s2*r2+w[1]*hh,
        p3z=cz+u[2]*c2*r2+v[2]*s2*r2+w[2]*hh;
    var p4x=cx+u[0]*c1*r2+v[0]*s1*r2+w[0]*hh,p4y=cy+u[1]*c1*r2+v[1]*s1*r2+w[1]*hh,
        p4z=cz+u[2]*c1*r2+v[2]*s1*r2+w[2]*hh;
    vert(p1x,p1y,p1z,n1x,n1y,n1z,col,i,0,mat,emis,alpha);
    vert(p2x,p2y,p2z,n2x,n2y,n2z,col,i+1,0,mat,emis,alpha);
    vert(p3x,p3y,p3z,n2x,n2y,n2z,col,i+1,1,mat,emis,alpha);
    vert(p1x,p1y,p1z,n1x,n1y,n1z,col,i,0,mat,emis,alpha);
    vert(p3x,p3y,p3z,n2x,n2y,n2z,col,i+1,1,mat,emis,alpha);
    vert(p4x,p4y,p4z,n1x,n1y,n1z,col,i,1,mat,emis,alpha);
    if(!abierto){
      vert(cx+w[0]*hh,cy+w[1]*hh,cz+w[2]*hh,w[0],w[1],w[2],col,0.5,0.5,mat,emis,alpha);
      vert(p4x,p4y,p4z,w[0],w[1],w[2],col,0,0,mat,emis,alpha);
      vert(p3x,p3y,p3z,w[0],w[1],w[2],col,1,0,mat,emis,alpha);
      vert(cx-w[0]*hh,cy-w[1]*hh,cz-w[2]*hh,-w[0],-w[1],-w[2],col,0.5,0.5,mat,emis,alpha);
      vert(p2x,p2y,p2z,-w[0],-w[1],-w[2],col,1,0,mat,emis,alpha);
      vert(p1x,p1y,p1z,-w[0],-w[1],-w[2],col,0,0,mat,emis,alpha);}}}
var esferaCache={};
function plantillaEsfera(lat,lon){
  var k=lat+"x"+lon;if(esferaCache[k])return esferaCache[k];
  var pts=[];
  function P(la,lo){var phi=la/lat*Math.PI,theta=lo/lon*Math.PI*2;
    return[Math.sin(phi)*Math.cos(theta),Math.cos(phi),
           Math.sin(phi)*Math.sin(theta),lo,la];}
  for(var i=0;i<lat;i++)for(var j=0;j<lon;j++){
    var a=P(i,j),b=P(i,j+1),c=P(i+1,j+1),d=P(i+1,j);
    pts.push(a,b,c,a,c,d);}
  esferaCache[k]=pts;return pts;}
function esfera(cx,cy,cz,rx,ry,rz,col,mat,emis,alpha,lat,lon){
  var pts=plantillaEsfera(lat||8,lon||11);
  for(var i=0;i<pts.length;i++){var p=pts[i];
    vert(cx+p[0]*rx,cy+p[1]*ry,cz+p[2]*rz,p[0],p[1],p[2],col,
      p[3],p[4],mat,emis,alpha);}}
function disco(cx,cz,rx,rz,col,alpha,y,emis,mat){
  y=y==null?0.02:y;var seg=20,tr=trig(seg);
  for(var i=0;i<seg;i++){
    vert(cx,y,cz,0,1,0,col,0.5,0.5,mat||0,emis||0,alpha);
    vert(cx+tr.co[i]*rx,y,cz+tr.si[i]*rz,0,1,0,col,0,0,mat||0,emis||0,alpha);
    vert(cx+tr.co[i+1]*rx,y,cz+tr.si[i+1]*rz,0,1,0,col,1,0,mat||0,emis||0,alpha);}}
function halo(cx,cy,cz,tam,col,alpha,emis){
  var r=camRight,u=camUp,h=tam/2;
  function q(sr,su){return[cx+r[0]*sr*h+u[0]*su*h,cy+r[1]*sr*h+u[1]*su*h,
    cz+r[2]*sr*h+u[2]*su*h];}
  var n=[r[1]*u[2]-r[2]*u[1],r[2]*u[0]-r[0]*u[2],r[0]*u[1]-r[1]*u[0]];
  quad(q(-1,-1),q(1,-1),q(1,1),q(-1,1),n,col,0,0,1,0,1,1,0,1,
    9,emis==null?0.8:emis,alpha);}
/* ---------- ciudad determinista ---------- */
var paleta=["#9a6a4e","#7186a8","#b09a76","#64779c","#8a5560","#5c7d76",
  "#b3947c","#5e6c92","#7d6a8f","#a87a5a"];
/* red de calles: avenida principal (x=0) + transversales + paralelas */
var CALLES_T=[-56,-24,26,58];      /* transversales, cruzan la avenida */
var CALLES_P=[-30,30];             /* paralelas laterales */
var ciudad=[],rngC=mulberry32(777);
var manzanas=[[-92,-61.5],[-50.5,-29.5],[-18.5,20.5],[31.5,52.5],[63.5,86]];
for(var lado=-1;lado<=1;lado+=2)manzanas.forEach(function(mz,mi){
  var largoMz=mz[1]-mz[0],nEd=Math.max(2,Math.round(largoMz/11));
  for(var bi=0;bi<nEd;bi++){
    ciudad.push({x:lado*(15+rngC()*4),z:mz[0]+largoMz*(bi+0.5)/nEd,
      w:7+rngC()*4.5,d:6.5+rngC()*3.5,h:11+rngC()*27,
      color:paleta[Math.floor(rngC()*paleta.length)],
      balcones:rngC()<0.7,sem:Math.floor(rngC()*1e6),
      rotulo:["#ff7eb6","#2ee6a8","#ffd166","#4cc9f0","#ff9f5a"][(bi+mi)%5]});}
  /* fila trasera mirando a la calle paralela */
  for(var bj=0;bj<nEd;bj++){
    ciudad.push({x:lado*(39+rngC()*5),z:mz[0]+largoMz*(bj+0.5)/nEd+(rngC()-0.5)*3,
      w:8+rngC()*5,d:7+rngC()*3.5,h:13+rngC()*30,
      color:paleta[Math.floor(rngC()*paleta.length)],
      balcones:rngC()<0.6,sem:Math.floor(rngC()*1e6),
      rotulo:["#2ee6a8","#ffd166","#4cc9f0","#ff9f5a","#ff7eb6"][(bj+mi)%5]});}});
var arboles=[];
function lejosDeCruce(z){return CALLES_T.every(function(cz){return Math.abs(z-cz)>7;});}
for(var az=-72;az<78;az+=10.4){
  if(lejosDeCruce(az))arboles.push({x:-9.6,z:az+((az*7)%3),s:0.9+((az*13)%10)/22});
  if(lejosDeCruce(az+4.2))arboles.push({x:9.6,z:az+4.2+((az*5)%2),s:0.9+((az*11)%10)/22});}
/* arboles en aceras de transversales y paralelas */
CALLES_T.forEach(function(cz){for(var tx=-42;tx<=42;tx+=12){
  if(Math.abs(tx)<12)continue;
  arboles.push({x:tx,z:cz-6.4,s:0.85+((tx*7+cz)%10)/26});
  arboles.push({x:tx+6,z:cz+6.4,s:0.85+((tx*11+cz)%10)/26});}});
CALLES_P.forEach(function(px){for(var pz=-80;pz<82;pz+=16){
  if(lejosDeCruce(pz))arboles.push({x:px+(px<0?-5.4:5.4),z:pz,s:0.9+((pz*7)%10)/24});}});
/* ===== trafico sin colisiones =====
   Semáforos por fases (norte-sur / este-oeste con ámbar y
   despeje), distancia de seguridad con seguimiento del de
   delante en cada carril (incluido el retorno al principio de
   la calle) y prohibición de entrar en un cruce ocupado o sin
   hueco para salir de él. El avance de cada vehículo se
   recorta siempre a esos límites: no puede alcanzar al de
   delante ni cruzar una línea de parada activa. */
var coloresCoche=["#c9d1e0","#2b3a67","#a12336","#eef0f4","#23242c","#c07a38",
  "#37604a","#dcdcdc","#8c2450","#2a5d84","#e0a81c","#5a4a8f"];
var vehiculos=[],coches=[],cochesCalles=[];
var GAP_MIN=1.1,congestionForzada=null;
var CALLES_NS=[{c:0,mitad:6.9},{c:-30,mitad:4.1},{c:30,mitad:4.1}];
function faseEje(eje){var c=t%30;
  if(eje==="ns")return c<10?"verde":(c<12?"amarillo":"rojo");
  return (c>=15&&c<25)?"verde":((c>=25&&c<27)?"amarillo":"rojo");}
function posDe(veh,sv){var coord=veh.dir*(sv-veh.L/2);
  return veh.eje==="ns"?{x:veh.carril,z:coord}:{x:coord,z:veh.carril};}
function actualizarPos(veh){var p=posDe(veh,veh.s);veh.x=p.x;veh.z=p.z;}
function enAlgunCruce(veh,sv){var p=posDe(veh,sv);
  if(veh.eje==="ns")return CALLES_T.some(function(cz){
    return Math.abs(p.z-cz)<4.5+veh.len/2+0.5;});
  return CALLES_NS.some(function(cn){
    return Math.abs(p.x-cn.c)<cn.mitad+veh.len/2+0.5;});}
function crearCarril(eje,carril,dir,L,n,conBus,rng,offset){
  var lista=[];
  for(var i=0;i<n;i++){
    var bus=conBus&&(i%4===1);
    var veh={eje:eje,carril:carril,dir:dir,L:L,bus:bus,
      len:bus?8.2:3.9,ancho:bus?2.5:1.92,
      color:coloresCoche[Math.floor(rng()*coloresCoche.length)],
      v:0,vBase:bus?5.0+rng()*1.1:6.0+rng()*2.6,
      giro:rng()*7,frena:false,inter:Math.floor(rng()*7)===3,
      s:0,x:0,z:0,recorrido:0,delante:null};
    var sv=offset+i*L/n+(rng()-0.5)*4;
    sv=((sv%L)+L)%L;
    var intentos=0;
    while(enAlgunCruce(veh,sv)&&intentos<40){sv=(sv+2.5)%L;intentos++;}
    veh.s=sv;actualizarPos(veh);
    lista.push(veh);vehiculos.push(veh);
    (eje==="ns"?coches:cochesCalles).push(veh);}
  lista.sort(function(a,b){return a.s-b.s;});
  for(var j=0;j<lista.length;j++)
    lista[j].delante=lista[(j+1)%lista.length];
  return lista;}
var rngV=mulberry32(4242);
/* avenida: bus solo en carriles interiores, lejos del ciclista */
crearCarril("ns",-4.7,1,164,7,false,rngV,8);
crearCarril("ns",-1.6,1,164,7,true,rngV,31);
crearCarril("ns",1.6,-1,164,7,true,rngV,55);
crearCarril("ns",4.7,-1,164,7,false,rngV,79);
/* paralelas */
CALLES_P.forEach(function(px,pi2){
  crearCarril("ns",px-1.9,1,184,5,false,rngV,14+pi2*47);
  crearCarril("ns",px+1.9,-1,184,5,false,rngV,66+pi2*39);});
/* transversales */
CALLES_T.forEach(function(cz,ti){
  crearCarril("ew",cz-1.95,1,104,4,false,rngV,6+ti*17);
  crearCarril("ew",cz+1.95,-1,104,4,false,rngV,38+ti*13);});
function cajasOcupadas(){
  var ocup={};
  vehiculos.forEach(function(veh){
    if(veh.eje==="ns"){
      var si=veh.carril<-10?1:(veh.carril>10?2:0);
      CALLES_T.forEach(function(cz,ci){
        if(Math.abs(veh.z-cz)<4.5+veh.len/2)ocup[si+"-"+ci]="ns";});
    }else{
      var ci2=CALLES_T.indexOf(veh.carril+1.95);
      if(ci2<0)ci2=CALLES_T.indexOf(veh.carril-1.95);
      CALLES_NS.forEach(function(cn,si2){
        if(Math.abs(veh.x-cn.c)<cn.mitad+veh.len/2)
          ocup[si2+"-"+ci2]="ew";});}});
  return ocup;}
function pasoTrafico(dt){
  var x=rasgosHoy(),lluvia=x[1];
  var cong=congestionForzada==null?congestion:congestionForzada;
  var ocup=cajasOcupadas();
  vehiculos.forEach(function(veh){
    var vDes=veh.vBase*(1-0.45*cong)*(lluvia>0.6?0.75:1);
    var vObj=vDes,avanceMax=1e9;
    var frente=veh.s+veh.len/2;
    /* distancia de seguridad con el de delante (circular) */
    var del=veh.delante;
    var gap=((del.s-del.len/2-frente)%veh.L+veh.L)%veh.L;
    avanceMax=Math.min(avanceMax,gap-GAP_MIN);
    vObj=Math.min(vObj,del.v+Math.sqrt(14*Math.max(gap-GAP_MIN-1.5,0)));
    /* cruces por delante: semáforo, caja ocupada, salida bloqueada */
    var cruces=[];
    if(veh.eje==="ns"){
      var si=veh.carril<-10?1:(veh.carril>10?2:0);
      CALLES_T.forEach(function(cz,ci){
        var coordParada=veh.dir>0?cz-5.0:cz+5.0;
        cruces.push({stopS:veh.dir*coordParada+veh.L/2,anchoCaja:9,
          ocupado:ocup[si+"-"+ci]==="ew"});});
    }else{
      var ci2=CALLES_T.indexOf(veh.carril+1.95);
      if(ci2<0)ci2=CALLES_T.indexOf(veh.carril-1.95);
      CALLES_NS.forEach(function(cn,si2){
        var coordParada=veh.dir>0?cn.c-cn.mitad-0.5:cn.c+cn.mitad+0.5;
        cruces.push({stopS:veh.dir*coordParada+veh.L/2,
          anchoCaja:2*cn.mitad,ocupado:ocup[si2+"-"+ci2]==="ns"});});}
    cruces.forEach(function(cr){
      var d=((cr.stopS-frente)%veh.L+veh.L)%veh.L;
      if(d>45)return;
      var debeParar=faseEje(veh.eje)==="rojo"||cr.ocupado||
        (d<7&&gap<cr.anchoCaja+veh.len+GAP_MIN+1);
      if(debeParar){
        avanceMax=Math.min(avanceMax,d-0.25);
        vObj=Math.min(vObj,Math.sqrt(14*Math.max(d-0.25,0)));}});
    var vNueva=veh.v+Math.max(-8*dt,Math.min(3.2*dt,vObj-veh.v));
    if(vNueva<0)vNueva=0;
    var avance=vNueva*dt;
    if(avance>avanceMax){avance=Math.max(avanceMax,0);
      vNueva=dt>0?avance/dt:0;}
    veh.frena=vObj<veh.v-0.4||(avanceMax<0.6&&veh.v>0.5);
    veh.v=vNueva;veh.s=(veh.s+avance)%veh.L;
    veh.giro+=avance/0.36;veh.recorrido+=avance;
    actualizarPos(veh);});}
/* gancho de verificación: avanzar solo el tráfico y leer cajas */
if(typeof window!=="undefined")window.__trafico={
  paso:function(dt){t+=dt;pasoTrafico(dt);},
  fijarCongestion:function(c){congestionForzada=c;},
  fase:faseEje,
  vehiculos:function(){return vehiculos.map(function(veh){
    var hx=veh.eje==="ns"?veh.ancho/2:veh.len/2;
    var hz=veh.eje==="ns"?veh.len/2:veh.ancho/2;
    return{x0:veh.x-hx,x1:veh.x+hx,z0:veh.z-hz,z1:veh.z+hz,
      eje:veh.eje,carril:veh.carril,dir:veh.dir,v:veh.v,
      recorrido:veh.recorrido};});}};
var peatones=[],rngP=mulberry32(5150);
var coloresRopa=["#e4572e","#2a9d8f","#e9c46a","#6a4c93","#ef476f","#118ab2",
  "#f4f1de","#3d405b"];
for(var pi=0;pi<16;pi++)peatones.push({x:(pi%2?9.15:-9.15),
  z:-70+rngP()*140,dir:pi%3?-1:1,v:0.5+rngP()*0.55,
  color:coloresRopa[pi%coloresRopa.length],fase:rngP()*7,
  piel:["#f2c49b","#c68863","#8d5a3b","#e8b48c"][pi%4]});
var ciclista={z:-46,v:2.4,giro:0};
var nubes=[],rngN=mulberry32(2024);
for(var ni=0;ni<10;ni++)nubes.push({x:-160+rngN()*320,y:52+rngN()*38,
  z:-190+rngN()*120,s:16+rngN()*26,v:0.5+rngN()*0.9});
var charcos=[[-3,-40],[2.6,-14],[-1.6,9],[4.1,34],[-4.3,52],[0.6,-58],[3.4,-70]];
var gotas=[],rngG=mulberry32(31337);
for(var gi=0;gi<280;gi++)gotas.push({x:-26+rngG()*52,y:rngG()*26,z:-80+rngG()*150,
  v:15+rngG()*9});
var t=0;
var SEMAFOROS=[[-7.85,-27.6,1],[7.85,30.6,-1],[-7.85,22.4,-1],[7.85,-20.4,1],
  [-7.85,-59.6,1],[7.85,-52.4,-1],[-7.85,61.6,-1],[7.85,54.4,1]];
function estadoSemaforo(dir){return faseEje("ns");}

var cacheO=null,cacheT=null,cacheA=null;
var SO=bufNuevo(),ST=bufNuevo(),SA=bufNuevo();
var bufSO=null,bufST=null,bufSA=null;
function construirEstatico(){
  dest=O;
  /* cielo: caja envolvente con shader de atardecer */
  dest=O;
  caja(0,60,-30,560,320,560,C("#33406e"),10,0,1,null,10);
  /* skyline lejano entre niebla */
  var rngS=mulberry32(606);
  for(var sx=-150;sx<160;sx+=13){var sh=24+rngS()*58;
    caja(sx,sh/2,-168-rngS()*36,9+rngS()*7,sh,10,C("#3c4470"),2,0,1,null,7);}
  for(var sx2=-150;sx2<160;sx2+=17){var sh2=18+rngS()*40;
    caja(sx2,sh2/2,132+rngS()*30,10+rngS()*7,sh2,10,C("#343c66"),2,0,1,null,7);}
  /* suelo base, cesped, aceras con losas y bordillos */
  suelo(0,-6,340,340,C("#2c4234"),4,0,1,-0.06);
  suelo(-24,-6,30,190,C("#33513c"),4,0,1,-0.03);
  suelo(24,-6,30,190,C("#33513c"),4,0,1,-0.03);
  caja(-8.9,0.09,-6,3.4,0.18,190,C("#8d94a6"),3,0,1,null,3);
  caja(8.9,0.09,-6,3.4,0.18,190,C("#8d94a6"),3,0,1,null,3);
  caja(-7.05,0.12,-6,0.3,0.24,190,C("#c3c9d6"),3,0,1,null,3);
  caja(7.05,0.12,-6,0.3,0.24,190,C("#c3c9d6"),3,0,1,null,3);
  /* calzada asfalto procedural, carril bici, marcas, cebra */
  suelo(0,-6,13.8,190,C("#2a2f3d"),1,0,1,0.0);
  suelo(6.05,-6,1.15,190,C("#1f7a55"),0,0.03,0.92,0.012);
  suelo(-6.72,-6,0.2,190,C("#f0ead2"),0,0.12,0.95,0.014);
  suelo(6.72,-6,0.2,190,C("#f0ead2"),0,0.12,0.95,0.014);
  suelo(0,-6,0.26,190,C("#e8c85a"),0,0.14,0.95,0.014);
  for(var lz=-92;lz<84;lz+=6.4)for(var ll=-1;ll<=1;ll+=2)
    suelo(ll*3.15,lz,0.18,3.1,C("#f2f2ec"),0,0.1,0.9,0.014);
  [-52,-8,38].forEach(function(az){[-4.7,-1.6,1.6,4.7].forEach(function(lx){
    var dir=lx<0?1:-1;
    suelo(lx,az,0.3,2.7,C("#f2f2ec"),0,0.08,0.85,0.015);
    suelo(lx,az+dir*2.9,1.25,0.85,C("#f2f2ec"),0,0.08,0.85,0.015);});});
  [-24,26].forEach(function(cz){
    for(var cx=-6.1;cx<6.4;cx+=1.62)
      suelo(cx,cz,0.98,3.4,C("#f6f6f0"),0,0.1,0.92,0.016);
    suelo(-3.45,cz-2.5,6.7,0.42,C("#f6f6f0"),0,0.1,0.95,0.016);
    suelo(3.45,cz+2.5,6.7,0.42,C("#f6f6f0"),0,0.1,0.95,0.016);});
  /* ===== red de calles: transversales con cruces + paralelas ===== */
  CALLES_T.forEach(function(cz){
    /* calzada transversal que cruza la avenida y las paralelas */
    suelo(0,cz,104,9,C("#2a2f3d"),1,0,1,0.004);
    /* aceras por tramos, sin invadir la avenida */
    [-1,1].forEach(function(sd){
      caja(sd*30.8,0.09,cz-6.1,41.6,0.18,3.2,C("#8d94a6"),3,0,1,null,3);
      caja(sd*30.8,0.09,cz+6.1,41.6,0.18,3.2,C("#8d94a6"),3,0,1,null,3);
      caja(sd*30.8,0.12,cz-4.65,41.6,0.24,0.3,C("#c3c9d6"),3,0,1,null,3);
      caja(sd*30.8,0.12,cz+4.65,41.6,0.24,0.3,C("#c3c9d6"),3,0,1,null,3);});
    /* linea central discontinua y bordes */
    for(var mx=-50;mx<52;mx+=6.4){if(Math.abs(mx)<8)continue;
      suelo(mx,cz,3.1,0.18,C("#f2f2ec"),0,0.1,0.9,0.016);}
    suelo(0,cz-4.25,104,0.2,C("#f0ead2"),0,0.12,0.95,0.015);
    suelo(0,cz+4.25,104,0.2,C("#f0ead2"),0,0.12,0.95,0.015);
    /* cebra sobre la transversal junto a la avenida, ambos lados */
    [-1,1].forEach(function(sd){for(var zo=-3.6;zo<=3.61;zo+=1.8)
      suelo(sd*9.1,cz+zo,2.7,0.95,C("#f6f6f0"),0,0.1,0.92,0.017);});
    /* flechas de carril en la transversal */
    [-18,18].forEach(function(fx){var fd=fx<0?1:-1;
      suelo(fx,cz-fd*1.95,2.7,0.3,C("#f2f2ec"),0,0.08,0.85,0.016);
      suelo(fx+fd*2.2,cz-fd*1.95,0.9,1.3,C("#f2f2ec"),0,0.08,0.85,0.016);});
    /* farolas de la transversal */
    for(var fx2=-44;fx2<=44;fx2+=14.5){if(Math.abs(fx2)<11)continue;
      [-1,1].forEach(function(sd){
        cilindro(fx2,2.9,cz+sd*5.5,0.09,5.8,C("#8b96ae"),13,0,1,"y",8);
        caja(fx2,5.78,cz+sd*4.95,0.12,0.12,1.25,C("#8b96ae"),13,0,1);
        esfera(fx2,5.58,cz+sd*4.4,0.2,0.13,0.2,C("#ffe9a8"),0,1.7,1);});}
    /* senal de calle en la esquina del cruce */
    [[-8.6,-5.6],[8.6,5.6]].forEach(function(es){
      cilindro(es[0],1.7,cz+es[1],0.07,3.4,C("#9aa4ba"),13,0,1,"y",8);
      caja(es[0],3.35,cz+es[1],2.3,0.5,0.1,C("#1d5c8f"),0,0.55,1);
      caja(es[0],3.35,cz+es[1]+(es[1]<0?0.07:-0.07),2.0,0.3,0.05,
        C("#eaf4ff"),0,0.8,1);});});
  CALLES_P.forEach(function(px){
    /* calzada paralela, aceras, bordillos */
    suelo(px,-6,8,196,C("#2a2f3d"),1,0,1,0.003);
    caja(px-5.1,0.09,-6,2.2,0.18,196,C("#8d94a6"),3,0,1,null,3);
    caja(px+5.1,0.09,-6,2.2,0.18,196,C("#8d94a6"),3,0,1,null,3);
    suelo(px-3.75,-6,0.2,196,C("#f0ead2"),0,0.12,0.95,0.014);
    suelo(px+3.75,-6,0.2,196,C("#f0ead2"),0,0.12,0.95,0.014);
    for(var pz2=-96;pz2<88;pz2+=6.4){
      if(CALLES_T.some(function(cz){return Math.abs(pz2-cz)<6;}))continue;
      suelo(px,pz2,0.18,3.1,C("#f2f2ec"),0,0.1,0.9,0.015);}
    /* farolas de la paralela */
    for(var pz3=-82;pz3<84;pz3+=22){if(!lejosDeCruce(pz3))continue;
      cilindro(px-4.6,2.9,pz3,0.09,5.8,C("#8b96ae"),13,0,1,"y",8);
      caja(px-4.05,5.78,pz3,1.25,0.12,0.12,C("#8b96ae"),13,0,1);
      esfera(px-3.5,5.58,pz3,0.2,0.13,0.2,C("#ffe9a8"),0,1.7,1);}});
  /* edificios: fachada shader, parapeto, locales, toldos, balcones */
  ciudad.forEach(function(ed){
    var frenteX=ed.x+(ed.x<0?ed.w/2:-ed.w/2);
    var dirF=ed.x<0?1:-1;
    /* sombra larga al atardecer */
    dest=T;disco(ed.x+3.2,ed.z+1.5,ed.w*0.85,ed.d*0.8,C("#05070f"),0.34,0.015,0);
    dest=O;
    caja(ed.x,ed.h/2,ed.z,ed.w,ed.h,ed.d,C(ed.color),2,0,1,null,7);
    caja(ed.x,ed.h+0.22,ed.z,ed.w+0.45,0.45,ed.d+0.45,C("#4a4250"),7,0,1,null,7);
    caja(ed.x-ed.w*0.22,ed.h+0.85,ed.z-ed.d*0.2,1.5,0.9,1.5,C("#9aa0ae"),13,0,1);
    if(ed.sem%3===0)caja(ed.x+ed.w*0.25,ed.h+0.8,ed.z+ed.d*0.22,2.0,0.8,1.4,
      C("#7c8496"),13,0,1);
    if(ed.sem%4===0){cilindro(ed.x,ed.h+2.4,ed.z,0.05,4.2,C("#c8ccd6"),13,0,1,"y",6);
}
    /* local comercial: escaparate emisivo, rotulo y toldo */
    caja(frenteX+dirF*0.16,1.35,ed.z,0.32,2.7,ed.d*0.82,C("#ffd9a0"),5,0.85,1);
    caja(frenteX+dirF*0.22,3.15,ed.z,0.4,0.62,ed.d*0.86,C(ed.rotulo),0,1.15,1);
    caja(frenteX+dirF*0.85,2.78,ed.z,1.55,0.1,ed.d*0.8,C(ed.rotulo),0,0.12,1,
      {z:dirF*0.38});
    /* balcones con barandilla */
    if(ed.balcones){var rngB=mulberry32(ed.sem);
      for(var fy=6;fy<ed.h-1.5;fy+=7.2)for(var fz=-ed.d/2+1.6;fz<ed.d/2-0.8;fz+=4.3){
        if(rngB()<0.45)continue;
        caja(frenteX+dirF*0.55,fy,ed.z+fz,1.1,0.16,2.1,C("#a8aebc"),13,0,1);
        caja(frenteX+dirF*1.08,fy+0.48,ed.z+fz,0.07,0.85,2.1,C("#565e72"),13,0,1);
        caja(frenteX+dirF*0.55,fy+0.9,ed.z+fz,1.1,0.07,2.1,C("#6a7288"),13,0,1);
        if(rngB()<0.5)esfera(frenteX+dirF*0.6,fy+0.45,ed.z+fz+0.6,
          0.42,0.36,0.42,C("#3f7a4a"),11,0,1);}}});
  /* arboles: tronco, copa esferica en capas, sombra */
  arboles.forEach(function(ar){
    dest=T;disco(ar.x+0.7,ar.z+0.4,1.5*ar.s,1.5*ar.s,C("#05070f"),0.36,0.018,0);
    dest=O;
    cilindro(ar.x,1.25*ar.s,ar.z,0.17*ar.s,2.5*ar.s,C("#5a4230"),0,0,1,"y",9,0.11*ar.s);
    esfera(ar.x,3.6*ar.s,ar.z,1.75*ar.s,1.55*ar.s,1.75*ar.s,C("#2e6b3e"),11,0,1,6,9);
    esfera(ar.x-0.85*ar.s,2.95*ar.s,ar.z+0.4,1.15*ar.s,1.0*ar.s,1.15*ar.s,
      C("#3a7d49"),11,0,1,6,9);
    esfera(ar.x+0.85*ar.s,3.1*ar.s,ar.z-0.35,1.05*ar.s,0.95*ar.s,1.05*ar.s,
      C("#478a52"),11,0,1,6,9);
    esfera(ar.x,4.55*ar.s,ar.z,1.05*ar.s,0.9*ar.s,1.05*ar.s,C("#55a05f"),11,0,1,6,9);});
  /* farolas: poste, brazo, cabeza emisiva, halo, charco de luz, reflejo */
  for(var fz2=-74;fz2<76;fz2+=15)for(var fl=-1;fl<=1;fl+=2){
    var lx=fl*7.85;
    cilindro(lx,2.9,fz2,0.09,5.8,C("#8b96ae"),13,0,1,"y",8);
    caja(lx-fl*0.55,5.78,fz2,1.25,0.12,0.12,C("#8b96ae"),13,0,1);
    caja(lx-fl*1.12,5.7,fz2,0.62,0.16,0.3,C("#3c4356"),13,0,1);
    esfera(lx-fl*1.12,5.58,fz2,0.2,0.13,0.2,C("#ffe9a8"),0,1.7,1);
}
  /* semaforos que ciclan en los cuatro cruces */
  SEMAFOROS.forEach(function(sf){
    cilindro(sf[0],2.4,sf[1],0.09,4.8,C("#3c4356"),13,0,1,"y",8);
    caja(sf[0],4.35,sf[1],0.56,1.5,0.42,C("#1d2129"),13,0,1);
  });
  /* parada de bus con marquesina de cristal */
  cilindro(8.3,1.45,12,0.08,2.9,C("#9aa4ba"),13,0,1,"y",8);
  cilindro(8.3,1.45,18,0.08,2.9,C("#9aa4ba"),13,0,1,"y",8);
  caja(8.05,2.98,15,1.7,0.16,7.2,C("#2f8fc4"),13,0.15,1);
  dest=T;caja(8.42,1.55,15,0.08,2.5,6.4,C("#a8d4f2"),5,0.25,0.42);dest=O;
  caja(8.15,0.62,15,0.75,0.14,5.2,C("#b87333"),0,0,1);
  cilindro(7.75,1.7,11.2,0.06,3.4,C("#9aa4ba"),13,0,1,"y",8);
  cilindro(7.75,3.55,11.2,0.42,0.1,C("#2ee6a8"),0,0.9,1,"z",18);
  /* senales de limite */
  [[-7.85,-38],[7.85,46]].forEach(function(sn){
    cilindro(sn[0],1.6,sn[1],0.07,3.2,C("#9aa4ba"),13,0,1,"y",8);
    cilindro(sn[0],3.5,sn[1],0.55,0.09,C("#f2f2f2"),0,0.25,1,"z",22);
    cilindro(sn[0],3.5,sn[1]+0.06,0.44,0.09,C("#d92b3a"),0,0.3,1,"z",22);
    cilindro(sn[0],3.5,sn[1]+0.12,0.3,0.09,C("#ffffff"),0,0.35,1,"z",22);});
}
function construirEscena(){
  pasoTrafico(0.016);
  O.n=0;T.n=0;A.n=0;
  var x=rasgosHoy(),lluvia=x[1],obras=x[3],evento=x[2],hora=x[0];
  if(!cacheO){var tO=O,tT=T,tA=A;O=SO;T=ST;A=SA;dest=O;
    construirEstatico();
    cacheO=SO.a.slice(0,SO.n);cacheT=ST.a.slice(0,ST.n);
    cacheA=SA.a.slice(0,SA.n);O=tO;T=tT;A=tA;dest=O;}
  /* sol bajo con halo */
  dest=A;
  halo(-150,42,-300,150,C("#ff9a55"),0.55,0.7);
  halo(-150,42,-300,52,C("#ffd9a0"),0.85,1.2);
  /* nubes suaves a la deriva */
  dest=T;
  nubes.forEach(function(n){n.x+=n.v*0.016;if(n.x>210)n.x=-210;
    var col=C(hora>0.6?"#8a6a9e":"#ffb9a3");
    esfera(n.x,n.y,n.z,n.s,n.s*0.20,n.s*0.42,col,0,0.12,0.42,5,9);
    esfera(n.x+n.s*0.55,n.y+1.6,n.z+3,n.s*0.66,n.s*0.16,n.s*0.34,col,0,0.12,0.38,5,9);
    esfera(n.x-n.s*0.55,n.y+1.1,n.z-2,n.s*0.58,n.s*0.14,n.s*0.3,col,0,0.12,0.36,5,9);});
  /* pajaros lejanos */
  dest=O;
  for(var b=0;b<6;b++){var bx=-70+((t*7+b*34)%190),by=38+Math.sin(t+b)*2+b*1.7,
      bz=-150+b*7,al=Math.sin(t*8+b*2)*0.55;
    caja(bx-0.9,by+al*0.4,bz,1.9,0.09,0.32,C("#1c1830"),0,0,0.85,{z:al*0.5});
    caja(bx+0.9,by+al*0.4,bz,1.9,0.09,0.32,C("#1c1830"),0,0,0.85,{z:-al*0.5});}
  /* charcos espejo con lluvia */
  if(lluvia>0.1){dest=T;
    charcos.forEach(function(ch){
      disco(ch[0],ch[1],1.7,2.9,C("#7fa8d8"),0.28+lluvia*0.4,0.02,0.3,12);
    });
    dest=A;
    charcos.forEach(function(ch){
      disco(ch[0],ch[1],0.85,2.2,C("#ffb37a"),lluvia*0.30,0.025,0.7);});
    dest=O;}
  /* balizas, halos de farola y luces de semaforo (dinamicos) */
  dest=A;
  ciudad.forEach(function(ed){if(ed.sem%4===0)
    halo(ed.x,ed.h+4.55,ed.z,1.5,C("#ff3355"),
      Math.sin(t*2.4+ed.sem)>0?0.85:0.12,1.2);});
  for(var fz3=-74;fz3<76;fz3+=15)for(var fl3=-1;fl3<=1;fl3+=2){
    halo(fl3*7.85-fl3*1.12,5.58,fz3,3.4,C("#ffdf9e"),0.5+hora*0.3,1.0);
    disco(fl3*7.85-fl3*1.7,fz3,2.3,3.6,C("#ffdc96"),0.10+hora*0.08,0.02,0.6);
    if(lluvia>0.12)disco(fl3*7.85-fl3*1.9,fz3+2.2,0.4,3.4,C("#ffd98c"),
      lluvia*0.34,0.026,0.8);}
  CALLES_T.forEach(function(cz){for(var fx3=-44;fx3<=44;fx3+=14.5){
    if(Math.abs(fx3)<11)continue;
    halo(fx3,5.58,cz-4.4,3.2,C("#ffdf9e"),0.45+hora*0.3,1.0);
    halo(fx3,5.58,cz+4.4,3.2,C("#ffdf9e"),0.45+hora*0.3,1.0);}});
  CALLES_P.forEach(function(px){for(var pz4=-82;pz4<84;pz4+=22){
    if(lejosDeCruce(pz4))halo(px-3.5,5.58,pz4,3.2,C("#ffdf9e"),0.45+hora*0.3,1.0);}});
  dest=O;
  SEMAFOROS.forEach(function(sf){
    var est=estadoSemaforo(sf[2]);
    [["#ff3355",4.82,est==="rojo"],["#ffb020",4.35,est==="amarillo"],
     ["#2ee66b",3.88,est==="verde"]].forEach(function(L){
      esfera(sf[0],L[1],sf[1]+(sf[0]<0?0.24:-0.24),0.16,0.16,0.1,
        C(L[0]),0,L[2]?1.9:0.08,1);
      if(L[2]){dest=A;halo(sf[0],L[1],sf[1]+(sf[0]<0?0.35:-0.35),1.7,
        C(L[0]),0.75,1.2);dest=O;}});});
  /* conos y barrera de obras segun el rasgo */
  var nConos=Math.round(obras*11);
  for(var cn=0;cn<nConos;cn++){var cz3=-36+cn*6.4;
    caja(7.45,0.05,cz3,0.85,0.1,0.85,C("#c95e00"),0,0,1);
    cilindro(7.45,0.55,cz3,0.34,1.0,C("#ff8c1a"),0,0.12,1,"y",14,0.07);
    cilindro(7.45,0.58,cz3,0.25,0.24,C("#ffffff"),0,0.3,1,"y",14,0.2);}
  if(obras>0.22){
    caja(7.45,0.85,-42,0.18,0.34,3.8,C("#ffd166"),0,0.25,1);
    caja(7.45,0.42,-43.5,0.16,0.85,0.16,C("#8b96ae"),13,0,1);
    caja(7.45,0.42,-40.5,0.16,0.85,0.16,C("#8b96ae"),13,0,1);
    dest=A;
    halo(7.45,1.35,-43.2,1.6,C("#ffb020"),Math.sin(t*6)>0?0.9:0.1,1.3);
    halo(7.45,1.35,-40.8,1.6,C("#ffb020"),Math.sin(t*6)<=0?0.9:0.1,1.3);
    dest=O;}
"""

PAGE += r"""
  /* peatones articulados caminando */
  peatones.forEach(function(pe){
    var velPe=pe.v*(lluvia>0.6?0.75:1);
    CALLES_T.forEach(function(czP){
      var borde=pe.dir>0?czP-5.2:czP+5.2;
      var distP=pe.dir*(borde-pe.z);
      var cocheEnPaso=vehiculos.some(function(veh){
        return veh.eje==="ew"&&Math.abs(veh.x-pe.x)<3.2&&
          Math.abs(veh.z-czP)<4.5;});
      if(distP>0&&distP<5&&(faseEje("ew")!=="rojo"||cocheEnPaso))
        velPe=Math.min(velPe,Math.max(0,distP-0.3)*1.4);});
    pe.z+=pe.dir*velPe*0.016;
    if(pe.z>76)pe.z=-76;if(pe.z<-76)pe.z=76;
    var fase=t*6.4+pe.fase,paso=Math.sin(fase)*0.42;
    var bob=Math.abs(Math.sin(fase))*0.07,baseY=0.18+bob;
    dest=T;disco(pe.x,pe.z,0.42,0.55,C("#05070f"),0.4,0.2,0);dest=O;
    caja(pe.x-0.13,baseY+0.42,pe.z,0.17,0.85,0.2,C("#2c3247"),0,0,1,
      {x:paso*pe.dir});
    caja(pe.x+0.13,baseY+0.42,pe.z,0.17,0.85,0.2,C("#232839"),0,0,1,
      {x:-paso*pe.dir});
    cilindro(pe.x,baseY+1.12,pe.z,0.24,0.72,C(pe.color),0,0,1,"y",11,0.19);
    caja(pe.x-0.34,baseY+1.12,pe.z,0.13,0.68,0.15,C(pe.color),0,0,1,
      {x:-paso*0.85*pe.dir});
    caja(pe.x+0.34,baseY+1.12,pe.z,0.13,0.68,0.15,C(pe.color),0,0,1,
      {x:paso*0.85*pe.dir});
    esfera(pe.x,baseY+1.72,pe.z,0.21,0.24,0.21,C(pe.piel),0,0,1,6,9);
    esfera(pe.x,baseY+1.86,pe.z-0.03,0.22,0.15,0.22,C("#2c2118"),0,0,1,6,9);
    if(lluvia>0.45){cilindro(pe.x,baseY+2.12,pe.z,0.78,0.3,C(pe.color),
      0,0.1,1,"y",14,0.06);
      cilindro(pe.x,baseY+1.82,pe.z,0.03,0.65,C("#22262f"),13,0,1,"y",6);}});
  /* ciclista por el carril bici */
  var velCic=ciclista.v*(lluvia>0.6?0.7:1);
  CALLES_T.forEach(function(czC){
    var distC=(czC-5.6)-ciclista.z;
    var cajaOcupada=vehiculos.some(function(veh){
      return veh.eje==="ew"&&Math.abs(veh.x)<7.5&&
        Math.abs(veh.z-czC)<4.5;});
    if(distC>0&&distC<8&&(faseEje("ns")==="rojo"||cajaOcupada))
      velCic=Math.min(velCic,Math.max(0,distC-0.3)*1.1);});
  ciclista.z+=velCic*0.016;ciclista.giro+=velCic*0.09;
  if(ciclista.z>78)ciclista.z=-78;
  (function(){var cz4=ciclista.z,cx4=6.4;
    dest=T;disco(cx4,cz4,0.4,1.0,C("#05070f"),0.4,0.03,0);dest=O;
    [-0.62,0.62].forEach(function(off){
      cilindro(cx4,0.36,cz4+off,0.36,0.06,C("#171a21"),13,0,1,"x",18);
      cilindro(cx4,0.36,cz4+off,0.1,0.09,C("#c8ccd6"),13,0,1,"x",10);});
    caja(cx4,0.62,cz4,0.07,0.07,1.25,C("#d92b3a"),13,0.1,1,{x:0.32});
    caja(cx4,0.55,cz4+0.1,0.07,0.07,1.05,C("#d92b3a"),13,0.1,1,{x:-0.42});
    caja(cx4,1.02,cz4-0.42,0.3,0.09,0.42,C("#22262f"),0,0,1);
    caja(cx4,1.12,cz4+0.62,0.52,0.07,0.07,C("#22262f"),13,0,1);
    var ped=Math.sin(ciclista.giro*2.2)*0.3;
    caja(cx4-0.14,0.72,cz4,0.15,0.72,0.17,C("#24506e"),0,0,1,{x:ped});
    caja(cx4+0.14,0.72,cz4,0.15,0.72,0.17,C("#1d4060"),0,0,1,{x:-ped});
    cilindro(cx4,1.32,cz4-0.08,0.23,0.66,C("#e4572e"),0,0,1,"y",11,0.18);
    caja(cx4-0.3,1.28,cz4+0.28,0.12,0.62,0.14,C("#e4572e"),0,0,1,{x:-0.75});
    caja(cx4+0.3,1.28,cz4+0.28,0.12,0.62,0.14,C("#e4572e"),0,0,1,{x:-0.75});
    esfera(cx4,1.88,cz4+0.02,0.2,0.23,0.2,C("#e8b48c"),0,0,1);
    esfera(cx4,2.02,cz4,0.23,0.14,0.23,C("#ffd166"),13,0.15,1);
    dest=A;halo(cx4,0.72,cz4+0.95,0.9,C("#fff3b0"),0.7,1.1);dest=O;})();
  /* coches y bus detallados (posiciones del sistema sin colisiones) */
  coches.forEach(function(coche,idx){
    var dir=coche.dir;
    var largo=coche.len,ancho=coche.ancho;
    var alto=coche.bus?2.15:0.78,baseY=coche.bus?0.55:0.42;
    var cx5=coche.x,cz5=coche.z,zf=cz5+dir*largo/2;
    dest=T;disco(cx5+0.35,cz5,ancho*0.78,largo*0.58,C("#04060d"),0.52,0.022,0);
    dest=O;
    /* carroceria con pintura metalizada */
    caja(cx5,baseY+alto/2,cz5,ancho,alto,largo,C(coche.color),13,0.02,1);
    caja(cx5,baseY+0.12,cz5,ancho+0.08,0.26,largo+0.08,C("#22262f"),13,0,1);
    if(coche.bus){
      caja(cx5,baseY+alto+0.48,cz5,ancho-0.08,0.96,largo-0.24,
        C("#bfe0f5"),5,0.35,1);
      for(var vz=-largo/2+0.85;vz<largo/2-0.5;vz+=1.3){
        caja(cx5-ancho/2-0.03,baseY+alto+0.48,cz5+vz,0.07,0.78,1.02,
          C("#ffe0a8"),0,0.95,1);
        caja(cx5+ancho/2+0.03,baseY+alto+0.48,cz5+vz,0.07,0.78,1.02,
          C("#ffe0a8"),0,0.95,1);}
      caja(cx5,baseY+alto+1.08,cz5,ancho,0.24,largo,C(coche.color),13,0.02,1);
      caja(cx5,baseY+alto+0.72,zf+dir*0.06,1.7,0.42,0.12,C("#ffd166"),0,1.25,1);
      caja(cx5,baseY+alto+0.1,zf+dir*0.05,ancho-0.3,0.72,0.1,C("#9fd0f2"),5,0.5,1);
    }else{
      /* cabina acristalada, techo, pilares, espejos */
      caja(cx5,baseY+alto+0.34,cz5-dir*0.18,ancho-0.36,0.68,largo*0.52,
        C("#8fc0e4"),5,0.12,1);
      caja(cx5,baseY+alto+0.73,cz5-dir*0.18,ancho-0.48,0.14,largo*0.46,
        C(coche.color),13,0.02,1);
      caja(cx5-ancho/2+0.1,baseY+alto+0.34,cz5+dir*largo*0.06,0.12,0.68,0.14,
        C(coche.color),13,0,1);
      caja(cx5+ancho/2-0.1,baseY+alto+0.34,cz5+dir*largo*0.06,0.12,0.68,0.14,
        C(coche.color),13,0,1);
      caja(cx5-ancho/2-0.16,baseY+alto+0.28,cz5+dir*largo*0.10,0.3,0.2,0.12,
        C(coche.color),13,0,1);
      caja(cx5+ancho/2+0.16,baseY+alto+0.28,cz5+dir*largo*0.10,0.3,0.2,0.12,
        C(coche.color),13,0,1);
      caja(cx5,baseY+0.34,zf+dir*0.04,ancho*0.62,0.3,0.09,C("#1c2029"),13,0,1);
      caja(cx5,baseY+0.22,zf+dir*0.06,0.72,0.24,0.06,C("#f2f4f8"),0,0.3,1);}
    /* ruedas cilindricas con buje y marca de giro */
    var rRueda=coche.bus?0.5:0.37;
    [-1,1].forEach(function(sl){[-1,1].forEach(function(sz){
      var wx=cx5+sl*(ancho/2-0.02),wz=cz5+sz*(largo/2-(coche.bus?1.25:0.78));
      cilindro(wx,rRueda,wz,rRueda,0.3,C("#14161c"),0,0,1,"x",14,null,true);
      cilindro(wx+sl*0.1,rRueda,wz,rRueda*0.52,0.32,C("#c8ccd6"),13,0,1,"x",10);
      var ma=coche.giro*dir;
      caja(wx+sl*0.18,rRueda+Math.sin(ma)*rRueda*0.62,
        wz+Math.cos(ma)*rRueda*0.62,0.08,0.16,0.16,C("#39415a"),13,0,1);});});
    /* faros con cono de luz, pilotos de freno, intermitentes */
    [-0.62,0.62].forEach(function(off){
      var hx=cx5+off*ancho*0.72;
      esfera(hx,baseY+0.42,zf+dir*0.05,0.17,0.13,0.09,C("#fff3b0"),0,1.9,1,6,8);
      esfera(hx,baseY+0.5,zf-dir*(largo+0.05),0.17,0.12,0.09,
        C(coche.frena?"#ff1a3c":"#c41f38"),0,coche.frena?2.1:0.85,1,6,8);
      dest=A;
      halo(hx,baseY+0.42,zf+dir*0.35,1.35,C("#ffedb5"),0.72,1.15);
      if(coche.frena)halo(hx,baseY+0.5,zf-dir*(largo+0.3),1.25,
        C("#ff3355"),0.8,1.2);
      dest=O;});
    dest=A;
    cilindro(cx5,0.55,zf+dir*3.4,dir>0?0.55:2.1,6.8,C("#ffedb5"),0,0.55,0.055,
      "z",14,dir>0?2.1:0.55,true);
    disco(cx5,zf+dir*4.6,ancho*0.85,3.6,C("#fff0be"),
      0.13+lluvia*0.12,0.028,0.7);
    if(lluvia>0.15)disco(cx5,zf+dir*2.4,0.5,3.2,C("#ffedb5"),
      lluvia*0.32,0.03,0.8);
    dest=O;
    if(coche.inter&&Math.sin(t*7+idx)>0.2){
      dest=A;halo(cx5+ancho/2+0.15,baseY+0.48,zf+dir*0.2,1.0,
        C("#ffb020"),0.9,1.3);dest=O;}
    /* escape suave */
    if(coche.v>2.2){dest=T;
      esfera(cx5-0.55,0.32,zf-dir*(largo+0.55),0.3,0.24,0.42,
        C("#aab4c8"),0,0,0.20);
      esfera(cx5-0.55,0.42,zf-dir*(largo+1.25),0.46,0.36,0.62,
        C("#aab4c8"),0,0,0.12);
      dest=O;}});
  /* trafico en transversales (posiciones sin colisiones) */
  cochesCalles.forEach(function(cc){
    var esT=true;
    var cx6=cc.x,cz6=cc.z;
    var largoC=cc.len,anchoC=cc.ancho;
    dest=T;disco(cx6+0.3,cz6,esT?largoC*0.58:anchoC*0.78,
      esT?anchoC*0.78:largoC*0.58,C("#04060d"),0.5,0.022,0);dest=O;
    caja(cx6,0.81,cz6,esT?largoC:anchoC,0.78,esT?anchoC:largoC,
      C(cc.color),13,0.02,1);
    caja(cx6,0.54,cz6,esT?largoC+0.08:anchoC+0.08,0.26,
      esT?anchoC+0.08:largoC+0.08,C("#22262f"),13,0,1);
    caja(cx6-(esT?cc.dir*0.18:0),1.54,cz6-(esT?0:cc.dir*0.18),
      esT?largoC*0.52:anchoC-0.36,0.68,esT?anchoC-0.36:largoC*0.52,
      C("#8fc0e4"),5,0.12,1);
    caja(cx6-(esT?cc.dir*0.18:0),1.93,cz6-(esT?0:cc.dir*0.18),
      esT?largoC*0.46:anchoC-0.48,0.14,esT?anchoC-0.48:largoC*0.46,
      C(cc.color),13,0.02,1);
    [-1,1].forEach(function(s1){[-1,1].forEach(function(s2){
      var wx6=esT?cx6+s2*(largoC/2-0.78):cx6+s1*(anchoC/2-0.02);
      var wz6=esT?cz6+s1*(anchoC/2-0.02):cz6+s2*(largoC/2-0.78);
      cilindro(wx6,0.37,wz6,0.37,0.3,C("#14161c"),0,0,1,esT?"z":"x",12,null,true);
      cilindro(wx6+(esT?0:s1*0.1),0.37,wz6+(esT?s1*0.1:0),0.19,0.32,
        C("#c8ccd6"),13,0,1,esT?"z":"x",10);});});
    [-0.62,0.62].forEach(function(off){
      var hx6=esT?cx6+cc.dir*(largoC/2+0.05):cx6+off*anchoC*0.72;
      var hz6=esT?cz6+off*anchoC*0.72:cz6+cc.dir*(largoC/2+0.05);
      esfera(hx6,0.84,hz6,0.15,0.12,0.15,C("#fff3b0"),0,1.9,1,6,8);
      var tx6=esT?cx6-cc.dir*(largoC/2+0.05):cx6+off*anchoC*0.72;
      var tz6=esT?cz6+off*anchoC*0.72:cz6-cc.dir*(largoC/2+0.05);
      esfera(tx6,0.92,tz6,0.15,0.11,0.15,
        C(cc.frena?"#ff1a3c":"#c41f38"),0,cc.frena?2.1:0.85,1,6,8);
      dest=A;halo(hx6+(esT?cc.dir*0.3:0),0.84,hz6+(esT?0:cc.dir*0.3),
        1.25,C("#ffedb5"),0.7,1.15);dest=O;});
    dest=A;
    disco(cx6+(esT?cc.dir*4.4:0),cz6+(esT?0:cc.dir*4.4),
      esT?3.4:anchoC*0.85,esT?anchoC*0.85:3.4,C("#fff0be"),
      0.12+lluvia*0.12,0.028,0.7);
    dest=O;});
  /* holograma de pesos flotando sobre la acera */
  (function(){
    var hx=-10.6,hy=7.6,hz=-16;
    var r=camRight,u=camUp;
    function P(sr,su){return[hx+r[0]*sr+u[0]*su,hy+r[1]*sr+u[1]*su,
      hz+r[2]*sr+u[2]*su];}
    var n=[r[1]*u[2]-r[2]*u[1],r[2]*u[0]-r[0]*u[2],r[0]*u[1]-r[1]*u[0]];
    dest=T;
    quad(P(-3.4,-1.9),P(3.4,-1.9),P(3.4,1.9),P(-3.4,1.9),n,C("#12244d"),
      0,0,1,0,1,1,0,1,0,0.35,0.55);
    dest=A;
    for(var i=0;i<7;i++){
      var bh=0.25+Math.min(2.9,Math.abs(w[i])*6.2);
      var bx=-2.7+i*0.9;
      quad(P(bx-0.3,-1.45),P(bx+0.3,-1.45),P(bx+0.3,-1.45+bh),
        P(bx-0.3,-1.45+bh),n,C(i===6?"#ffd166":"#ff7eb6"),
        0,0,1,0,1,1,0,1,0,1.25,0.88);}
    halo(hx,hy+2.35,hz,2.6,C("#7c5cff"),0.4,0.9);
    dest=O;})();
  /* lluvia: rachas y salpicaduras */
  if(lluvia>0.05){
    dest=T;
    var nGotas=Math.round(280*lluvia);
    for(var g2=0;g2<nGotas;g2++){var go=gotas[g2];
      go.y-=go.v*0.016;go.x+=1.6*0.016;
      if(go.y<0){go.y=24+((g2*37)%7);go.x=-26+((g2*53)%52);}
      var r2=camRight;
      quad([go.x-r2[0]*0.02,go.y,go.z-r2[2]*0.02],
           [go.x+r2[0]*0.02,go.y,go.z+r2[2]*0.02],
           [go.x+r2[0]*0.02+0.12,go.y+0.85,go.z+r2[2]*0.02],
           [go.x-r2[0]*0.02+0.12,go.y+0.85,go.z-r2[2]*0.02],
           [0,0,1],C("#bcd6ff"),0,0,1,0,1,1,0,1,0,0.5,0.4);}
    for(var s2=0;s2<36;s2++){
      var sx3=-6.5+((s2*47+t*13)%130)/10,sz3=-70+((s2*89)%140);
      disco(sx3,sz3,0.22+((s2*7)%10)/40,0.22+((s2*7)%10)/40,
        C("#cfe4ff"),lluvia*0.35,0.032,0.4);}
    dest=O;}
  return{x:x,lluvia:lluvia,hora:hora,evento:evento};
}

/* ---------- matrices y render ---------- */
function perspectiva(fov,asp,cerca,lejos){
  var f=1/Math.tan(fov/2),m=new Array(16).fill(0);
  m[0]=f/asp;m[5]=f;m[10]=(lejos+cerca)/(cerca-lejos);
  m[11]=-1;m[14]=2*lejos*cerca/(cerca-lejos);return m;}
function mul(a,b){var o=new Array(16).fill(0);
  for(var c=0;c<4;c++)for(var r=0;r<4;r++){
    var s=0;for(var k=0;k<4;k++)s+=a[k*4+r]*b[c*4+k];o[c*4+r]=s;}
  return o;}
function norm3(v){var l=Math.hypot(v[0],v[1],v[2])||1;
  return[v[0]/l,v[1]/l,v[2]/l];}
function cruz(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],
  a[0]*b[1]-a[1]*b[0]];}
var ultimoVertices=0,ultimoFrames=0;
function dibujarBuffer(glBuf,count,blend,depthWrite){
  if(!count)return;
  gl.bindBuffer(gl.ARRAY_BUFFER,glBuf);
  var stride=14*4;
  function attr(nombre,size,off){var l=loc[nombre];
    if(l<0)return;gl.enableVertexAttribArray(l);
    gl.vertexAttribPointer(l,size,gl.FLOAT,false,stride,off*4);}
  attr("aPos",3,0);attr("aNor",3,3);attr("aCol",3,6);attr("aUv",2,9);
  attr("aMat",1,11);attr("aEmis",1,12);attr("aAlpha",1,13);
  if(blend){gl.enable(gl.BLEND);
    if(blend==="add")gl.blendFunc(gl.SRC_ALPHA,gl.ONE);
    else gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);}
  else gl.disable(gl.BLEND);
  gl.depthMask(depthWrite);
  gl.drawArrays(gl.TRIANGLES,0,count);
  ultimoVertices+=count;
  gl.depthMask(true);gl.disable(gl.BLEND);}
function dibujarPase(arr,blend,depthWrite){
  if(!arr.n)return;
  gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  gl.bufferData(gl.ARRAY_BUFFER,arr.a.subarray(0,arr.n),gl.DYNAMIC_DRAW);
  dibujarBuffer(buf,arr.n/14,blend,depthWrite);}
function subirEstatico(){
  function subir(cache){if(!cache||!cache.length)return null;
    var b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
    gl.bufferData(gl.ARRAY_BUFFER,cache,gl.STATIC_DRAW);return b;}
  bufSO=subir(cacheO);bufST=subir(cacheT);bufSA=subir(cacheA);}
function render(){
  t+=0.016;ultimoFrames++;
  /* angulo aereo diagonal por defecto, como la captura de
     Antonio: calle principal enfocada por defecto en diagonal
     ascendente desde arriba (yaw 0.78, pitch 0.82), objetivo
     sobre la avenida (x=0) y deriva pequena alrededor de ese
     angulo; arrastre y zoom libres desde ahi */
  if(!tocado){yaw=0.78+Math.sin(t*0.09)*0.05;
    pitch=0.82+Math.sin(t*0.07)*0.03;zoom=1+Math.sin(t*0.05)*0.04;}
  var target=[0,2.4,-12],radio=52/zoom;
  camPos=[target[0]+radio*Math.sin(yaw)*Math.cos(pitch),
          target[1]+radio*Math.sin(pitch),
          target[2]+radio*Math.cos(yaw)*Math.cos(pitch)];
  var fwd=norm3([target[0]-camPos[0],target[1]-camPos[1],target[2]-camPos[2]]);
  camRight=norm3(cruz(fwd,[0,1,0]));
  camUp=cruz(camRight,fwd);
  var escena=construirEscena();
  if(!prog)return;
  var dpr=Math.min((typeof window!=="undefined"&&window.devicePixelRatio)||1,2);
  var ancho=Math.max(320,Math.round((cv.clientWidth||1120)*dpr));
  var alto=Math.max(200,Math.round(ancho*0.5375));
  if(cv.width!==ancho||cv.height!==alto){cv.width=ancho;cv.height=alto;}
  gl.viewport(0,0,cv.width,cv.height);
  var hora=escena.hora;
  gl.clearColor(0.16-0.08*hora,0.12-0.05*hora,0.30-0.1*hora,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  var view=[camRight[0],camUp[0],-fwd[0],0,
            camRight[1],camUp[1],-fwd[1],0,
            camRight[2],camUp[2],-fwd[2],0,
            -(camRight[0]*camPos[0]+camRight[1]*camPos[1]+camRight[2]*camPos[2]),
            -(camUp[0]*camPos[0]+camUp[1]*camPos[1]+camUp[2]*camPos[2]),
            (fwd[0]*camPos[0]+fwd[1]*camPos[1]+fwd[2]*camPos[2]),1];
  var mvp=mul(perspectiva(0.96,cv.width/cv.height,0.1,700),view);
  gl.useProgram(prog);
  gl.uniformMatrix4fv(uni.uMVP,false,mvp);
  gl.uniform3f(uni.uCam,camPos[0],camPos[1],camPos[2]);
  gl.uniform3f(uni.uSun,-0.52,0.30-0.16*hora,-0.83);
  gl.uniform1f(uni.uWet,escena.lluvia);
  gl.uniform1f(uni.uHora,hora);
  gl.uniform1f(uni.uEvento,escena.evento);
  gl.uniform1f(uni.uTime,t);
  if(!bufSO&&cacheO)subirEstatico();
  ultimoVertices=0;
  dibujarBuffer(bufSO,cacheO?cacheO.length/14:0,null,true);
  dibujarPase(O,null,true);
  dibujarBuffer(bufST,cacheT?cacheT.length/14:0,"normal",false);
  dibujarPase(T,"normal",false);
  dibujarBuffer(bufSA,cacheA?cacheA.length/14:0,"add",false);
  dibujarPase(A,"add",false);}
function bucle(){render();requestAnimationFrame(bucle);}
if(prog)requestAnimationFrame(bucle);
else{render();}
if(typeof module!=="undefined")module.exports={render:render,
  vertices:function(){return ultimoVertices;},
  frames:function(){return ultimoFrames;}};
</script>
</body>
</html>
"""

if __name__ == "__main__":
    page = PAGE.replace("__CORE__", core).replace("WSP-Lang", "WSPLang")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    print("pagina", len(page.encode()), "sha256",
          hashlib.sha256(page.encode()).hexdigest())
