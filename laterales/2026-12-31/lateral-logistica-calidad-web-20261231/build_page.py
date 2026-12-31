#!/usr/bin/env python3
"""Genera parche/docs/libro/piloto-logistica-3d.html (byte-identico).
WebGL real de alta calidad, mismo nucleo medido (core.js pilotos)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
CORE = open("/home/hatch/workspace/weights-improvement/"
            "lateral-pilotos-categorias-web-20261231/core.js",
            encoding="utf-8").read()

PAGE = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Piloto Logística 3D — el puerto que anticipa · WSP-Lang</title>
<style>
:root{color-scheme:dark;--bg:#060c16;--panel:#0d1929;--line:#22365a;
--txt:#eef4ff;--mut:#9db4d8;--acc:#39c2ff;--acc2:#ffb454}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);
font-family:system-ui,"Segoe UI",sans-serif;line-height:1.5}
.wrap{max-width:1160px;margin:0 auto;padding:1rem}
nav{display:flex;gap:1.2rem;flex-wrap:wrap;padding:.6rem 0}
nav a{color:var(--mut);text-decoration:none;font-weight:600}
nav a:hover{color:var(--acc)}
h1{font-size:clamp(1.6rem,4vw,2.6rem);margin:.4rem 0 .2rem}
.frase{font-size:clamp(1.05rem,2.6vw,1.5rem);font-weight:700;color:var(--acc2)}
.slogan{color:var(--mut);margin:.2rem 0 1rem}
canvas{width:100%;height:auto;display:block;border:1px solid var(--line);
border-radius:14px;background:#0a1626;cursor:grab;touch-action:none;
box-shadow:0 18px 50px rgba(0,0,0,.55)}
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
#fallback{display:none;background:#3a1414;border:1px solid #7a2b2b;
border-radius:14px;padding:1rem}
</style></head><body><div class="wrap">
<nav><a href="https://github.com/FiveTechSoft/weights">GitHub</a>
<span style="color:var(--mut)">Libro · Ejemplos en vivo · Pilotos</span></nav>
<h1>Piloto Logística 3D — el puerto que anticipa</h1>
<p class="frase">Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.</p>
<p class="slogan">Tecnología para mejorar la vida de todos · Arrastra para girar la cámara, rueda para acercar. La demo ya está en marcha: el modelo vive turnos del puerto y reescribe sus 7 pesos (14 bytes) delante de ti, sin entrenamiento costoso. WebGL real: luz por píxel, mar con brillo, grúas que mueven contenedores de verdad.</p>
<canvas id="escena" width="1120" height="602" aria-label="Puerto 3D en vivo"></canvas>
<div id="fallback">Tu navegador no ofrece WebGL; el modelo sigue vivo en los paneles de abajo.</div>
<div class="grid">
<section class="panel"><h2>El turno de hoy — mueve los rasgos</h2>
<div id="rasgos"></div>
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
<p class="note">Datos simulados declarados: ley lineal construida + ruido, rasgos dados. Mecanismo real medido; aún sin datos reales de un puerto. Barcos en espera, camiones, grúas libres, viento, contenedores y turno de noche obedecen a los rasgos; el ritmo de grúas y la cola de camiones, a la predicción.</p>
</section></div></div>
<script>
/*CORE-BEGIN*/__CORE__/*CORE-END*/
/* calidad:webgl calidad:antialias-dpr calidad:iluminacion-pixel
   calidad:especular calidad:hemisferica calidad:niebla calidad:gamma
   calidad:textura-hormigon calidad:textura-mar calidad:corrugado
   calidad:emisivos calidad:conos-luz calidad:reflejos-mar
   calidad:sombras-suaves calidad:cielo calidad:sol-halo
   calidad:estrellas calidad:nubes calidad:barco calidad:proa
   calidad:puente calidad:chimenea calidad:gruas-sts
   calidad:spreader-mueve calidad:pilas calidad:camiones
   calidad:ruedas calidad:faros calidad:reach-stacker
   calidad:farolas-halo calidad:faro-haz calidad:gaviotas
   calidad:viento calidad:noche-focos calidad:cola-barcos
   calidad:muelle calidad:bollards calidad:holograma-pesos
   calidad:fallback-webgl calidad:demo-en-marcha */
"use strict";
var cfg=PILOTOS.logistica, rng=mulberry32(cfg.semilla), vida=[],
  pesos=new Array(7).fill(0), episodios=0, lotes=0, demo=true;
var rasgos=[0.55,0.5,0.65,0.3,0.6,0.25];
var rasgosEl=document.getElementById("rasgos");
var sliders=cfg.rasgos.map(function(nombre,i){
  var lab=document.createElement("label");
  lab.innerHTML="<span>"+nombre+"</span>";
  var inp=document.createElement("input");
  inp.type="range";inp.min=0;inp.max=100;inp.value=rasgos[i]*100;
  var val=document.createElement("span");val.textContent=rasgos[i].toFixed(2);
  inp.addEventListener("input",function(){rasgos[i]=inp.value/100;
    val.textContent=rasgos[i].toFixed(2);actualizar();});
  lab.appendChild(inp);lab.appendChild(val);rasgosEl.appendChild(lab);
  return inp;});
function prediccion(){return predecir(pesos,rasgos);}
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
    p<0.35?"turno fluido":p<0.65?"presión en el muelle":"cuello de botella";
  document.getElementById("estado").textContent=
    episodios+" episodios vividos · "+lotes+" reescrituras de pesos (14 bytes)";}
function vivir(n){for(var i=0;i<n;i++){vida.push(episodio(cfg,rng));
    episodios++;if(episodios%20===0){pesos=ridge(vida,0.001);lotes++;}}
  pintarPesos();actualizar();}
document.getElementById("vivir").addEventListener("click",function(){vivir(20);});
var pausaBtn=document.getElementById("pausa");
pausaBtn.addEventListener("click",function(){demo=!demo;
  pausaBtn.textContent=demo?"Pausar demo":"Seguir demo";});
vivir(60);
setInterval(function(){if(demo)vivir(20);},2800);
"""
PAGE += r"""
/* ================= WebGL alta calidad ================= */
var cv=document.getElementById("escena"), gl=null;
try{gl=cv.getContext("webgl",{antialias:true,alpha:false,
  powerPreference:"high-performance"})||
  cv.getContext("experimental-webgl",{antialias:true});}catch(e){gl=null;}
var yaw=0.5,pitch=0.36,zoom=1,arrastrando=false,px=0,py=0,tocado=false;
cv.addEventListener("pointerdown",function(e){arrastrando=true;tocado=true;
  px=e.clientX;py=e.clientY;
  if(cv.setPointerCapture)cv.setPointerCapture(e.pointerId);});
cv.addEventListener("pointermove",function(e){if(!arrastrando)return;
  yaw+=(e.clientX-px)*0.005;pitch+=(e.clientY-py)*0.004;
  pitch=Math.max(0.08,Math.min(1.15,pitch));px=e.clientX;py=e.clientY;});
cv.addEventListener("pointerup",function(){arrastrando=false;});
cv.addEventListener("wheel",function(e){e.preventDefault();tocado=true;
  zoom=Math.max(0.6,Math.min(2.0,zoom*(e.deltaY<0?1.09:0.92)));},
  {passive:false});

var VS=[
"attribute vec3 aPos;attribute vec3 aNor;attribute vec3 aCol;",
"attribute vec2 aUv;attribute float aMat;attribute float aEmis;",
"attribute float aAlpha;uniform mat4 uMVP;",
"varying vec3 vPos;varying vec3 vNor;varying vec3 vCol;varying vec2 vUv;",
"varying float vMat;varying float vEmis;varying float vAlpha;",
"void main(){vPos=aPos;vNor=aNor;vCol=aCol;vUv=aUv;vMat=aMat;",
"vEmis=aEmis;vAlpha=aAlpha;gl_Position=uMVP*vec4(aPos,1.0);}"].join("\n");
var FS=[
"precision highp float;",
"varying vec3 vPos;varying vec3 vNor;varying vec3 vCol;varying vec2 vUv;",
"varying float vMat;varying float vEmis;varying float vAlpha;",
"uniform vec3 uCam;uniform vec3 uSun;uniform float uNoche;",
"uniform float uTime;uniform float uViento;",
"float hash21(vec2 p){p=fract(p*vec2(234.34,435.345));",
"p+=dot(p,p+34.23);return fract(p.x*p.y);}",
"float ruido(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.0-2.0*f);",
"float a=hash21(i),b=hash21(i+vec2(1,0)),c=hash21(i+vec2(0,1)),",
"d=hash21(i+vec2(1,1));return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);}",
"void main(){",
"vec3 N=normalize(vNor);vec3 V=normalize(uCam-vPos);",
"float dist=length(uCam-vPos);",
"vec3 base=vCol;float emis=vEmis;float alpha=vAlpha;",
"float shin=26.0;float specK=0.18;",
"if(vMat>6.5&&vMat<7.5){", /* cielo */
"vec3 dir=normalize(vPos-uCam);float h=clamp(dir.y*1.7+0.16,0.0,1.0);",
"vec3 hor=mix(vec3(1.0,0.52,0.28),vec3(0.16,0.14,0.34),uNoche);",
"vec3 mid=mix(vec3(0.46,0.32,0.64),vec3(0.08,0.10,0.30),uNoche);",
"vec3 zen=mix(vec3(0.12,0.24,0.55),vec3(0.02,0.04,0.16),uNoche);",
"vec3 sky=mix(hor,mid,smoothstep(0.0,0.38,h));",
"sky=mix(sky,zen,smoothstep(0.34,0.95,h));",
"float sd=max(dot(dir,normalize(uSun)),0.0);",
"sky+=vec3(1.0,0.52,0.24)*pow(sd,16.0)*0.55*(1.0-uNoche*0.85);",
"sky+=vec3(1.0,0.74,0.44)*pow(sd,220.0)*1.7*(1.0-uNoche);",
"sky+=vec3(1.0,0.9,0.7)*smoothstep(0.9993,0.9997,sd)*2.4*(1.0-uNoche);",
"float star=step(0.9986,hash21(floor(dir.xz/max(0.12,dir.y)*95.0)))",
"*uNoche*smoothstep(0.22,0.7,dir.y);",
"sky+=vec3(star);gl_FragColor=vec4(pow(sky,vec3(0.9)),1.0);return;}",
"if(vMat>7.5&&vMat<8.5){", /* halo radial */
"float r=length(vUv-vec2(0.5))*2.0;",
"float a=pow(max(0.0,1.0-r),2.3)*alpha;",
"gl_FragColor=vec4(vCol*(1.0+emis),a);return;}",
"if(vMat>2.5&&vMat<3.5){", /* mar: olas, brillo del sol, reflejos */
"vec2 p=vPos.xz;",
"float w1=sin(p.x*0.55+uTime*(1.1+uViento*1.6)+sin(p.y*0.4)*1.7);",
"float w2=sin(p.y*0.85-uTime*(0.8+uViento)+p.x*0.22);",
"float w3=ruido(p*0.55+vec2(uTime*0.22,uTime*0.13))-0.5;",
"N=normalize(vec3(w1*0.055+w3*0.16,1.0,w2*0.055+w3*0.12));",
"float fres=pow(1.0-max(dot(N,V),0.0),2.2);",
"vec3 profundo=mix(vec3(0.03,0.14,0.26),vec3(0.01,0.05,0.13),uNoche);",
"vec3 cieloR=mix(vec3(0.98,0.52,0.32),vec3(0.10,0.16,0.38),uNoche);",
"base=mix(profundo,cieloR,0.18+fres*0.72);",
"float espuma=smoothstep(0.86,0.99,ruido(p*1.7+uTime*0.3))",
"*(0.25+uViento*0.75);",
"base=mix(base,vec3(0.85,0.92,0.98),espuma*0.5);",
"shin=240.0;specK=1.5;}",
"else if(vMat>0.5&&vMat<1.5){", /* hormigon del muelle */
"float n=ruido(vUv*2.2)*0.5+ruido(vUv*13.0)*0.35+ruido(vUv*48.0)*0.15;",
"base*=0.68+n*0.62;",
"vec2 g=abs(fract(vUv/4.0)-0.5);",
"float junta=smoothstep(0.47,0.5,max(g.x,g.y));",
"base*=1.0-junta*0.38;",
"float mancha=smoothstep(0.62,0.9,ruido(vUv*0.7+31.0));",
"base*=1.0-mancha*0.30;shin=16.0;specK=0.07;}",
"else if(vMat>1.5&&vMat<2.5){", /* contenedor corrugado */
"float rib=0.5+0.5*sin(vUv.x*22.0);",
"base*=0.62+rib*0.55;",
"float oxido=smoothstep(0.66,0.95,ruido(vUv*vec2(1.4,3.2)+7.0));",
"base=mix(base,vec3(0.42,0.24,0.14),oxido*0.45);",
"base*=0.9+ruido(vUv*18.0)*0.18;shin=54.0;specK=0.32;}",
"else if(vMat>3.5&&vMat<4.5){", /* cristal puente/cabina */
"float fres=pow(1.0-max(dot(N,V),0.0),2.0);",
"base=mix(base,vec3(0.62,0.76,0.98),0.30+fres*0.55);",
"emis+=uNoche*0.85;shin=170.0;specK=0.95;}",
"else if(vMat>4.5&&vMat<5.5){shin=130.0;specK=0.8;", /* metal pintado */
"base*=0.92+ruido(vUv*9.0)*0.14;}",
"else if(vMat>5.5&&vMat<6.5){", /* casco con linea de flotacion */
"float fl=smoothstep(0.4,0.0,vPos.y);",
"base=mix(base,vec3(0.45,0.10,0.08),fl*0.85);",
"base*=0.86+ruido(vUv*6.0)*0.22;shin=70.0;specK=0.45;}",
"else if(vMat>8.5&&vMat<9.5){", /* ventanas encendidas */
"vec2 id=floor(vUv/vec2(1.1,1.5));vec2 f=fract(vUv/vec2(1.1,1.5));",
"float en=step(0.16,f.x)*step(f.x,0.84)*step(0.24,f.y)*step(f.y,0.84);",
"float lit=step(hash21(id*1.71+3.0),0.30+0.62*uNoche);",
"base=mix(base,mix(vec3(0.10,0.17,0.32),vec3(1.0,0.76,0.44),lit),en);",
"emis+=en*lit*(0.25+uNoche*1.5);shin=110.0;specK=0.4;}",
"vec3 L=normalize(uSun);",
"float dif=max(dot(N,L),0.0);",
"float wrap=pow(clamp((dot(N,L)+0.55)/1.55,0.0,1.0),1.6);",
"vec3 hemi=mix(vec3(0.13,0.12,0.20),vec3(0.40,0.45,0.68),N.y*0.5+0.5);",
"vec3 sunCol=mix(vec3(1.28,0.72,0.44),vec3(0.45,0.42,0.62),uNoche);",
"vec3 col=base*(hemi*(0.78-0.42*uNoche)",
"+sunCol*(dif*0.88+wrap*0.36)*(1.0-0.72*uNoche));",
"vec3 H=normalize(L+V);",
"col+=sunCol*pow(max(dot(N,H),0.0),shin)*specK*(1.0-uNoche*0.55);",
"col+=base*emis*1.8;",
"float fogF=1.0-exp(-dist*dist*0.000038);",
"vec3 fogCol=mix(vec3(0.96,0.56,0.40),vec3(0.10,0.13,0.30),uNoche);",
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
  if(prog){gl.useProgram(prog);
    ["aPos","aNor","aCol","aUv","aMat","aEmis","aAlpha"].forEach(function(n){
      loc[n]=gl.getAttribLocation(prog,n);});
    ["uMVP","uCam","uSun","uNoche","uTime","uViento"].forEach(function(n){
      uni[n]=gl.getUniformLocation(prog,n);});
    buf=gl.createBuffer();
    gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);
    gl.disable(gl.CULL_FACE);}}
if(!prog){document.getElementById("fallback").style.display="block";
  cv.style.display="none";}

/* ---------- geometria ---------- */
function bufNuevo(){return{a:new Float32Array(1<<21),n:0};}
var O=bufNuevo(),T=bufNuevo(),dest=O;
var camRight=[1,0,0],camUp=[0,1,0],camPos=[0,14,52];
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
function caja(cx,cy,cz,sx,sy,sz,col,mat,emis,alpha,r){
  var hx=sx/2,hy=sy/2,hz=sz/2,off=cx*0.37+cz*0.61;
  var esq=[[-hx,-hy,-hz],[hx,-hy,-hz],[hx,-hy,hz],[-hx,-hy,hz],
           [-hx,hy,-hz],[hx,hy,-hz],[hx,hy,hz],[-hx,hy,hz]];
  var P=esq.map(function(p){var q=rot(p,r);return[cx+q[0],cy+q[1],cz+q[2]];});
  var y0=cy-hy,y1=cy+hy;
  quad(P[3],P[2],P[6],P[7],rot([0,0,1],r),col,off+cx-hx,y0,off+cx+hx,y0,
    off+cx+hx,y1,off+cx-hx,y1,mat,emis,alpha);
  quad(P[1],P[0],P[4],P[5],rot([0,0,-1],r),col,off+cx+hx,y0,off+cx-hx,y0,
    off+cx-hx,y1,off+cx+hx,y1,mat,emis,alpha);
  quad(P[2],P[1],P[5],P[6],rot([1,0,0],r),col,off+cz+hz,y0,off+cz-hz,y0,
    off+cz-hz,y1,off+cz+hz,y1,mat,emis,alpha);
  quad(P[0],P[3],P[7],P[4],rot([-1,0,0],r),col,off+cz-hz,y0,off+cz+hz,y0,
    off+cz+hz,y1,off+cz-hz,y1,mat,emis,alpha);
  quad(P[7],P[6],P[5],P[4],rot([0,1,0],r),col,cx-hx,cz+hz,cx+hx,cz+hz,
    cx+hx,cz-hz,cx-hx,cz-hz,mat,emis,alpha);
  quad(P[0],P[1],P[2],P[3],rot([0,-1,0],r),col,cx-hx,cz-hz,cx+hx,cz-hz,
    cx+hx,cz+hz,cx-hx,cz+hz,mat,emis,alpha);}
function suelo(cx,cz,sx,sz,col,mat,emis,alpha,y){
  y=y||0;var hx=sx/2,hz=sz/2;
  quad([cx-hx,y,cz+hz],[cx+hx,y,cz+hz],[cx+hx,y,cz-hz],[cx-hx,y,cz-hz],
    [0,1,0],col,cx-hx,cz+hz,cx+hx,cz+hz,cx+hx,cz-hz,cx-hx,cz-hz,
    mat,emis,alpha);}
var trigCache={};
function trig(seg){if(trigCache[seg])return trigCache[seg];
  var co=[],si=[];for(var i=0;i<=seg;i++){var a=i/seg*Math.PI*2;
    co.push(Math.cos(a));si.push(Math.sin(a));}
  trigCache[seg]={co:co,si:si};return trigCache[seg];}
function cilindro(cx,cy,cz,r,h,col,mat,emis,alpha,eje,seg,r2){
  seg=seg||14;if(r2==null)r2=r;
  var w=eje==="x"?[1,0,0]:eje==="z"?[0,0,1]:[0,1,0];
  var u=eje==="y"?[1,0,0]:[0,1,0];
  var v=eje==="x"?[0,0,1]:eje==="z"?[1,0,0]:[0,0,1];
  var tr=trig(seg),hh=h/2,i;
  for(i=0;i<seg;i++){
    var c1=tr.co[i],s1=tr.si[i],c2=tr.co[i+1],s2=tr.si[i+1];
    var n1=[u[0]*c1+v[0]*s1,u[1]*c1+v[1]*s1,u[2]*c1+v[2]*s1];
    var n2=[u[0]*c2+v[0]*s2,u[1]*c2+v[1]*s2,u[2]*c2+v[2]*s2];
    var p1=[cx+u[0]*c1*r+v[0]*s1*r-w[0]*hh,cy+u[1]*c1*r+v[1]*s1*r-w[1]*hh,
            cz+u[2]*c1*r+v[2]*s1*r-w[2]*hh];
    var p2=[cx+u[0]*c2*r+v[0]*s2*r-w[0]*hh,cy+u[1]*c2*r+v[1]*s2*r-w[1]*hh,
            cz+u[2]*c2*r+v[2]*s2*r-w[2]*hh];
    var p3=[cx+u[0]*c2*r2+v[0]*s2*r2+w[0]*hh,cy+u[1]*c2*r2+v[1]*s2*r2+w[1]*hh,
            cz+u[2]*c2*r2+v[2]*s2*r2+w[2]*hh];
    var p4=[cx+u[0]*c1*r2+v[0]*s1*r2+w[0]*hh,cy+u[1]*c1*r2+v[1]*s1*r2+w[1]*hh,
            cz+u[2]*c1*r2+v[2]*s1*r2+w[2]*hh];
    vert(p1[0],p1[1],p1[2],n1[0],n1[1],n1[2],col,i/seg*4,0,mat,emis,alpha);
    vert(p2[0],p2[1],p2[2],n2[0],n2[1],n2[2],col,(i+1)/seg*4,0,mat,emis,alpha);
    vert(p3[0],p3[1],p3[2],n2[0],n2[1],n2[2],col,(i+1)/seg*4,h,mat,emis,alpha);
    vert(p1[0],p1[1],p1[2],n1[0],n1[1],n1[2],col,i/seg*4,0,mat,emis,alpha);
    vert(p3[0],p3[1],p3[2],n2[0],n2[1],n2[2],col,(i+1)/seg*4,h,mat,emis,alpha);
    vert(p4[0],p4[1],p4[2],n1[0],n1[1],n1[2],col,i/seg*4,h,mat,emis,alpha);}
  var ct=[cx+w[0]*hh,cy+w[1]*hh,cz+w[2]*hh];
  for(i=0;i<seg;i++){
    var a1=tr.co[i],b1=tr.si[i],a2=tr.co[i+1],b2=tr.si[i+1];
    vert(ct[0],ct[1],ct[2],w[0],w[1],w[2],col,0.5,0.5,mat,emis,alpha);
    vert(cx+u[0]*a1*r2+v[0]*b1*r2+w[0]*hh,cy+u[1]*a1*r2+v[1]*b1*r2+w[1]*hh,
      cz+u[2]*a1*r2+v[2]*b1*r2+w[2]*hh,w[0],w[1],w[2],col,
      0.5+a1*0.5,0.5+b1*0.5,mat,emis,alpha);
    vert(cx+u[0]*a2*r2+v[0]*b2*r2+w[0]*hh,cy+u[1]*a2*r2+v[1]*b2*r2+w[1]*hh,
      cz+u[2]*a2*r2+v[2]*b2*r2+w[2]*hh,w[0],w[1],w[2],col,
      0.5+a2*0.5,0.5+b2*0.5,mat,emis,alpha);}}
function esfera(cx,cy,cz,r,col,mat,emis,alpha,esc){
  esc=esc||[1,1,1];var lat=7,lon=10,i,j,pts=[];
  for(i=0;i<=lat;i++){var phi=i/lat*Math.PI,sp=Math.sin(phi),cp=Math.cos(phi);
    for(j=0;j<=lon;j++){var th=j/lon*Math.PI*2,ct=Math.cos(th),st=Math.sin(th);
      pts.push([cx+r*esc[0]*sp*ct,cy+r*esc[1]*cp,cz+r*esc[2]*sp*st,
                sp*ct/esc[0],cp/esc[1],sp*st/esc[2]]);}}
  function V(q){vert(q[0],q[1],q[2],q[3],q[4],q[5],col,0,0,mat,emis,alpha);}
  for(i=0;i<lat;i++)for(j=0;j<lon;j++){
    var a=pts[i*(lon+1)+j],b=pts[i*(lon+1)+j+1];
    var c=pts[(i+1)*(lon+1)+j+1],d=pts[(i+1)*(lon+1)+j];
    V(a);V(b);V(c);V(a);V(c);V(d);}}
function viga(p1,p2,r,col,mat,emis,alpha){
  var dx=p2[0]-p1[0],dy=p2[1]-p1[1],dz=p2[2]-p1[2];
  var len=Math.sqrt(dx*dx+dy*dy+dz*dz)||1;
  var w=[dx/len,dy/len,dz/len];
  var ref=Math.abs(w[1])<0.9?[0,1,0]:[1,0,0];
  var u=[w[1]*ref[2]-w[2]*ref[1],w[2]*ref[0]-w[0]*ref[2],
         w[0]*ref[1]-w[1]*ref[0]];
  var ul=Math.sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2])||1;
  u=[u[0]/ul,u[1]/ul,u[2]/ul];
  var v=[w[1]*u[2]-w[2]*u[1],w[2]*u[0]-w[0]*u[2],w[0]*u[1]-w[1]*u[0]];
  var seg=6,tr=trig(seg),i;
  for(i=0;i<seg;i++){
    var c1=tr.co[i],s1=tr.si[i],c2=tr.co[i+1],s2=tr.si[i+1];
    var n1=[u[0]*c1+v[0]*s1,u[1]*c1+v[1]*s1,u[2]*c1+v[2]*s1];
    var n2=[u[0]*c2+v[0]*s2,u[1]*c2+v[1]*s2,u[2]*c2+v[2]*s2];
    var a=[p1[0]+n1[0]*r,p1[1]+n1[1]*r,p1[2]+n1[2]*r];
    var b=[p1[0]+n2[0]*r,p1[1]+n2[1]*r,p1[2]+n2[2]*r];
    var c=[p2[0]+n2[0]*r,p2[1]+n2[1]*r,p2[2]+n2[2]*r];
    var d=[p2[0]+n1[0]*r,p2[1]+n1[1]*r,p2[2]+n1[2]*r];
    quad(a,b,c,d,n1,col,0,0,1,0,1,len,0,len,mat,emis,alpha);}}
function halo(x,y,z,rad,col,emis,alpha){
  var r=camRight,u=camUp;
  var p1=[x-r[0]*rad-u[0]*rad,y-r[1]*rad-u[1]*rad,z-r[2]*rad-u[2]*rad];
  var p2=[x+r[0]*rad-u[0]*rad,y+r[1]*rad-u[1]*rad,z+r[2]*rad-u[2]*rad];
  var p3=[x+r[0]*rad+u[0]*rad,y+r[1]*rad+u[1]*rad,z+r[2]*rad+u[2]*rad];
  var p4=[x-r[0]*rad+u[0]*rad,y-r[1]*rad+u[1]*rad,z-r[2]*rad+u[2]*rad];
  var save=dest;dest=T;
  quad(p1,p2,p3,p4,[0,0,1],col,0,0,1,0,1,1,0,1,8,emis,alpha);
  dest=save;}
function sombra(cx,cz,sx,sz,y,alpha){
  var save=dest;dest=T;
  suelo(cx,cz,sx,sz,C("#05070d"),8,0,alpha==null?0.34:alpha,y);
  dest=save;}
function conoLuz(x,y,z,rad,alto,col,alpha){
  var save=dest;dest=T;
  cilindro(x,y-alto/2,z,0.12,alto,col,8,0.4,alpha,"y",16,rad);
  dest=save;}
"""
PAGE += r"""
/* ---------- escena: el puerto que anticipa ---------- */
var CONT=["#c94f38","#2e7fb8","#2ea36b","#e0a32e","#7a4fa3","#c2c8d0",
          "#28536e","#b83a5e","#4a7c2f","#d96c2c"];
function contenedor(cx,cy,cz,col,ry){
  caja(cx,cy,cz,6.1,2.6,2.45,C(col),2,0,1,ry?{y:ry}:null);
  var c=Math.cos(ry||0),s=Math.sin(ry||0);
  [-3.02,3.02].forEach(function(dx){
    var ex=cx+dx*c,ez=cz-dx*s;
    caja(ex,cy,ez,0.12,2.5,2.35,C("#1c2530"),5,0,1,ry?{y:ry}:null);});
  caja(cx,cy+1.34,cz,6.2,0.1,2.55,C("#141c26"),5,0,1,ry?{y:ry}:null);}
function gruaSTS(gx,activa,fase,t,noche,pred){
  var acero=C(activa?"#d8dee6":"#5a6675"),oscuro=C("#232e3c");
  var acento=C("#ffb454");
  [-3.4,3.4].forEach(function(dx){[0,7].forEach(function(dz){
    caja(gx+dx,9,dz,0.85,18,0.85,acero,5);
    caja(gx+dx,0.5,dz,1.7,1.0,2.6,oscuro,5);
    cilindro(gx+dx,0.45,dz-0.8,0.45,0.35,C("#10161f"),0,0,1,"x",12);
    cilindro(gx+dx,0.45,dz+0.8,0.45,0.35,C("#10161f"),0,0,1,"x",12);});});
  caja(gx,17.6,3.5,8.4,1.1,8.6,acero,5);
  caja(gx,18.6,-6,1.5,1.0,27,acero,5);
  caja(gx,18.6,10.5,1.5,1.0,6,acero,5);
  caja(gx,22.5,3.5,0.7,7,0.7,acero,5);
  viga([gx,25.8,3.5],[gx,19.1,-19],0.09,oscuro,5);
  viga([gx,25.8,3.5],[gx,19.1,13],0.09,oscuro,5);
  viga([gx-3.4,17,0],[gx+3.4,17,7],0.12,acero,5);
  viga([gx+3.4,17,0],[gx-3.4,17,7],0.12,acero,5);
  caja(gx+2.6,19.8,9.5,3.4,2.6,4.2,C("#e8edf2"),9);
  caja(gx-2.8,19.6,10,2.6,2.2,3.4,acento,5);
  esfera(gx,26.2,3.5,0.32,C("#ff4444"),0,0.6+noche*1.6+Math.sin(t*4+gx)*0.5);
  var ciclo=activa?((t*(0.045+0.05*(1-pred))+fase)%1):0.25;
  var tz,ty,lleva=false;
  if(ciclo<0.3){tz=-14;ty=8.5+ (ciclo/0.3)*7;}
  else if(ciclo<0.55){tz=-14+((ciclo-0.3)/0.25)*19;ty=15.5;lleva=true;}
  else if(ciclo<0.8){tz=5;ty=15.5-((ciclo-0.55)/0.25)*11.5;lleva=true;}
  else{tz=5-((ciclo-0.8)/0.2)*19;ty=15.5;}
  caja(gx,18.0,tz,2.4,0.9,3.0,oscuro,5);
  caja(gx,17.2,tz-1.2,1.7,1.1,1.7,C("#cfe8f5"),4,0,0.92);
  [-2.6,2.6].forEach(function(dx){[-1.0,1.0].forEach(function(dz){
    viga([gx+dx*0.4,17.6,tz+dz],[gx+dx,ty+0.4,tz+dz],0.045,oscuro,5);});});
  caja(gx,ty,tz,6.4,0.55,2.7,acento,5);
  if(lleva)contenedor(gx,ty-1.6,tz,CONT[Math.abs(Math.round(gx))%10],0);
  if(noche>0.25){conoLuz(gx,17.8,tz,5.5,15,C("#ffd9a0"),0.10*noche);
    halo(gx,17.6,tz,2.2,C("#ffce8a"),1.2,0.5*noche);}
  sombra(gx,3.5,11,13,0.06,0.30);}
function barco(cx,cz,escala,t,viento,noche,espera){
  var bob=Math.sin(t*0.7+cx)*(0.10+viento*0.22);
  var roll=Math.sin(t*0.55+cx*0.3)*(0.008+viento*0.02);
  var r={z:roll},L=64*escala,W=11*escala;
  caja(cx,1.6+bob,cz,L,4.6,W,C("#24344d"),6,0,1,r);
  caja(cx+L/2+3.4*escala,1.9+bob,cz,7*escala,4.0,W*0.62,
    C("#24344d"),6,0,1,{z:roll,y:0.0});
  var proa=[cx+L/2+7*escala,2.2+bob,cz];
  viga([cx+L/2,4.0+bob,cz-W/2],proa,0.5,C("#24344d"),6);
  viga([cx+L/2,4.0+bob,cz+W/2],proa,0.5,C("#24344d"),6);
  caja(cx,4.15+bob,cz,L,0.5,W+0.4,C("#7a2e22"),5,0,1,r);
  var filas=espera?2:4,niveles=espera?2:3,i,j,k;
  for(i=0;i<filas;i++)for(j=0;j<7;j++)for(k=0;k<niveles;k++){
    if((i*7+j*3+k)%5===4)continue;
    contenedor(cx-20*escala+j*6.6*escala,
      5.8+bob+k*2.65,cz+(i-(filas-1)/2)*2.7,
      CONT[(i*3+j+k*2)%10],0);}
  var px=cx-27*escala;
  caja(px,9.5+bob,cz,6,11,W*0.86,C("#e9eef4"),9,0,1,r);
  caja(px,15.6+bob,cz,6.6,1.6,W*0.98,C("#dfe7ef"),4,0,1,r);
  caja(px-1,18.6+bob,cz,3.4,4.6,4.4,C("#c94f38"),5,0,1,r);
  caja(px-1,21.1+bob,cz,3.6,0.7,4.6,C("#1c2530"),5,0,1,r);
  cilindro(px+2.6,17.5+bob,cz,0.14,6,C("#aab6c4"),5);
  esfera(px+2.6,20.6+bob,cz,0.3,C("#ffffff"),0,0.5+noche*1.8);
  esfera(cx+L/2+6.6*escala,4.6+bob,cz,0.28,C("#3aff8a"),0,0.4+noche*1.6);
  esfera(cx-L/2,4.6+bob,cz,0.28,C("#ff5544"),0,0.4+noche*1.6);
  if(noche>0.2){halo(px,15.6+bob,cz,4.5,C("#ffd9a0"),1.0,0.4*noche);
    var save=dest;dest=T;
    suelo(cx,cz+W/2+4,L*0.8,7,C("#ffb454"),10,0.5,0.10*noche,0.12);
    dest=save;}
  var save2=dest;dest=T;
  suelo(cx+L/2+8,cz,16,W*0.9,C("#cfe4f2"),10,0.3,
    0.10+viento*0.10,0.10);
  dest=save2;}
function camion(x,z,dir,col,t,noche,vel){
  var y=0.95;
  caja(x+dir*3.4,y+0.55,z,2.2,2.3,2.3,C(col),5);
  caja(x+dir*4.35,y+1.05,z,0.5,1.15,2.1,C("#bfe0f2"),4,0,0.95);
  caja(x-dir*1.2,y+0.75,z,6.4,2.6,2.45,C("#e6ebf1"),2);
  caja(x-dir*1.2,y+0.75,z,6.45,0.35,2.5,C(col),5);
  var giro=t*vel*2.2;
  [[3.4,-1.05],[3.4,1.05],[-2.6,-1.05],[-2.6,1.05],[-0.6,-1.05],
   [-0.6,1.05]].forEach(function(p){
    cilindro(x+dir*p[0],0.55,z+p[1],0.55,0.4,C("#11161e"),0,0,1,"z",14);
    cilindro(x+dir*p[0],0.55,z+p[1]*1.02,0.26,0.42,C("#9fb2c4"),5,0,1,
      "z",10);});
  caja(x+dir*4.55,y+0.25,z-0.75,0.34,0.34,0.34,C("#fff2c4"),0,0.7+noche*2.0);
  caja(x+dir*4.55,y+0.25,z+0.75,0.34,0.34,0.34,C("#fff2c4"),0,0.7+noche*2.0);
  caja(x-dir*4.45,y+0.35,z-0.8,0.28,0.28,0.28,C("#ff4438"),0,0.6+noche*1.6);
  caja(x-dir*4.45,y+0.35,z+0.8,0.28,0.28,0.28,C("#ff4438"),0,0.6+noche*1.6);
  if(noche>0.2){halo(x+dir*4.8,y+0.25,z,1.7,C("#ffe9b0"),1.4,0.55*noche);
    var save=dest;dest=T;
    suelo(x+dir*8.5,z,7,2.6,C("#ffdf9e"),10,0.6,0.13*noche,0.07);
    dest=save;}
  sombra(x,z,11,3.6,0.05,0.32);}
function farola(x,z,noche){
  cilindro(x,4.5,z,0.14,9,C("#39485c"),5,0,1,"y",8);
  viga([x,9,z],[x,9.7,z-1.6],0.10,C("#39485c"),5);
  esfera(x,9.7,z-1.7,0.34,C("#ffd9a0"),0,0.35+noche*2.2);
  if(noche>0.15){halo(x,9.7,z-1.7,2.6,C("#ffce8a"),1.3,0.55*noche);
    conoLuz(x,9.6,z-1.7,4.2,9.4,C("#ffd9a0"),0.09*noche);}}
function escena(t){
  var noche=rasgos[5],viento=rasgos[3],pred=prediccion();
  /* cielo y mar */
  esfera(camPos[0],0,camPos[2],320,C("#ffffff"),7,0,1,[1,0.55,1]);
  suelo(0,-95,420,190,C("#0a2c47"),3,0,1,-0.25);
  suelo(-95,40,110,90,C("#0a2c47"),3,0,1,-0.25);
  suelo(95,40,110,90,C("#0a2c47"),3,0,1,-0.25);
  /* nubes a la deriva con el viento */
  for(var i=0;i<9;i++){
    var nx=((i*47+t*(0.7+viento*2.4))%230)-115;
    var nz=-70-(i%4)*22,ny=34+(i%3)*7;
    var cc=noche>0.5?"#2c3550":"#f4c9b8";
    esfera(nx,ny,nz,7,C(cc),0,0.12,[1.9,0.42,1]);
    esfera(nx+7,ny+1.2,nz+2,5,C(cc),0,0.12,[1.7,0.4,1]);}
  /* montanas y skyline lejano */
  for(i=0;i<7;i++){
    var mx=-120+i*38;
    cilindro(mx,6,-128,26,17,C(noche>0.5?"#1a2438":"#5a4a72"),0,0,1,
      "y",7,2);}
  for(i=0;i<14;i++){
    var bx=-78+i*12,bh=7+((i*37)%13);
    caja(bx,bh/2,42+((i*13)%7),8,bh,8,C("#2b3a52"),9);}
  /* muelle */
  caja(0,-1.1,13,96,2.2,30,C("#8b95a1"),1);
  caja(0,0.06,-1.6,96,0.35,1.2,C("#39485c"),1);
  for(i=0;i<16;i++){ /* bollards y defensas */
    var bxp=-45+i*6;
    cilindro(bxp,0.55,-0.9,0.34,1.1,C("#1e2836"),5,0,1,"y",10);
    cilindro(bxp,1.12,-0.9,0.42,0.22,C("#1e2836"),5,0,1,"y",10);
    caja(bxp+3,-0.7,-2.15,1.4,2.2,0.5,C("#141c26"),0);}
  /* marcas viales del muelle */
  for(i=0;i<22;i++)suelo(-46+i*4.4,8.6,2.2,0.32,C("#e8eef4"),0,0.15,1,0.04);
  suelo(0,11.4,96,0.3,C("#ffb454"),0,0.2,1,0.04);
  for(i=0;i<10;i++)suelo(-42+i*9.3,3.2,5.5,0.28,C("#39c2ff"),0,0.25,1,0.04);
  /* barco principal y cola en espera */
  barco(-2,-15,1,t,viento,noche,false);
  var espera=Math.round(rasgos[0]*5);
  for(i=0;i<espera;i++)
    barco(-72+i*36,-58-(i%2)*16,0.55,t+i*3,viento,noche,true);
  /* gruas: libres segun rasgo */
  var activas=1+Math.round(rasgos[2]*2);
  [-19,0,19].forEach(function(gx,gi){
    gruaSTS(gx,gi<activas,gi*0.37,t,noche,pred);});
  /* pilas de contenedores segun rasgo */
  var niveles=1+Math.round(rasgos[4]*3);
  for(var fila=0;fila<3;fila++)for(i=0;i<9;i++){
    var alt=Math.max(1,niveles-((i+fila)%2));
    for(var k=0;k<alt;k++)
      contenedor(-38+i*8.6,1.32+k*2.65,17+fila*4.4,
        CONT[(i*2+fila*3+k)%10],0);
    sombra(-38+i*8.6,17+fila*4.4,7.4,3.6,0.05,0.26);}
  /* reach stacker */
  var rx=30+Math.sin(t*0.16)*7;
  caja(rx,1.5,13.5,7,2.2,3.2,C("#e0a32e"),5);
  caja(rx+2.4,3.4,13.5,2.0,2.0,2.4,C("#cfe8f5"),4,0,0.95);
  viga([rx+1,2.6,12.6],[rx-6.5,8.6,12.6],0.34,C("#c98f1f"),5);
  viga([rx+1,2.6,14.4],[rx-6.5,8.6,14.4],0.34,C("#c98f1f"),5);
  caja(rx-7.2,8.2,13.5,6.4,0.5,2.7,C("#39485c"),5);
  contenedor(rx-7.2,6.6,13.5,CONT[3],0);
  [[-2.6,-1.5],[-2.6,1.5],[2.6,-1.5],[2.6,1.5]].forEach(function(p){
    cilindro(rx+p[0],0.85,13.5+p[1],0.85,0.55,C("#11161e"),0,0,1,"z",14);});
  sombra(rx,13.5,10,5,0.05,0.3);
  /* camiones: numero y cola segun rasgo y prediccion */
  var nCam=2+Math.round(rasgos[1]*6);
  var vel=(2.6+rasgos[1]*3)*(1-pred*0.55);
  for(i=0;i<nCam;i++){
    var dir=i%2? -1:1;
    var lane=dir>0?6.4:9.6;
    var xx=((i*23+t*vel*dir)%104+104)%104-52;
    camion(xx,lane,dir,CONT[i%10],t,noche,vel);}
  /* farolas */
  for(i=0;i<7;i++)farola(-42+i*14,1.8,noche);
  for(i=0;i<5;i++)farola(-36+i*18,24.5,noche);
  /* faro con haz giratorio */
  cilindro(46,5,-7,2.6,10,C("#e9eef4"),0,0,1,"y",16,1.9);
  cilindro(46,7.6,-7,2.25,2.2,C("#c94f38"),5,0,1,"y",16,2.05);
  cilindro(46,11.2,-7,1.7,2.4,C("#ffe9b0"),4,0.4+noche*1.8,1,"y",12);
  cilindro(46,13.2,-7,0.2,2.0,C("#1c2530"),5,0,1,"y",12,1.9);
  caja(46,-0.6,-7,13,1.6,7,C("#39485c"),1);
  var haz=t*0.55;
  var hx=46+Math.cos(haz)*34,hz=-7+Math.sin(haz)*34;
  var save=dest;dest=T;
  viga([46,11.2,-7],[hx,3.5,hz],1.15,C("#ffe9b0"),10,0.7,
    0.05+noche*0.13);
  dest=save;
  halo(46,11.2,-7,3.4,C("#ffe9b0"),1.5,0.35+noche*0.5);
  /* gaviotas con viento */
  for(i=0;i<11;i++){
    var ga=t*(0.24+viento*0.35)+i*1.7;
    var gx2=Math.cos(ga)*(16+i*2.4),gz2=-12+Math.sin(ga)*(10+i*1.6);
    var gy=17+Math.sin(t*1.3+i)*1.6+(i%3)*2;
    var flap=Math.sin(t*9+i*2.1)*(0.5+viento*0.4);
    caja(gx2,gy,gz2,1.35,0.42,0.55,C("#f2f5f8"),0,0.15,1,{y:ga});
    caja(gx2-1.05,gy+flap*0.5,gz2,2.0,0.07,0.55,C("#dfe7ef"),0,0.1,1,
      {z:flap*0.7});
    caja(gx2+1.05,gy+flap*0.5,gz2,2.0,0.07,0.55,C("#dfe7ef"),0,0.1,1,
      {z:-flap*0.7});}
  /* banderas segun viento */
  for(i=0;i<5;i++){
    var fx=-36+i*18;
    cilindro(fx,4,26.5,0.09,8,C("#aab6c4"),5,0,1,"y",8);
    var onda=Math.sin(t*(3+viento*7)+i)*0.35*(0.3+viento);
    caja(fx+1.15,7.4+onda*0.3,26.5,2.3,1.15,0.06,C(CONT[i*2]),0,0.15,1,
      {y:onda*0.5,z:onda*0.25});}
  /* holograma de los 7 pesos vivos */
  var hx2=-33,hz2=4.5;
  cilindro(hx2,0.35,hz2,4.6,0.7,C("#122540"),5,0.3,1,"y",24);
  var anillo=t*0.8;
  for(i=0;i<28;i++){
    var aa=anillo+i/28*Math.PI*2;
    caja(hx2+Math.cos(aa)*4.6,0.85+Math.sin(t*2+i)*0.12,
      hz2+Math.sin(aa)*4.6,0.24,0.24,0.24,C("#39c2ff"),0,1.6);}
  pesos.forEach(function(w,wi){
    var alto=0.4+Math.abs(w)*16;
    var col=w<0?"#ff7eb6":"#39c2ff";
    caja(hx2-3+wi,0.7+alto/2,hz2,0.62,alto,0.62,C(col),0,1.15,0.92);
    halo(hx2-3+wi,0.9+alto,hz2,0.85,C(col),1.4,0.5);});
  halo(hx2,5.5,hz2,6.5,C("#39c2ff"),0.7,0.16);
}
"""
PAGE += r"""
/* ---------- matrices y bucle ---------- */
function perspectiva(fov,asp,cerca,lejos){
  var f=1/Math.tan(fov/2),nf=1/(cerca-lejos);
  return[f/asp,0,0,0, 0,f,0,0, 0,0,(lejos+cerca)*nf,-1,
         0,0,2*lejos*cerca*nf,0];}
function mirar(eye,centro,up){
  var z=[eye[0]-centro[0],eye[1]-centro[1],eye[2]-centro[2]];
  var zl=Math.hypot(z[0],z[1],z[2]);z=z.map(function(v){return v/zl;});
  var x=[up[1]*z[2]-up[2]*z[1],up[2]*z[0]-up[0]*z[2],up[0]*z[1]-up[1]*z[0]];
  var xl=Math.hypot(x[0],x[1],x[2])||1;x=x.map(function(v){return v/xl;});
  var y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];
  camRight=x;camUp=y;
  return[x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -(x[0]*eye[0]+x[1]*eye[1]+x[2]*eye[2]),
    -(y[0]*eye[0]+y[1]*eye[1]+y[2]*eye[2]),
    -(z[0]*eye[0]+z[1]*eye[1]+z[2]*eye[2]),1];}
function multiplicar(a,b){
  var o=new Array(16).fill(0),i,j,k;
  for(i=0;i<4;i++)for(j=0;j<4;j++)for(k=0;k<4;k++)
    o[j*4+i]+=a[k*4+i]*b[j*4+k];
  return o;}
function subir(b){
  gl.bindBuffer(gl.ARRAY_BUFFER,buf);
  gl.bufferData(gl.ARRAY_BUFFER,b.a.subarray(0,b.n),gl.DYNAMIC_DRAW);
  var attrs=[["aPos",3,0],["aNor",3,3],["aCol",3,6],["aUv",2,9],
             ["aMat",1,11],["aEmis",1,12],["aAlpha",1,13]];
  attrs.forEach(function(at){
    if(loc[at[0]]<0)return;
    gl.enableVertexAttribArray(loc[at[0]]);
    gl.vertexAttribPointer(loc[at[0]],at[1],gl.FLOAT,false,56,at[2]*4);});
  return b.n/14;}
var t0=null;
function frame(ts){
  requestAnimationFrame(frame);
  if(!prog)return;
  if(t0===null)t0=ts;
  var t=(ts-t0)/1000;
  var dpr=Math.min(2,(typeof window!=="undefined"&&window.devicePixelRatio)||1);
  var wpx=Math.round((cv.clientWidth||1120)*dpr);
  var hpx=Math.round(wpx*0.5375);
  if(cv.width!==wpx||cv.height!==hpx){cv.width=wpx;cv.height=hpx;}
  gl.viewport(0,0,cv.width,cv.height);
  if(!tocado)yaw=0.5+Math.sin(t*0.07)*0.34;
  var dist=58/zoom;
  camPos=[Math.sin(yaw)*Math.cos(pitch)*dist,
          4+Math.sin(pitch)*dist,
          2+Math.cos(yaw)*Math.cos(pitch)*dist];
  var mvp=multiplicar(perspectiva(0.92,cv.width/cv.height,0.5,700),
                      mirar(camPos,[0,4.5,-2],[0,1,0]));
  var noche=rasgos[5];
  var sol=[-0.62,0.30+noche*0.55,-0.72];
  O.n=0;T.n=0;dest=O;
  escena(t);
  gl.clearColor(0.05,0.07,0.14,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.useProgram(prog);
  gl.uniformMatrix4fv(uni.uMVP,false,mvp);
  gl.uniform3fv(uni.uCam,camPos);
  gl.uniform3fv(uni.uSun,sol);
  gl.uniform1f(uni.uNoche,noche);
  gl.uniform1f(uni.uTime,t);
  gl.uniform1f(uni.uViento,rasgos[3]);
  gl.disable(gl.BLEND);gl.depthMask(true);
  gl.drawArrays(gl.TRIANGLES,0,subir(O));
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  gl.depthMask(false);
  gl.drawArrays(gl.TRIANGLES,0,subir(T));
  gl.depthMask(true);gl.disable(gl.BLEND);}
requestAnimationFrame(frame);
</script></body></html>
"""

# mat 10: translucido plano (sombras, conos, reflejos, haz)
PAGE = PAGE.replace(
    '"if(vMat>2.5&&vMat<3.5){", /* mar',
    '"if(vMat>9.5&&vMat<10.5){", /* translucido plano */\n'
    '"gl_FragColor=vec4(vCol*(0.30+emis),alpha);return;}",\n'
    '"if(vMat>2.5&&vMat<3.5){", /* mar')
# sombra y cono usan mat 10 (uv de mundo, sin halo radial)
PAGE = PAGE.replace('suelo(cx,cz,sx,sz,C("#05070d"),8,0,',
                    'suelo(cx,cz,sx,sz,C("#05070d"),10,0,')
PAGE = PAGE.replace('cilindro(x,y-alto/2,z,0.12,alto,col,8,0.4,alpha,',
                    'cilindro(x,y-alto/2,z,0.12,alto,col,10,0.55,alpha,')

out = PAGE.replace("__CORE__", CORE)
dest = os.path.join(HERE, "parche/docs/libro/piloto-logistica-3d.html")
os.makedirs(os.path.dirname(dest), exist_ok=True)
with open(dest, "w", encoding="utf-8") as f:
    f.write(out)
print(dest, len(out.encode()))
