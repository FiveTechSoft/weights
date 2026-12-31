#!/usr/bin/env python3
"""Genera parche/docs/libro/piloto-agrotech-3d.html (byte-identico)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
CORE = open(os.path.join(HERE, "..", "lateral-pilotos-categorias-web-20261231",
                         "core.js"), encoding="utf-8").read()
HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Piloto Agrotech 3D — el invernadero que aprende · WSP-Lang</title>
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
border-radius:20px;overflow:hidden;background:#0a1a10}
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
<p class="kicker">Piloto en vivo · Agrotech 3D alta calidad · demo en marcha</p>
<h1>El invernadero que aprende su clima</h1>
<p class="lead">Un invernadero en 3D ya en marcha al abrirlo: arcos de cristal con
reflejos, ventiladores, hileras de cultivo que se mecen, goteo y aspersores que
responden al riego que predice el modelo. Mueve temperatura, humedad, sol o suelo
seco y mira la escena obedecer. El modelo no viene entrenado de fábrica: nace aquí,
vive episodios y reescribe sus 7 pesos (14 bytes) con una fórmula cerrada, sin
gradientes ni hardware costoso.</p>
<p class="frase">Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.</p>
<p class="slogan">Tecnología para mejorar la vida de todos</p>
</section>
<div class="stage">
<canvas id="escena" width="1120" height="560" aria-label="Invernadero 3D con cultivo y riego en vivo"></canvas>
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
Límites honestos: ley lineal construida, rasgos dados, render 3D propio sin WebGL
ni texturas fotográficas.</p></section>
</div></div>
<script>
//CORE-BEGIN
__CORE__
//CORE-END
</script>
<script>
"use strict";
var cfg=PILOTOS.agro, cv=document.getElementById("escena"), c=cv.getContext("2d");
var W=cv.width,H=cv.height,yaw=-0.42,pitch=0.34,zoom=1,t0=performance.now();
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
cv.addEventListener("pointerdown",function(e){drag={x:e.clientX,y:e.clientY};cv.setPointerCapture(e.pointerId);});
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
function archPt(a,z){return P(Math.cos(a)*5.2,Math.sin(a)*3.6,z);}
function draw(now){
  var t=(now-t0)/1000,p=pred(),temp=rasgos[0],hum=rasgos[1],sol=rasgos[2],
      viento=rasgos[3],seco=rasgos[4];
  /* cielo: degradado amanecer, sol con halo, nubes en deriva */
  var g=c.createLinearGradient(0,0,0,H);
  g.addColorStop(0,"#7ec8e3");g.addColorStop(.45,"#cfe8c9");g.addColorStop(1,"#f7e3ae");
  c.fillStyle=g;c.fillRect(0,0,W,H);
  var sunX=W*(0.18+0.6*sol),sunY=H*(0.34-0.2*sol);
  var sg=c.createRadialGradient(sunX,sunY,4,sunX,sunY,150);
  sg.addColorStop(0,"rgba(255,236,170,"+(0.55+0.4*sol)+")");sg.addColorStop(1,"rgba(255,236,170,0)");
  c.fillStyle=sg;c.fillRect(0,0,W,H);
  ell([sunX,sunY],26,26,"#fff3b0"); /* sol */
  c.fillStyle="rgba(255,255,255,.82)"; /* nubes */
  for(var i=0;i<6;i++){var nx=((i*230+t*(6+viento*22))%(W+260))-130,ny=42+i*26;
    ell([nx,ny],58,15,"rgba(255,255,255,.78)");ell([nx+38,ny+6],42,12,"rgba(255,255,255,.7)");}
  /* montanas y campo lejano con niebla */
  poly([[0,H*.52],[150,H*.34],[300,H*.5],[470,H*.3],[650,H*.5],[830,H*.36],[W,H*.52],[W,H*.62],[0,H*.62]],
       "rgba(90,130,110,.55)"); /* montanas */
  poly([[0,H*.58],[W,H*.56],[W,H],[0,H]],"#79a85b");
  c.fillStyle="rgba(240,248,240,"+(0.10+hum*0.22)+")";c.fillRect(0,H*.5,W,H*.14); /* niebla */
  /* suelo-surcos: color segun suelo seco, grietas si seco alto */
  var soil="rgb("+Math.round(96+seco*90)+","+Math.round(66+seco*36)+",38)";
  poly([P(-6.4,0,-1),P(6.4,0,-1),P(6.4,0,15),P(-6.4,0,15)],soil);
  for(var r=-3;r<=3;r++){var x=r*1.8;
    poly([P(x-.62,.02,-.6),P(x+.62,.02,-.6),P(x+.62,.02,14.6),P(x-.62,.02,14.6)],
         r%2?"rgba(60,90,40,.35)":"rgba(120,160,70,.30)"); /* surcos */
    line(P(x-.62,.03,-.6),P(x-.62,.03,14.6),"rgba(50,35,18,.5)",1);}
  if(seco>0.45){c.strokeStyle="rgba(40,26,12,.65)"; /* grietas */
    for(var k=0;k<26;k++){var gx=-5+((k*37)%100)/10,gz=(k*53)%14;
      line(P(gx,.04,gz),P(gx+.35,.04,gz+.3),"rgba(40,26,12,.65)",1.2);}}
  /* tanque de agua + tuberias (derecha) */
  var tk=P(6.9,0,3),tkT=P(6.9,2.4,3);
  poly([[tk[0]-30,tk[1]],[tk[0]+30,tk[1]],[tkT[0]+30,tkT[1]],[tkT[0]-30,tkT[1]]],"#b9cdd6","#5d7d8c",2); /* tanque */
  var lvl=tk[1]-(tk[1]-tkT[1])*(0.25+0.65*(1-p));
  c.fillStyle="rgba(40,140,220,.75)";c.fillRect(tk[0]-28,lvl,56,tk[1]-lvl);
  ell(tkT,30,8,"#d7e6ee");
  line(P(6.9,.25,3),P(5.2,.25,3),"#7d99a8",5); /* tuberias */
  line(P(5.2,.25,3),P(5.2,.25,13),"#7d99a8",4);
  /* ventiladores pared fondo: giran segun temperatura */
  [-3.2,0,3.2].forEach(function(fx){var fp=P(fx,2.5,14.2);
    c.beginPath();c.arc(fp[0],fp[1],fp[3]*.42,0,7);
    c.fillStyle="rgba(230,240,245,.85)";c.fill();c.strokeStyle="#5d7d8c";c.stroke();
    for(var b=0;b<3;b++){var a=t*(1+temp*9)+b*2.09; /* ventiladores */
      line(fp,[fp[0]+Math.cos(a)*fp[3]*.36,fp[1]+Math.sin(a)*fp[3]*.36],"#476b7a",3);}});
  /* hileras de cultivo: plantas-hojas, frutos, viento-mecer, sombras */
  var objs=[];
  [-3.6,-1.8,0,1.8,3.6].forEach(function(rx,ri){
    for(var zi=0;zi<9;zi++)objs.push({x:rx,z:1.2+zi*1.55,ri:ri,zi:zi});});
  objs.sort(function(a,b){return P(b.x,0,b.z)[2]-P(a.x,0,a.z)[2];});
  objs.forEach(function(o){
    var base=P(o.x,0,o.z),s=base[3],sway=Math.sin(t*2.2+o.z+o.ri)*viento*.16;
    var grow=0.75+p*0.55+((o.ri+o.zi)%3)*0.08,ph=s*1.05*grow;
    ell([base[0]+s*.22,base[1]+2],s*.42,s*.10,"rgba(20,40,15,.35)"); /* sombras */
    line(base,[base[0]+sway*s,base[1]-ph],"#2e6b2e",Math.max(1.5,s*.05)); /* tallo */
    for(var lf=0;lf<6;lf++){var ly=base[1]-ph*(0.3+lf*0.13),
        side=lf%2?1:-1,lx=base[0]+sway*s*(0.4+lf*0.1)+side*s*.30;
      ell([lx,ly],s*.30,s*.11,lf%2?"#3f9e4d":"#57b25e",side*0.55+sway); /* plantas-hojas */}
    for(var fr=0;fr<4;fr++){var fy=base[1]-ph*(0.35+fr*0.17),
        fx=base[0]+sway*s+((fr%2)?s*.17:-s*.17);
      ell([fx,fy],s*.085,s*.085,fr<2?"#e63946":"#ff8c42");} /* frutos */
  });
  /* sensores-led en postes */
  [-4.6,4.6].forEach(function(sx,si){[3.5,9.5].forEach(function(sz){
    var sp=P(sx,0,sz),tp=P(sx,1.15,sz);line(sp,tp,"#dfe8ee",3);
    ell(tp,5,5,(Math.sin(t*4+si+sz)>0)?"#2ee6a8":"#ffd166");});}); /* sensores-led */
  /* goteo: lineas + gotas segun riego predicho */
  [-3.6,-1.8,0,1.8,3.6].forEach(function(rx){
    line(P(rx,.16,.8),P(rx,.16,13.6),"rgba(30,30,30,.75)",2);});
  c.fillStyle="rgba(80,180,255,.9)";
  var nd=Math.round(p*90);
  for(var d=0;d<nd;d++){var dx=[-3.6,-1.8,0,1.8,3.6][d%5],
      dz=1+((d*1.37)%12.4),dy=1.5-((t*1.4+d*0.37)%1.45);
    var dp=P(dx,dy,dz);ell(dp,2.2,3.4,"rgba(80,180,255,.9)");} /* gotas goteo */
  /* aspersores: arcos de gotas + arcoiris tenue si riego alto y sol */
  if(p>0.42){[-2.7,2.7].forEach(function(ax){[4,10].forEach(function(az){
      var ap=P(ax,1.7,az);line(P(ax,0,az),ap,"#8aa5b5",3);
      for(var a2=0;a2<26;a2++){var ph2=(a2/26+t*.7)%1,ang=ph2*Math.PI;
        var wp=P(ax+Math.cos(ang)*1.7*(ax<0?1:-1)*0+Math.cos(ang)*1.5,
                 1.7+Math.sin(ang)*.9-ph2*ph2*1.6,az+Math.sin(a2)*.4);
        ell(wp,2,2,"rgba(140,210,255,.75)");}});}); /* aspersores */
    if(sol>0.45){c.lineWidth=7; /* arcoiris */
      ["rgba(255,90,90,.20)","rgba(255,190,80,.20)","rgba(120,220,120,.20)","rgba(90,160,255,.20)"]
      .forEach(function(col,ci){c.beginPath();
        c.arc(W*.62,H*.78,190-ci*9,Math.PI*1.08,Math.PI*1.72);
        c.strokeStyle=col;c.stroke();});}}
  /* humedad-niebla interior */
  if(hum>0.25){for(var m=0;m<7;m++){var mp=P(-4+m*1.3,.7+((m*29)%10)/14,3+m*1.4);
    ell(mp,mp[3]*1.15,mp[3]*.24,"rgba(245,252,248,"+(hum*0.20)+")");}}
  /* abejas */
  for(var be=0;be<5;be++){var bx=Math.sin(t*.9+be*1.7)*3.6,bz=4+be*1.8+Math.cos(t*.7+be)*.7;
    var bp=P(bx,1.5+Math.sin(t*3+be)*.25,bz);
    ell(bp,4.5,3.2,"#ffd23f");line([bp[0]-2,bp[1]-3],[bp[0]+3,bp[1]-6],"rgba(255,255,255,.85)",2);}
  /* arcos-cristal + reflejos + malla-sombra (encima, translucido) */
  var zs=[0.6,3.4,6.2,9,11.8,14.4];
  for(var zi2=0;zi2<zs.length-1;zi2++){
    for(var ai=0;ai<10;ai++){var a1=ai/10*Math.PI,a2=(ai+1)/10*Math.PI;
      poly([archPt(a1,zs[zi2]),archPt(a2,zs[zi2]),archPt(a2,zs[zi2+1]),archPt(a1,zs[zi2+1])],
           ai>=4&&ai<=6?"rgba(90,140,90,.20)":"rgba(190,230,245,.13)");}} /* malla-sombra central */
  zs.forEach(function(z){c.beginPath();
    for(var ai2=0;ai2<=20;ai2++){var pp=archPt(ai2/20*Math.PI,z);
      ai2?c.lineTo(pp[0],pp[1]):c.moveTo(pp[0],pp[1]);}
    c.strokeStyle="rgba(235,248,255,.9)";c.lineWidth=3;c.stroke();}); /* arcos-cristal */
  for(var ai3=1;ai3<10;ai3++){var aa=ai3/10*Math.PI;
    line(archPt(aa,zs[0]),archPt(aa,zs[zs.length-1]),"rgba(220,240,250,.55)",1.6);}
  /* reflejos diagonales en el cristal segun sol */
  c.save();c.globalAlpha=0.10+sol*0.16;c.fillStyle="#ffffff";
  poly([[W*.30,H*.08],[W*.44,H*.08],[W*.30,H*.62],[W*.18,H*.62]],"#ffffff");
  poly([[W*.58,H*.05],[W*.65,H*.05],[W*.52,H*.55],[W*.46,H*.55]],"#ffffff");
  c.restore(); /* reflejos */
  /* luz calida segun sol / calor */
  c.fillStyle="rgba(255,170,60,"+(temp*sol*0.10)+")";c.fillRect(0,0,W,H);
  if(playing&&now-lastLive>1100){lastLive=now;vivir();}
  requestAnimationFrame(draw);}
sync();vivir(); /* demo en marcha al abrir */
requestAnimationFrame(draw);
</script>
</main></body>
</html>
"""
# quitar cierre main duplicado si aparece
HTML = HTML.replace("</script>\n</main></body>", "</script>\n</body>")
out = HTML.replace("__CORE__", CORE.rstrip("\n"))
path = os.path.join(HERE, "parche/docs/libro/piloto-agrotech-3d.html")
os.makedirs(os.path.dirname(path), exist_ok=True)
open(path, "w", encoding="utf-8").write(out)
print(path, len(out.encode()))
