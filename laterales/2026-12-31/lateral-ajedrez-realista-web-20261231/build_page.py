"""Genera parche/docs/libro/ajedrez-realista.html: mismo nucleo
verificado de ajedrez-3d.html (byte a byte entre CORE-BEGIN/END),
dibujo nuevo con piezas Staunton realistas torneadas por perfil
de revolucion y caballo extruido. Sin red ni librerias."""
import os, re

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.expanduser(
    "~/workspace/weights-improvement/lateral-juegos-3d-web-20261231"
    "/parche/docs/libro/ajedrez-3d.html"), encoding="utf-8").read()
core = re.search(r"//CORE-BEGIN\n(.*?)\n//CORE-END", src, re.S).group(1)

RENDER = r'''
// Render 3D propio: piezas Staunton realistas. Cada pieza (salvo
// el caballo) es un perfil de revolucion torneado; el caballo es
// un perfil extruido con hocico, crin, oreja y ojo. Luz
// direccional, marfil/ebano, sombras, tablero de madera.
let yaw=-0.65,pitch=0.92,SCALE=52,CX=430,CY=340;
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
function proj(x,y,z){const cy=Math.cos(yaw),sy=Math.sin(yaw);
 const cp=Math.cos(pitch),sp=Math.sin(pitch);
 const X=x*cy-y*sy,Y=x*sy+y*cy;
 return[CX+X*SCALE,CY+(Y*cp-z*sp)*SCALE,Y*sp+z*cp];}
let POLYS=[];
function face(pts,color){const p=pts.map(q=>proj(q[0],q[1],q[2]));
 POLYS.push({p,depth:p.reduce((a,q)=>a+q[2],0)/p.length,color});}
function flush(){POLYS.sort((a,b)=>a.depth-b.depth);
 for(const f of POLYS){ctx.beginPath();
  f.p.forEach((q,i)=>i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]));
  ctx.closePath();ctx.fillStyle=f.color;ctx.fill();}
 POLYS=[];}
const LIGHT=[-0.45,-0.55,0.71];
function matColor(white,nx,ny,nz){
 const d=Math.max(0,nx*LIGHT[0]+ny*LIGHT[1]+nz*LIGHT[2]);
 const rim=Math.pow(1-Math.abs(nz),3)*0.25;
 if(white){const r=196+62*d,g=178+66*d,b=140+86*d;
  return `rgb(${Math.min(255,r)|0},${Math.min(255,g)|0},${Math.min(255,b)|0})`;}
 const r=26+58*d+40*rim,g=20+46*d+30*rim,b=34+72*d+52*rim;
 return `rgb(${r|0},${g|0},${b|0})`;}
// Perfil Staunton por pieza: [radio, altura] de base a corona.
const PROFILE={
1:[[0,0],[.30,0],[.30,.05],[.24,.09],[.20,.14],[.15,.20],[.13,.30],
   [.17,.34],[.17,.38],[.12,.41],[.10,.44],[.13,.50],[.14,.56],
   [.10,.62],[.05,.66],[0,.68]],                       // peon
4:[[0,0],[.34,0],[.34,.06],[.27,.10],[.23,.16],[.20,.24],[.19,.42],
   [.23,.47],[.23,.52],[.26,.55],[.26,.72],[.20,.72],[.20,.64],
   [0,.64]],                                          // torre
3:[[0,0],[.33,0],[.33,.06],[.26,.11],[.21,.17],[.16,.26],[.15,.38],
   [.20,.43],[.20,.48],[.14,.52],[.17,.60],[.18,.70],[.14,.82],
   [.07,.92],[.05,.97],[0,1.0]],                      // alfil
5:[[0,0],[.35,0],[.35,.06],[.28,.11],[.22,.18],[.17,.30],[.16,.48],
   [.21,.54],[.21,.60],[.15,.65],[.19,.74],[.24,.84],[.26,.94],
   [.22,1.0],[0,1.0]],                                // dama
6:[[0,0],[.36,0],[.36,.06],[.29,.11],[.23,.18],[.18,.32],[.17,.52],
   [.22,.58],[.22,.64],[.16,.70],[.20,.80],[.24,.90],[.23,1.0],
   [.16,1.06],[0,1.08]]};                             // rey
const SEG=28;
function lathe(cx,cy,profile,white){
 for(let i=0;i<profile.length-1;i++){
  const[r1,z1]=profile[i],[r2,z2]=profile[i+1];
  for(let s=0;s<SEG;s++){
   const a1=s/SEG*6.2832,a2=(s+1)/SEG*6.2832,am=(a1+a2)/2;
   const dz=z2-z1,dr=r2-r1,L=Math.hypot(dz,dr)||1;
   const nx=Math.cos(am)*dz/L,ny=Math.sin(am)*dz/L,nz=-dr/L;
   face([[cx+r1*Math.cos(a1),cy+r1*Math.sin(a1),z1],
         [cx+r1*Math.cos(a2),cy+r1*Math.sin(a2),z1],
         [cx+r2*Math.cos(a2),cy+r2*Math.sin(a2),z2],
         [cx+r2*Math.cos(a1),cy+r2*Math.sin(a1),z2]],
        matColor(white,nx,ny,nz));}}}
// Caballo: perfil lateral extruido (hocico, crin, oreja).
const KNIGHT_P=[[-.26,0],[.26,0],[.26,.06],[.18,.12],[.08,.22],
 [.14,.36],[.26,.46],[.34,.54],[.33,.63],[.18,.66],[.08,.80],
 [.12,.95],[.02,.90],[-.06,.97],[-.10,.82],[-.20,.66],[-.26,.48],
 [-.25,.30],[-.22,.16],[-.26,.08]];
function knight(cx,cy,white,dir){
 const base=[[0,0],[.34,0],[.34,.06],[.27,.11],[.22,.16],[.20,.22],[0,.22]];
 lathe(cx,cy,base,white);
 const t=.17;
 const P3=KNIGHT_P; // [adelante, altura]
 function V(p,side){return[cx+side*t,cy+dir*p[0],0.16+p[1]*0.82];}
 for(const side of[-1,1]){
  const poly=P3.map(p=>V(p,side));
  face(side*dir>0?poly:poly.slice().reverse(),
       matColor(white,side*0.85,0,0.35));}
 for(let i=0;i<P3.length;i++){
  const a=P3[i],b=P3[(i+1)%P3.length];
  face([V(a,-1),V(a,1),V(b,1),V(b,-1)],matColor(white,0,dir*0.6,0.5));}
 // ojo
 const eye=proj(cx+0.175,cy+dir*0.05,0.16+0.80*0.82);
 ctx.fillStyle=white?"#3a2a18":"#e8dcc0";
 ctx.beginPath();ctx.arc(eye[0],eye[1],2.4,0,7);ctx.fill();}
function ball(cx,cy,z,r,white){
 const p=proj(cx,cy,z),rr=r*SCALE;
 const g=ctx.createRadialGradient(p[0]-rr*.4,p[1]-rr*.45,rr*.12,p[0],p[1],rr);
 g.addColorStop(0,white?"#fffdf4":"#7a6a96");
 g.addColorStop(1,white?"#c9b48c":"#17121f");
 ctx.beginPath();ctx.arc(p[0],p[1],rr,0,7);ctx.fillStyle=g;ctx.fill();}
function box3(cx,cy,z,w,d,h,white,ang){
 const c=Math.cos(ang||0),s=Math.sin(ang||0);
 const cor=[[-w,-d],[w,-d],[w,d],[-w,d]].map(q=>
  [cx+q[0]*c-q[1]*s,cy+q[0]*s+q[1]*c]);
 face(cor.map(q=>[q[0],q[1],z+h]),matColor(white,0,0,1));
 for(let i=0;i<4;i++){const a=cor[i],b=cor[(i+1)%4];
  face([[a[0],a[1],z],[b[0],b[1],z],[b[0],b[1],z+h],[a[0],a[1],z+h]],
       matColor(white,(b[1]-a[1]),-(b[0]-a[0]),0.25));}}
function piece(cx,cy,v){
 const t=Math.abs(v),white=v>0,dir=white?1:-1;
 // sombra
 const sp=proj(cx+0.10,cy+0.12,0);
 ctx.beginPath();ctx.ellipse(sp[0],sp[1],0.34*SCALE,0.15*SCALE,0,0,7);
 ctx.fillStyle="rgba(30,16,8,.38)";ctx.fill();
 if(t===2){knight(cx,cy,white,dir);flush();return;}
 lathe(cx,cy,PROFILE[t],white);
 if(t===4){ // almenas de la torre
  for(let i=0;i<4;i++){const a=i*Math.PI/2+Math.PI/4;
   box3(cx+0.185*Math.cos(a),cy+0.185*Math.sin(a),0.64,
        0.085,0.085,0.13,white,a);}}
 if(t===3){ // corte diagonal de la mitra
  const a=dir>0?Math.PI/2:-Math.PI/2;
  const fx=cx+0.145*Math.cos(a),fy=cy+0.145*Math.sin(a);
  face([[fx-0.10,fy,0.66],[fx+0.10,fy,0.84],[fx+0.13,fy,0.80],
        [fx-0.07,fy,0.62]],white?"#8a6f4d":"#0d0a14");}
 if(t===5){ // corona de puntas con bolas
  for(let i=0;i<8;i++){const a=i/8*6.2832;
   box3(cx+0.20*Math.cos(a),cy+0.20*Math.sin(a),0.96,
        0.035,0.035,0.12,white,a);}
  flush();
  for(let i=0;i<8;i++){const a=i/8*6.2832;
   ball(cx+0.20*Math.cos(a),cy+0.20*Math.sin(a),1.12,0.045,white);}
  ball(cx,cy,1.10,0.085,white);return;}
 if(t===6){ // cruz del rey
  box3(cx,cy,1.04,0.045,0.045,0.24,white,0);
  box3(cx,cy,1.16,0.13,0.045,0.05,white,0);}
 flush();
 if(t===3)ball(cx,cy,1.02,0.05,white);}
function board(){
 // marco de madera
 const F=4.55;
 face([[-F,-F,0],[F,-F,0],[F,F,0],[-F,F,0]],"#5d3a22");
 face([[-F,F,0],[F,F,0],[F,F,-0.32],[-F,F,-0.32]],"#3f2716");
 face([[F,-F,0],[F,F,0],[F,F,-0.32],[F,-F,-0.32]],"#4c2f1b");
 for(let r=0;r<8;r++)for(let f=0;f<8;f++){
  const x=f-4,y=r-4,light=(r+f)%2===0;
  face([[x,y,0.001],[x+1,y,0.001],[x+1,y+1,0.001],[x,y+1,0.001]],
       light?"#ecd7ae":"#9a6544");}
 flush();}
let dragging=false,lx=0,ly=0;
cv.addEventListener("pointerdown",e=>{dragging=true;lx=e.clientX;ly=e.clientY;});
addEventListener("pointerup",()=>dragging=false);
addEventListener("pointermove",e=>{if(!dragging)return;
 yaw+=(e.clientX-lx)*0.01;pitch=Math.max(0.25,Math.min(1.35,pitch+(e.clientY-ly)*0.01));
 lx=e.clientX;ly=e.clientY;draw();});
let playing=true,speed=1,timer=null;
function loop(){clearInterval(timer);
 timer=setInterval(()=>{if(playing)step();},Math.max(60,650/speed));}
document.getElementById("play").onclick=e=>{playing=!playing;
 e.target.textContent=playing?"Pausa":"Reproducir";};
document.getElementById("speed").onchange=e=>{speed=+e.target.value;loop();};
function showWeights(names,w){const el=document.getElementById("weights");
 const max=Math.max(0.2,...w.map(x=>Math.abs(x)));
 el.innerHTML=names.map((n,i)=>{const v=w[i],pct=Math.abs(v)/max*50;
  const left=v<0?50-pct:50;
  return `<div class="bar-row"><span>${n}</span><div class="bar-track">`+
   `<div class="bar" style="left:${left}%;width:${pct}%;background:${v<0?"#7ab8ff":"#ff5c8a"}"></div></div>`+
   `<span>${v.toFixed(3)}</span></div>`;}).join("");}
function setStatus(t){document.getElementById("status").textContent=t;}
const WNAMES=["material","movilidad","centro","avance","captura","rey","torre","peon"];
const learner=makeLearner();let seed=31000,frames=[],fi=0,games=0;
function newGame(){frames=[];fi=0;
 const g=selfPlayGame(learner,mulberry32(seed++),
  b=>frames.push(b));games++;
 showWeights(WNAMES,learner.w);
 setStatus(`Partida ${games} contra si mismo: ${frames.length} jugadas, `+
  `resultado ${g.res>0?"blancas":g.res<0?"negras":"tablas"}; pesos reescritos.`);}
function draw(){const g=ctx.createLinearGradient(0,0,0,560);
 g.addColorStop(0,"#2a1e42");g.addColorStop(1,"#150f24");
 ctx.fillStyle=g;ctx.fillRect(0,0,860,560);
 const b=frames[Math.min(fi,frames.length-1)]||startBoard();
 board();
 const order=[];for(let sq=0;sq<64;sq++)if(b[sq])order.push(sq);
 order.sort((a,b2)=>proj(a%8,(a/8)|0,0)[2]-proj(b2%8,(b2/8)|0,0)[2]);
 for(const sq of order){const r=(sq/8)|0,f=sq%8;
  piece(f-3.5,r-3.5,b[sq]);}}
function step(){if(fi<frames.length-1){fi++;draw();}
 else newGame(),draw();}
newGame();draw();
loop();
'''

HTML = """<!DOCTYPE html>
<html lang="es">
<head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ajedrez realista jugando consigo mismo — WSP-Lang</title><style>
body{font-family:system-ui,sans-serif;background:#14101f;color:#f2ecff;
margin:1.5rem auto;max-width:920px;padding:0 1rem}
h1{color:#ffb4d2;margin-bottom:.2rem}.sub{color:#cbb8e8}
canvas{border:1px solid #ff96c8;border-radius:14px;width:100%;
max-width:860px;cursor:grab;touch-action:none}
button{background:#2d2341;color:#fff;border:1px solid #ff96c8;border-radius:8px;
padding:.45rem 1rem;cursor:pointer;margin:.25rem .25rem .25rem 0}
button:hover{background:#ff5c8a}.cols{display:flex;gap:2rem;flex-wrap:wrap}
.bar-row{display:grid;grid-template-columns:130px 200px 64px;gap:.5rem;
align-items:center;margin:.22rem 0;font-size:.9rem}
.bar-track{background:#33264d;height:15px;border-radius:4px;position:relative}
.bar{position:absolute;top:0;height:15px;border-radius:4px;transition:all .5s}
.note{color:#b7a6d9;font-size:.92rem} #status{color:#ffd7ea;font-weight:600}
.frase{font-size:1.15rem;color:#ffd7ea;font-weight:700}
</style></head>
<body>
<h1>Ajedrez realista jugando consigo mismo</h1>
<p class="frase">Un modelo estático de IA está muerto. Los modelos de IA nuestros están vivos.</p>
<p class="sub">Piezas Staunton torneadas en 3D — peón, torre almenada,
caballo, alfil, dama y rey — que aprenden de sus propias partidas
reescribiendo sus 8 pesos, sin maestro ni entrenamiento costoso.
Tecnología para mejorar la vida de todos.</p>
<canvas id="cv" width="860" height="560"></canvas>
<p><button id="play">Pausa</button>
<label>Velocidad <select id="speed"><option>0.5</option>
<option selected>1</option><option>2</option><option>4</option></select></label>
<span class="note">Arrastra para girar la cámara 3D.</span></p>
<p id="status"></p>
<div class="cols"><div><h2>Pesos conforme aprende</h2>
<div id="weights"></div></div></div>
<p class="note">Fuerza de patio, voraz a 1 jugada, sin enroque ni al paso.
La partida se genera con el núcleo verificado y se reproduce en 3D;
los pesos cambian tras cada partida. Vista previa: la web pública
del repo aún no incluye esta página.</p>
<script>
//CORE-BEGIN
__CORE__
//CORE-END
__RENDER__
</script></body></html>
"""

out = HTML.replace("__CORE__", core).replace("__RENDER__", RENDER)
path = os.path.join(here, "parche/docs/libro/ajedrez-realista.html")
open(path, "w", encoding="utf-8").write(out)
print("bytes", len(out.encode()), path)
