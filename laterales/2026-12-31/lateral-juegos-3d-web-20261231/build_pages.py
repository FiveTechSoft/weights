#!/usr/bin/env python3
"""Genera las 5 paginas 3D vistosas (parche/, sin aplicar).
Nucleo de cada juego entre CORE-BEGIN/CORE-END, identico al
que node ejecuta en verify.js. Sin red, sin librerias."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WI = os.path.dirname(HERE)
OUT = os.path.join(HERE, "parche", "docs", "libro")
os.makedirs(OUT, exist_ok=True)

def read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()

CORES = {
    "ajedrez": read(os.path.join(WI, "lateral-ajedrez-web-dinamica-20261231", "core.js")),
    "go": read(os.path.join(HERE, "core-go.js")),
    "rubik": read(os.path.join(HERE, "core-rubik.js")),
    "sudoku": read(os.path.join(HERE, "core-sudoku.js")),
    "mundo": read(os.path.join(WI, "lateral-mundo3d-web-20261231", "core.js")),
}

COMMON_CSS = """
body{font-family:system-ui,sans-serif;background:#14101f;color:#f2ecff;
margin:1.5rem auto;max-width:920px;padding:0 1rem}
h1{color:#ffb4d2;margin-bottom:.2rem}.sub{color:#cbb8e8}
canvas{background:linear-gradient(#241a3d,#171126);border:1px solid #ff96c8;
border-radius:14px;width:100%;max-width:860px;cursor:grab;touch-action:none}
button{background:#2d2341;color:#fff;border:1px solid #ff96c8;border-radius:8px;
padding:.45rem 1rem;cursor:pointer;margin:.25rem .25rem .25rem 0}
button:hover{background:#ff5c8a}.cols{display:flex;gap:2rem;flex-wrap:wrap}
.bar-row{display:grid;grid-template-columns:130px 200px 64px;gap:.5rem;
align-items:center;margin:.22rem 0;font-size:.9rem}
.bar-track{background:#33264d;height:15px;border-radius:4px;position:relative}
.bar{position:absolute;top:0;height:15px;border-radius:4px;transition:all .5s}
.note{color:#b7a6d9;font-size:.92rem} #status{color:#ffd7ea;font-weight:600}
"""

RENDER_JS = r"""
// Render 3D propio: proyeccion con yaw/pitch, caras sombreadas.
let yaw=-0.65,pitch=0.95,SCALE=34,CX=430,CY=300;
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
function proj(x,y,z){const cy=Math.cos(yaw),sy=Math.sin(yaw);
 const cp=Math.cos(pitch),sp=Math.sin(pitch);
 const X=x*cy-y*sy,Y=x*sy+y*cy;
 return[CX+X*SCALE,CY+(Y*cp-z*sp)*SCALE,Y*sp+z*cp];}
function shade(hex,f){const n=parseInt(hex.slice(1),16);
 const r=Math.min(255,((n>>16)&255)*f),g=Math.min(255,((n>>8)&255)*f),
 b=Math.min(255,(n&255)*f);return `rgb(${r|0},${g|0},${b|0})`;}
let POLYS=[];
function face(pts,color){const p=pts.map(q=>proj(q[0],q[1],q[2]));
 POLYS.push({p,depth:p.reduce((a,q)=>a+q[2],0)/p.length,color});}
function box(x,y,z,w,d,h,color){ // esquina (x,y), base z, alto h
 const x2=x+w,y2=y+d,z2=z+h;
 face([[x,y,z2],[x2,y,z2],[x2,y2,z2],[x,y2,z2]],shade(color,1.12));
 face([[x,y2,z],[x2,y2,z],[x2,y2,z2],[x,y2,z2]],shade(color,0.72));
 face([[x2,y,z],[x2,y2,z],[x2,y2,z2],[x2,y,z2]],shade(color,0.88));
 face([[x,y,z],[x2,y,z],[x2,y,z2],[x,y,z2]],shade(color,0.55));
 face([[x,y,z],[x,y2,z],[x,y2,z2],[x,y,z2]],shade(color,0.64));}
function flush(){POLYS.sort((a,b)=>a.depth-b.depth);
 for(const f of POLYS){ctx.beginPath();
  f.p.forEach((q,i)=>i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1]));
  ctx.closePath();ctx.fillStyle=f.color;ctx.fill();
  ctx.strokeStyle="rgba(20,10,40,.35)";ctx.stroke();}
 POLYS=[];}
function sphere(x,y,z,r,base,hi){const p=proj(x,y,z),rr=r*SCALE;
 ctx.beginPath();ctx.ellipse(p[0],p[1]+rr*0.55,rr*0.95,rr*0.34,0,0,7);
 ctx.fillStyle="rgba(0,0,0,.35)";ctx.fill();
 const g=ctx.createRadialGradient(p[0]-rr*0.35,p[1]-rr*0.4,rr*0.1,
  p[0],p[1],rr);g.addColorStop(0,hi);g.addColorStop(1,base);
 ctx.beginPath();ctx.arc(p[0],p[1],rr,0,7);ctx.fillStyle=g;ctx.fill();}
function label(x,y,z,text,color,size){const p=proj(x,y,z);
 ctx.fillStyle=color;ctx.font=`bold ${size||15}px system-ui`;
 ctx.textAlign="center";ctx.fillText(text,p[0],p[1]);}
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
"""

def page(fname, title, sub, core_key, game_js, note):
    html = f"""<!DOCTYPE html>
<html lang="es">
<head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} — WSP-Lang</title><style>{COMMON_CSS}</style></head>
<body>
<h1>{title}</h1><p class="sub">{sub}</p>
<canvas id="cv" width="860" height="560"></canvas>
<p><button id="play">Pausa</button>
<label>Velocidad <select id="speed"><option>0.5</option>
<option selected>1</option><option>2</option><option>4</option></select></label>
<span class="note">Arrastra para girar la camara 3D.</span></p>
<p id="status"></p>
<div class="cols"><div><h2>Pesos conforme aprende</h2>
<div id="weights"></div></div></div>
<p class="note">{note}</p>
<script>
//CORE-BEGIN
{CORES[core_key]}
//CORE-END
{RENDER_JS}
{game_js}
loop();
</script></body></html>
"""
    with open(os.path.join(OUT, fname), "w", encoding="utf-8") as f:
        f.write(html)
    return fname, len(html.encode())

CHESS_JS = r"""
SCALE=52;CY=330;
const WNAMES=["material","movilidad","centro","avance","captura","rey","torre","peon"];
const learner=makeLearner();let seed=31000,frames=[],fi=0,games=0;
function newGame(){frames=[];fi=0;
 const g=selfPlayGame(learner,mulberry32(seed++),
  b=>frames.push(b));games++;
 showWeights(WNAMES,learner.w);
 setStatus(`Partida ${games} contra si mismo: ${frames.length} jugadas, `+
  `resultado ${g.res>0?"blancas":g.res<0?"negras":"tablas"}; pesos reescritos.`);}
const GLYPH={1:"P",2:"N",3:"B",4:"R",5:"Q",6:"K"};
function draw(){ctx.clearRect(0,0,860,560);
 const b=frames[Math.min(fi,frames.length-1)]||startBoard();
 for(let r=0;r<8;r++)for(let f=0;f<8;f++)
  box(f-4,r-4,-0.35,1,1,0.35,(r+f)%2?"#8a5a44":"#e8cfa8");
 flush();
 const order=[];for(let sq=0;sq<64;sq++)if(b[sq])order.push(sq);
 order.sort((a,b2)=>proj(a%8,(a/8)|0,0)[2]-proj(b2%8,(b2/8)|0,0)[2]);
 for(const sq of order){const v=b[sq],r=(sq/8)|0,f=sq%8;
  const h=0.35+Math.abs(v)*0.16;
  box(f-3.72,r-3.72,0,0.56,0.56,h,v>0?"#f5eedd":"#2b2438");flush();
  sphere(f-3.44,r-3.44,h+0.16,0.21,v>0?"#d9c9a8":"#14101f",
   v>0?"#ffffff":"#6a5a8a");
  label(f-3.44,r-3.44,h+0.22,GLYPH[Math.abs(v)],
   v>0?"#5a3a1a":"#ffd7ea",14);}}
function step(){if(fi<frames.length-1){fi++;draw();}
 else newGame(),draw();}
newGame();draw();
"""

GO_JS = r"""
SCALE=58;CY=320;
const WNAMES=["captura","libertades","ataque","apoyo","centro","interior"];
const learner=makeGoLearner();let seed=41000,frames=[],fi=0,games=0;
function newGame(){const g=gplay(learner.w,seed++);frames=g.frames;fi=0;
 learner.learn(g);games++;showWeights(WNAMES,learner.w);
 setStatus(`Partida ${games} contra si mismo (7x7): ${frames.length} `+
  `jugadas, marcador ${g.score}; pesos reescritos.`);}
function draw(){ctx.clearRect(0,0,860,560);
 box(-3.9,-3.9,-0.5,7.8,7.8,0.5,"#c9a86a");flush();
 for(let i=0;i<7;i++){const a=proj(i-3,-3,0.02),b=proj(i-3,3,0.02),
   c=proj(-3,i-3,0.02),d=proj(3,i-3,0.02);
  ctx.strokeStyle="rgba(90,60,20,.7)";ctx.beginPath();
  ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);
  ctx.moveTo(c[0],c[1]);ctx.lineTo(d[0],d[1]);ctx.stroke();}
 const fr=frames[Math.min(fi,frames.length-1)];
 if(!fr)return;const stones=[];
 fr.board.forEach((v,sq)=>{if(v)stones.push([sq,v]);});
 stones.sort((a,b)=>proj(a[0]%7,(a[0]/7)|0,0)[2]-proj(b[0]%7,(b[0]/7)|0,0)[2]);
 for(const[sq,v]of stones){const r=(sq/7)|0,f=sq%7;
  sphere(f-3,r-3,0.28,0.42,v>0?"#0a0a12":"#b9b4c9",
   v>0?"#8a8aa8":"#ffffff");
  if(sq===fr.sq){const p=proj(f-3,r-3,0.75);
   ctx.beginPath();ctx.arc(p[0],p[1],7,0,7);
   ctx.fillStyle="#ff5c8a";ctx.fill();}}}
function step(){if(fi<frames.length-1){fi++;draw();}
 else newGame(),draw();}
newGame();draw();
"""

RUBIK_JS = r"""
SCALE=86;CY=290;pitch=0.62;
const WNAMES=["blanco","amarillo","rojo","naranja","verde","azul"];
const learner=makeRubikLearner();let seed=51000,stickers=null,seq=[],si=0,rounds=0;
function newRound(){const s=scramble(seed++,8);stickers=s.stickers;
 seq=solveRubik(stickers)||[];si=0;rounds++;
 learner.learn(stickers);showWeights(WNAMES,learner.w);
 setStatus(`Ronda ${rounds}: mezcla de 8 giros, resolviendo en `+
  `${seq.length} giros en su modelo aprendido; pesos por lote.`);}
function draw(){ctx.clearRect(0,0,860,560);
 const quads=[];
 for(const s of stickers){
  const n=s.n,t1=Math.abs(n[0])? [0,1,0]:[1,0,0];
  const t2=[n[1]*t1[2]-n[2]*t1[1],n[2]*t1[0]-n[0]*t1[2],n[0]*t1[1]-n[1]*t1[0]];
  const c=s.p.map((v,i)=>v*0.52+n[i]*0.52),pts=[];
  for(const[a,b]of[[-1,-1],[1,-1],[1,1],[-1,1]])
   pts.push(c.map((v,i)=>v+(t1[i]*a+t2[i]*b)*0.46));
  const depth=pts.reduce((acc,q)=>acc+proj(q[0],q[1],q[2])[2],0)/4;
  quads.push({pts,color:s.c,depth});}
 quads.sort((a,b)=>a.depth-b.depth);
 for(const q of quads)face(q.pts,q.color);
 flush();}
function step(){if(si<seq.length){
  stickers=applyMoveSt(stickers,MOVES.find(m=>m[0]===seq[si]));si++;
  yaw+=0.14;draw();
  if(si===seq.length)setStatus(`Resuelto en ${seq.length} giros. `+
   `Pesos de heuristica actualizados por lote.`);}
 else newRound(),draw();}
newRound();draw();
"""

SUDOKU_JS = r"""
SCALE=44;CY=330;
const WNAMES=["digito 1","digito 2","digito 3","digito 4","digito 5",
 "digito 6","digito 7","digito 8","digito 9"];
const learner=makeSudokuLearner();let seed=61000,puzzle=null,steps=[],si=0,rounds=0;
function newRound(){const p=genPuzzle(seed++);puzzle=p.puzzle;
 const t=solveTrace(puzzle);steps=t.steps;si=0;rounds++;
 learner.learn(steps);showWeights(WNAMES,learner.w);
 setStatus(`Sudoku ${rounds}: ${p.clues} pistas, solucion unica; `+
  `deduciendo paso a paso (${steps.length} pasos).`);}
function draw(){ctx.clearRect(0,0,860,560);
 const g=puzzle.slice(),why={};
 for(let k=0;k<si;k++){g[steps[k].i]=steps[k].d;why[steps[k].i]=steps[k].why;}
 const cells=[];
 for(let i=0;i<81;i++){const r=(i/9)|0,c=i%9;
  const clue=puzzle[i]!==0,h=clue?0.22:(g[i]?0.75:0.08);
  cells.push({i,r,c,h,clue});}
 cells.sort((a,b)=>proj(a.c,a.r,0)[2]-proj(b.c,b.r,0)[2]);
 for(const cell of cells){const{ i,r,c,h,clue}=cell;
  const boxCol=((r/3|0)+(c/3|0))%2?"#3a2a5e":"#4a3578";
  box(c-4.5,r-4.5,-0.1,0.94,0.94,h,
   si&&steps[si-1].i===i?"#ff5c8a":boxCol);flush();
  if(g[i])label(c-4.03,r-4.03,h+0.06,String(g[i]),
   clue?"#ffffff":"#ffd7ea",17);}}
function step(){if(si<steps.length){si++;draw();
  const s=steps[si-1];
  if(s.d)setStatus(`Fila ${((s.i/9)|0)+1}, columna ${s.i%9+1}: ${s.d} `+
   `(${s.why==="deduccion"?"unico candidato posible":"busqueda MRV, arnes declarado"}).`);}
 else newRound(),draw();}
newRound();draw();
"""

MUNDO_JS = r"""
SCALE=30;CY=340;
const learner=new Learner();let seed=71000,path=[],pi=0,goal=null,cars=[],eps=0;
function planPath(){const r=rng(seed);const ep=makeEpisode(r);
 goal=ep.g;cars=ep.cars.map(c=>c.slice());let pos=ep.s.slice();
 path=[pos.slice()];const visited={};visited[pos]=1;
 for(let step=0;step<80;step++){let best=null;
  for(const[dx,dy]of[[1,0],[-1,0],[0,1],[0,-1]]){
   const nx=pos[0]+dx,ny=pos[1]+dy;
   const col=!(nx>=0&&nx<N&&ny>=0&&ny<N)||BUILDINGS.has(nx+","+ny);
   const cand=col?pos:[nx,ny];
   const f=features(cand,goal,cars,visited,col);
   const sc=f.reduce((a,x,i)=>a+learner.w[i]*x,0);
   if(!best||sc>best.sc)best={cand,sc};}
  pos=best.cand;visited[pos]=(visited[pos]||0)+1;path.push(pos.slice());
  for(const c of cars){if(c[2]===1)c[0]=(c[0]+1)%N;else c[1]=(c[1]+1)%N;}
  if(pos[0]===goal[0]&&pos[1]===goal[1])break;}}
function newEpisode(){runEpisode(learner.w,seed,0.25,learner);eps++;
 planPath();seed++;pi=0;showWeights(NAMES,learner.w);
 setStatus(`Episodio ${eps}: el agente rosa busca la meta; `+
  `pesos reescritos tras cada episodio vivido.`);}
const HEIGHTS={};BUILDINGS.forEach(k=>{const[x,y]=k.split(",").map(Number);
 HEIGHTS[k]=1.6+((x*7+y*13)%5)*0.55;});
function draw(){ctx.clearRect(0,0,860,560);
 for(let x=0;x<N;x++)for(let y=0;y<N;y++){
  const street=[0,4,9,11].includes(x)||[0,4,9,11].includes(y);
  box(x-6,y-6,-0.25,1,1,0.25,street?"#3c3c4c":"#2e5e3a");}
 flush();
 const items=[];
 BUILDINGS.forEach(k=>{const[x,y]=k.split(",").map(Number);
  items.push({d:proj(x,y,0)[2],fn:()=>{
   box(x-5.85,y-5.85,0,0.7,0.7,HEIGHTS[k],"#7a6aa8");flush();
   for(let wnd=0;wnd<3;wnd++)label(x-5.5,y-5.5,0.6+wnd*0.7,"#",
    "#ffe9a8",10);}});});
 if(goal)items.push({d:proj(goal[0],goal[1],0)[2],fn:()=>{
  box(goal[0]-5.8,goal[1]-5.8,0,0.6,0.6,0.25,"#ffd500");flush();
  sphere(goal[0]-5.5,goal[1]-5.5,0.85,0.3,"#c9a400","#fff3b0");}});
 for(const c of cars)items.push({d:proj(c[0],c[1],0)[2],fn:()=>{
  box(c[0]-5.85,c[1]-5.7,0.05,0.7,0.4,0.32,"#c41e3a");flush();}});
 const pos=path[Math.min(pi,path.length-1)]||[0,0];
 items.push({d:proj(pos[0],pos[1],0)[2]+0.01,fn:()=>{
  sphere(pos[0]-5.5,pos[1]-5.5,0.55,0.38,"#ff5c8a","#ffd7ea");}});
 items.sort((a,b)=>a.d-b.d);for(const it of items)it.fn();}
function step(){if(pi<path.length-1){pi++;draw();}
 else newEpisode(),draw();}
for(let i=0;i<40;i++)runEpisode(learner.w,seed+i,0.25,learner);
seed+=40;eps=40;newEpisode();draw();
"""

pages = [
    page("ajedrez-3d.html", "Ajedrez 3D jugando consigo mismo",
         "Tablero y piezas en 3D; aprende de sus propias partidas reescribiendo sus 8 pesos, sin maestro ni entrenamiento costoso.",
         "ajedrez", CHESS_JS,
         "Fuerza de patio, voraz a 1 jugada, sin enroque ni al paso. La partida se genera con el nucleo verificado y se reproduce en 3D; los pesos cambian tras cada partida."),
    page("go-3d.html", "Go 3D jugando consigo mismo",
         "Piedras esfericas sobre tablero con grosor; captura real por libertades y 6 pesos que se reescriben tras cada partida.",
         "go", GO_JS,
         "7x7, voraz a 1 jugada, ko simple. Aprende de verdad, juega flojo: patio, no motor."),
    page("rubik-3d.html", "Rubik 2x2 en 3D que aprende",
         "Cubo real en 3D: se mezcla, se resuelve giro a giro en su modelo aprendido y sus pesos se actualizan por lote.",
         "rubik", RUBIK_JS,
         "2x2, no 3x3. En los pesos vive el modelo del cubo; la busqueda bidireccional es arnes declarado."),
    page("sudoku-3d.html", "Sudoku 3D paso a paso",
         "Celdas que se elevan al deducir; cada digito con su por que, y pesos heuristicos que se reescriben por lote resuelto.",
         "sudoku", SUDOKU_JS,
         "Deduccion por unico candidato; cuando no basta, busqueda MRV declarada como arnes, no como pesos."),
    page("mundo3d-vistoso.html", "Mundo 3D vistoso que aprende",
         "Ciudad voxel con camara orbital: el agente rosa aprende episodio a episodio reescribiendo sus 6 pesos en vivo.",
         "mundo", MUNDO_JS,
         "Ciudad de juguete 12x12, rasgos dados, voraz a 1 paso. No es una gran produccion: es el mecanismo vivo en miniatura."),
]
for name, size in pages:
    print(name, size)
