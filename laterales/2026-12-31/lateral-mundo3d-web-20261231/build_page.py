"""Genera parche/docs/libro/mundo3d-dinamico.html incrustando
core.js identico al verificado en node. Sin red."""
import os
here = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(here, "core.js"), encoding="utf-8").read()
ui = r"""
const cv=document.getElementById('cv'),ctx=cv.getContext('2d');
const L=new Learner();let seed=1000,playing=true,player=[0,11];
let ep=null,visited={},traj=[],steps=0,arrivals=0;
function newEp(){const r=rng(seed++);ep=makeEpisode(r);ep.r=r;visited={};visited[ep.s]=1;traj=[];steps=0;}
newEp();
function iso(x,y,z){return[420+(x-y)*26,70+(x+y)*13-(z||0)*22];}
function poly(pts,fill){ctx.beginPath();pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle='rgba(0,0,0,.25)';ctx.stroke();}
function box(x,y,h,top,side){const a=iso(x,y,0),b=iso(x+1,y,0),c=iso(x+1,y+1,0),d=iso(x,y+1,0);
 const a2=iso(x,y,h),b2=iso(x+1,y,h),c2=iso(x+1,y+1,h),d2=iso(x,y+1,h);
 poly([d,c,c2,d2],side);poly([b,c,c2,b2],side);poly([a2,b2,c2,d2],top);}
function draw(){ctx.fillStyle='#87b7d9';ctx.fillRect(0,0,840,520);
 for(let y=0;y<N;y++)for(let x=0;x<N;x++){const road=[0,4,9,11].includes(x)||[0,4,9,11].includes(y);
   poly([iso(x,y,0),iso(x+1,y,0),iso(x+1,y+1,0),iso(x,y+1,0)],road?'#555b63':'#7fae6a');}
 for(const k of BUILDINGS){const[x,y]=k.split(',').map(Number);box(x,y,1.6,'#c9a2b8','#8a6a7d');}
 box(ep.g[0],ep.g[1],0.25,'#ffd94d','#c9a227');
 for(const c of ep.cars)box(c[0],c[1],0.35,'#4d7dff','#2d4d99');
 box(player[0],player[1],0.8,'#ffe27a','#c9a227');
 box(ep.s[0],ep.s[1],0.9,'#ff7ab8','#b84d84');
 document.getElementById('info').textContent=
  'Episodios vividos: '+L.episodes+' · llegadas en vivo: '+arrivals+
  ' · pasos episodio: '+steps+' · rosa=agente que aprende, amarillo=tu (WASD/flechas), dorado=meta (clic la mueve)';
 const bars=document.getElementById('bars');bars.innerHTML='';
 L.w.forEach((w,i)=>{const d=document.createElement('div');
  d.textContent=NAMES[i]+' '+w.toFixed(2);
  const b=document.createElement('div');b.style.cssText='height:12px;background:'+(w>=0?'#3a9d5c':'#c94d4d')+';width:'+Math.min(100,Math.abs(w)*18)+'%';
  d.appendChild(b);bars.appendChild(d);});}
function tick(){if(playing){
  const cands=ACTIONS.map(([dx,dy])=>{const nx=ep.s[0]+dx,ny=ep.s[1]+dy;
    const collision=!(nx>=0&&nx<N&&ny>=0&&ny<N)||BUILDINGS.has(nx+','+ny);
    const cand=collision?ep.s:[nx,ny];const f=features(cand,ep.g,ep.cars,visited,collision);
    return{score:f.reduce((a,x,i)=>a+L.w[i]*x,0),cand,f,collision};});
  let pick;if(ep.r()<0.25)pick=cands[Math.floor(ep.r()*4)];
  else{const best=Math.max(...cands.map(c=>c.score));const ties=cands.filter(c=>c.score>=best-1e-12);pick=ties[Math.floor(ep.r()*ties.length)];}
  let reward=-0.05-(pick.collision?1:0);ep.s=pick.cand;visited[ep.s]=(visited[ep.s]||0)+1;steps++;
  for(const c of ep.cars){if(c[2]===1)c[0]=(c[0]+1)%N;else c[1]=(c[1]+1)%N;
    if(BUILDINGS.has(c[0]+','+c[1])){if(c[2]===1)c[0]=(c[0]+1)%N;else c[1]=(c[1]+1)%N;}}
  if(ep.cars.some(c=>c[0]===ep.s[0]&&c[1]===ep.s[1]))reward-=2;
  const done=ep.s[0]===ep.g[0]&&ep.s[1]===ep.g[1];if(done){reward+=10;arrivals++;}
  traj.push([pick.f,reward]);
  if(done||steps>=80){const trans=[];let ret=0;
    for(let i=traj.length-1;i>=0;i--){ret=traj[i][1]+0.95*ret;trans.push([traj[i][0],ret]);}
    L.update(trans);newEp();}}
 draw();setTimeout(tick,160);}
document.getElementById('pause').onclick=()=>{playing=!playing;};
document.getElementById('train').onclick=()=>{for(let i=0;i<50;i++)runEpisode(L.w,seed++,0.25,L);draw();};
document.getElementById('reset').onclick=()=>{location.reload();};
addEventListener('keydown',e=>{const m={w:[0,-1],s:[0,1],a:[-1,0],d:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1],ArrowLeft:[-1,0],ArrowRight:[1,0]}[e.key];
 if(m){const nx=player[0]+m[0],ny=player[1]+m[1];
  if(nx>=0&&nx<N&&ny>=0&&ny<N&&!BUILDINGS.has(nx+','+ny))player=[nx,ny];draw();}});
cv.onclick=e=>{const r=cv.getBoundingClientRect(),px=e.clientX-r.left-420,py=e.clientY-r.top-70;
 const x=Math.round((px/26+py/13)/2-0.5),y=Math.round((py/13-px/26)/2-0.5);
 if(x>=0&&x<N&&y>=0&&y<N&&!BUILDINGS.has(x+','+y))ep.g=[x,y];draw();};
tick();
"""
html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Mundo 3D que aprende — WSP-Lang</title></head>
<body style="font-family:sans-serif;max-width:880px;margin:auto">
<h1>Mundo 3D que aprende (miniatura, no GTA real)</h1>
<p>Ciudad voxel 12x12 en el navegador. El agente rosa vive
episodios, y tras cada uno reescribe sus 6 pesos con ridge en
formula cerrada, sin gradientes ni maestro: mira las barras
moverse. Tu mueves el amarillo con WASD/flechas; clic pone la
meta. Nivel online D: corre en tu navegador, sin backend.
Sellado medido: 65% llega a metas nunca vividas frente a
1,7% con pesos cero o revueltos (Python) y 65% en JS.</p>
<canvas id="cv" width="840" height="520" style="border:1px solid #888"></canvas>
<p id="info"></p>
<button id="pause">Pausa / seguir</button>
<button id="train">Vivir 50 episodios ya</button>
<button id="reset">Reiniciar pesos a cero</button>
<h2>Pesos dinamicos</h2><div id="bars"></div>
<script>{core}
{ui}</script></body></html>"""
out = os.path.join(here, "parche/docs/libro/mundo3d-dinamico.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(html)
print(out, len(html.encode()))
