import pathlib
here=pathlib.Path(__file__).parent
core=(here/"core.js").read_text(encoding="utf-8")
html="""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Calidad de mundo 3D que aprende</title>
<style>body{font-family:system-ui;background:#10131c;color:#eee;margin:20px}
canvas{background:#87b5d6;border-radius:12px;max-width:100%}
.bar{display:flex;gap:8px;align-items:center;font-size:13px}
.fill{height:10px;background:#ff7eb6}.track{width:220px;background:#333}
button,input{margin:6px}</style></head><body>
<h1>Escalera de calidad: mundo 3D que aprende</h1>
<p>Ciudad de juguete. El indice visual es un proxy de riqueza
de escena (caras, materiales, luz, props), no fotorrealismo.
El agente reescribe sus 10 pesos tras cada episodio vivido
(ridge cerrado, sin gradientes ni maestro).</p>
<label>Peldano de calidad <input id="stage" type="range" min="0" max="3" value="3"></label>
<span id="stageinfo"></span><br>
<canvas id="cv" width="760" height="540"></canvas>
<div><button id="train">Vivir 25 episodios</button>
<button id="eval">Evaluar sellado (80)</button><span id="out"></span></div>
<div id="weights"></div>
<script>
"""+core+"""
const learner=new Learner();let tick=0;
const palette=["#c96f4a","#d9a05b","#8fa6b8","#b8574d","#e0c084","#7d8c5c","#a67c9e","#5c7d99","#d46a6a","#94b8a2","#c2b280","#8093b8","#b08968","#6a994e","#bc4749","#577590","#f2cc8f","#81b29a","#e07a5f","#3d405b","#f4f1de","#9d8189","#6d8ea0","#c08552"];
function draw(){const s=STAGES[+document.getElementById('stage').value];
 const vi=visualIndex(s);
 document.getElementById('stageinfo').textContent=
  ` rejilla ${s.n}x${s.n}, indice ${vi.index}, caras ${vi.faces}, props ${vi.props}`;
 const cv=document.getElementById('cv'),g=cv.getContext('2d');
 const grad=g.createLinearGradient(0,0,0,540);
 grad.addColorStop(0,'#87b5d6');grad.addColorStop(1,'#d9e8c9');
 g.fillStyle=grad;g.fillRect(0,0,760,540);
 const tw=680/s.n,th=tw/2,ox=380,oy=30;
 const iso=(x,y,z)=>[ox+(x-y)*tw/2,oy+(x+y)*th/2-z];
 for(let sum=0;sum<2*s.n-1;sum++)for(let x=0;x<s.n;x++){const y=sum-x;
  if(y<0||y>=s.n)continue;
  const road=isRoad(x,y),bld=!road&&[2,3].includes(x%6)&&[2,3].includes(y%6);
  const h=bld?1+cellHash(x,y)%s.max_h:0,hh=h*th*0.9;
  // sombra por pasos de luz
  if(h){g.fillStyle='rgba(0,0,0,0.18)';
   const a=iso(x+0.15*s.light,y+0.1*s.light,0),b=iso(x+1+0.15*s.light,y+0.1*s.light,0),
         c=iso(x+1,y+1,0),d=iso(x,y+1,0);
   g.beginPath();g.moveTo(...a);g.lineTo(...b);g.lineTo(...c);g.lineTo(...d);g.fill();}
  const top=[iso(x,y,hh),iso(x+1,y,hh),iso(x+1,y+1,hh),iso(x,y+1,hh)];
  if(h){const mat=palette[cellHash(x,y)%s.materials];
   const left=[iso(x,y+1,0),iso(x+1,y+1,0),iso(x+1,y+1,hh),iso(x,y+1,hh)];
   const right=[iso(x+1,y,0),iso(x+1,y+1,0),iso(x+1,y+1,hh),iso(x+1,y,hh)];
   g.fillStyle=mat;g.globalAlpha=0.75;
   g.beginPath();left.forEach((p,i)=>i?g.lineTo(...p):g.moveTo(...p));g.fill();
   g.globalAlpha=0.55;g.beginPath();right.forEach((p,i)=>i?g.lineTo(...p):g.moveTo(...p));g.fill();
   g.globalAlpha=1;g.fillStyle=mat;}
  else g.fillStyle=road?'#3a3f4a':(cellHash(x,y)%3?'#7fae5c':'#95bf6e');
  g.beginPath();top.forEach((p,i)=>i?g.lineTo(...p):g.moveTo(...p));g.closePath();g.fill();
  if(!bld&&!road&&s.prop_types){const p=cellHash(x,y)%(s.prop_types+1);
   for(let i=0;i<p;i++){const c=iso(x+0.3+0.2*i,y+0.5,0);
    g.fillStyle=i?'#e8c547':'#2e6b30';g.beginPath();
    g.arc(c[0],c[1]-6,4,0,7);g.fill();}}
 }
 // agentes dinamicos sobre calles
 for(let i=0;i<s.agents;i++){const lane=6*(i%4);
  const x=i%2?(tick+i*3)%s.n:lane, y=i%2?lane:(tick+i*2)%s.n;
  const c=iso(x+0.5,y+0.5,0);g.fillStyle=i%3?'#f4d35e':'#ee6c4d';
  g.beginPath();g.arc(c[0],c[1]-4,4,0,7);g.fill();}
 tick++;}
function showWeights(){document.getElementById('weights').innerHTML=
 NAMES.map((n,i)=>`<div class="bar"><span style="width:130px">${n}</span>
 <div class="track"><div class="fill" style="width:${Math.min(100,Math.abs(learner.w[i])*10)}%"></div></div>
 ${learner.w[i].toFixed(2)}</div>`).join('')+
 `<p>Episodios vividos: ${learner.episodes}</p>`;}
document.getElementById('stage').oninput=draw;
document.getElementById('train').onclick=()=>{
 for(let i=0;i<25;i++)runEpisode(learner.w,2000+learner.episodes,0.2,learner);
 showWeights();draw();};
document.getElementById('eval').onclick=()=>{
 const sealed=Array.from({length:80},(_,i)=>12000+i);
 const r=evaluate(learner.w,sealed);
 document.getElementById('out').textContent=
  ` sellado: ${r.success_pct}% en ${r.mean_steps} pasos medios`;};
draw();showWeights();setInterval(draw,400);
</script></body></html>
"""
out=here/"parche/docs/libro/calidad-mundo3d.html"
out.parent.mkdir(parents=True,exist_ok=True)
out.write_text(html,encoding="utf-8")
print(out, len(html.encode()))
