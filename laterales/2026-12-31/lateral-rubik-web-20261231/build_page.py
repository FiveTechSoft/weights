"""Genera parche/scripts/rubik_dinamico.html desde results.json."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(here, "results.json")))
# Layout de la red: posicion -> (cara, fila, col)
cubies = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
positions = []
for c in cubies:
    for axis in range(3):
        n = [0, 0, 0]; n[axis] = c[axis]
        positions.append((c, tuple(n)))
faces = [(0,1,0), (-1,0,0), (0,0,1), (1,0,0), (0,0,-1), (0,-1,0)]
face_xy = {(0,1,0):(1,0), (-1,0,0):(0,1), (0,0,1):(1,1),
           (1,0,0):(2,1), (0,0,-1):(3,1), (0,-1,0):(1,2)}
layout = []
for c, n in positions:
    others = [a for a in range(3) if n[a] == 0]
    row = 0 if c[others[1]] == 1 else 1
    col = 0 if c[others[0]] == -1 else 1
    fx, fy = face_xy[n]
    layout.append([fx*2+col, fy*2+row])
data = {"layout": layout, "example": r["example"],
        "curve": [{k: c[k] for k in ("batch","transitions",
                  "unique_positions","sealed_pct","weights")}
                  for c in r["curve"]],
        "final_pct": r["final_pct"], "revuelto_pct": r["revuelto_pct"]}
html = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>Rubik 2x2 que aprende — WSP-Lang</title>
<style>body{font-family:system-ui;margin:2em;max-width:760px}
#net{display:grid;grid-template-columns:repeat(8,34px);gap:3px}
.cell{width:34px;height:34px;border-radius:5px;background:#eee}
.bar{height:10px;background:#c0397b;margin:2px 0}
button{margin:.3em;padding:.4em 1em}</style></head><body>
<h1>Rubik 2x2 que aprende de sus giros</h1>
<p>Aprende las permutaciones de sus propios giros (72 bytes) y
reescribe sus pesos heuristicos por lote. Sellado: 40/40 mezclas
de 8 giros nunca vividas; revuelto 0%. La busqueda bidireccional
es arnes declarado; el modelo vive en los pesos.</p>
<h2>Aprendizaje por lote</h2>
<input type="range" id="batch" min="0" max="9" value="9">
<button id="playLearn">▶ aprender</button>
<div id="learnInfo"></div><div id="bars"></div>
<h2>Resolviendo una mezcla sellada</h2>
<div id="net"></div>
<button id="playSolve">▶ resolver</button>
<div id="solveInfo"></div>
<script>
const DATA = __DATA__;
const COLORS = ["#e74c3c","#e67e22","#f1c40f","#ecf0f1","#2ecc71","#3498db"];
const net = document.getElementById("net");
const cells = {};
for (let y=0;y<6;y++) for (let x=0;x<8;x++){
  const d=document.createElement("div"); d.className="cell";
  net.appendChild(d); cells[x+","+y]=d;
}
function draw(state){
  DATA.layout.forEach((xy,i)=>{ cells[xy[0]+","+xy[1]].style.background=COLORS[state[i]]; });
}
function showBatch(b){
  const c = DATA.curve[b];
  document.getElementById("learnInfo").textContent =
    "lote "+c.batch+" · giros vividos "+c.transitions+
    " · posiciones identificadas "+c.unique_positions+"/72"+
    " · sellado resuelto "+c.sealed_pct+"%";
  const bars=document.getElementById("bars"); bars.innerHTML="";
  c.weights.slice(1,13).forEach(w=>{
    const d=document.createElement("div"); d.className="bar";
    d.style.width=Math.min(300,Math.abs(w)*150)+"px";
    d.title=w; bars.appendChild(d);
  });
}
const slider=document.getElementById("batch");
slider.oninput=()=>showBatch(+slider.value);
let timer=null;
document.getElementById("playLearn").onclick=()=>{
  let b=0; clearInterval(timer);
  timer=setInterval(()=>{ slider.value=b; showBatch(b);
    if(++b>9) clearInterval(timer); },700);
};
document.getElementById("playSolve").onclick=()=>{
  let i=0; clearInterval(timer);
  const ex=DATA.example;
  document.getElementById("solveInfo").textContent=
    "mezcla "+ex.scramble.join(" ")+" → plan "+ex.plan.join(" ");
  timer=setInterval(()=>{ draw(ex.states[i]);
    if(++i>=ex.states.length) clearInterval(timer); },700);
};
showBatch(9); draw(DATA.example.states[0]);
</script></body></html>
"""
html = html.replace("__DATA__", json.dumps(data))
out = os.path.join(here, "parche/scripts/rubik_dinamico.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8").write(html)
print(out, len(html))
