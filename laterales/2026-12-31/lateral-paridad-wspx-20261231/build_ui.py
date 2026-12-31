import json, pathlib
here = pathlib.Path(__file__).parent
data = (here / "parche/docs/paridad/demo-data.json").read_text(encoding="utf-8")
html = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WSP-Lang — modelos vivos, lado a lado</title>
<style>
:root{color-scheme:light dark;--bg:#0e1220;--card:#171d33;--ink:#eef1ff;--mut:#a7b0d4;--acc:#ff7eb6;--ok:#4ade80;--bad:#f87171;--warn:#fbbf24}
@media (prefers-color-scheme:light){:root{--bg:#f4f6ff;--card:#fff;--ink:#141a33;--mut:#4b5578}}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:2rem 1.2rem .6rem;max-width:1100px;margin:auto}
h1{margin:.2rem 0;font-size:2rem}.slogan{color:var(--acc);font-weight:700;letter-spacing:.02em}
.sub{color:var(--mut);max-width:46rem;line-height:1.5}
main{max-width:1100px;margin:auto;padding:1rem 1.2rem 3rem;display:grid;gap:1.2rem}
.card{background:var(--card);border-radius:16px;padding:1.1rem 1.2rem;box-shadow:0 8px 30px rgba(0,0,0,.18)}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem}
.panel h3{margin:.2rem 0}.panel p{color:var(--mut);font-size:.9rem;margin:.2rem 0 .6rem}
canvas{width:100%;height:190px;border-radius:10px;background:rgba(127,140,200,.12)}
button{background:var(--acc);color:#1a0b14;border:0;border-radius:999px;padding:.55rem 1.2rem;font-weight:700;cursor:pointer}
button:focus-visible,a:focus-visible{outline:3px solid var(--warn);outline-offset:2px}
table{width:100%;border-collapse:collapse}th,td{padding:.45rem .5rem;text-align:right;border-bottom:1px solid rgba(127,140,200,.25)}
th:first-child,td:first-child{text-align:left}.ok{color:var(--ok);font-weight:700}.bad{color:var(--bad)}
code,pre{font-family:ui-monospace,monospace}pre{overflow:auto;background:rgba(127,140,200,.12);padding:.8rem;border-radius:10px}
.bar{display:flex;align-items:center;gap:.6rem;margin:.25rem 0}.bar span{width:3.2rem;color:var(--mut);font-size:.85rem}
.track{flex:1;height:14px;background:rgba(127,140,200,.18);border-radius:7px;position:relative}
.fill{position:absolute;top:0;bottom:0;border-radius:7px;background:var(--acc)}
.vcs{font-family:ui-monospace,monospace;line-height:1.9;overflow:auto;white-space:nowrap}
footer{color:var(--mut);font-size:.9rem;line-height:1.5}
</style></head><body>
<header><div class="slogan">Tecnología para mejorar la vida de todos</div>
<h1>Un modelo estático está muerto. El nuestro vive.</h1>
<p class="sub">WSP-Lang genera modelos dinámicos que aprenden de su interacción
en tiempo real reescribiendo sus pesos por fórmula cerrada: sin gradiente y sin
hardware costoso de entrenamiento. Abajo, la misma prueba sellada en tres
paneles sincronizados: base estática, modelo vivo y placebo de la misma norma.</p></header>
<main>
<section class="card"><h2>Lado a lado, misma semilla, casos sellados</h2>
<div class="panels">
<div class="panel"><h3>Base estática</h3><p>Predice siempre la media. No aprende.</p><canvas id="cv-base" width="480" height="380"></canvas></div>
<div class="panel"><h3>Modelo vivo WSP-Lang</h3><p>28 bytes de pesos, 20 episodios vividos.</p><canvas id="cv-edited" width="480" height="380"></canvas></div>
<div class="panel"><h3>Placebo misma norma</h3><p>Pesos aleatorios con igual energía. Control honesto.</p><canvas id="cv-placebo" width="480" height="380"></canvas></div>
</div>
<p><button id="play">▶ Reproducir sincronizado</button> <span id="frame"></span></p>
<div id="weights"></div></section>

<section class="card"><h2>Evidencia sellada (120 casos nunca vividos)</h2>
<table id="metrics"><thead><tr><th>Brazo</th><th>R² sellado</th><th>Error medio</th></tr></thead><tbody></tbody></table>
<p class="sub" id="note"></p></section>

<section class="card"><h2>Versionado de pesos, como código</h2>
<div class="vcs" id="vcs"></div>
<pre>wsp-vcs init
wsp-vcs commit modelo.safetensors -m "base"
wsp-vcs branch vivo
wsp-vcs diff main vivo
wsp-vcs merge vivo        # conflicto declarado, nunca pisa en silencio
wsp-vcs bisect bueno malo --cmd "python eval.py {path}"</pre></section>

<section class="card"><h2>Instalar y usar</h2>
<pre>pip install weights-wsp            # ligero: CLI + VCS + demos
pip install "weights-wsp[mcp]"     # + servidor MCP para agentes
pip install "weights-wsp[full]"    # + torch / GGUF / transformers

wsplang agent grep modelo.safetensors "*.down_proj.weight"
wsplang agent diff base.safetensors editado.safetensors
wsplang programa.wspl --check
wsplang-mcp                        # MCP por stdio, 27 herramientas</pre></section>

<footer>Paridad de interfaz con los arneses modernos de weight-space
programming (pip, CLI, UI, versionado, demos), con lo que ellos no hacen igual:
veredicto previo, placebo de misma norma y sellado en cada afirmación.
Límite honesto: demo con datos simulados declarados; aún sin serving en vivo
de modelos gigantes ni difusión en GPU. Tecnología para mejorar la vida de todos.</footer>
</main>
<script>
const DEMO = __DATA__;
const $=id=>document.getElementById(id);
const names={base_estatica:"Base estática",editado_vivo:"Modelo vivo WSP-Lang",placebo_misma_norma:"Placebo misma norma",revuelto:"Pesos revueltos",constante_misma_norma:"Constante misma norma"};
$("metrics").querySelector("tbody").innerHTML=Object.entries(DEMO.metrics).map(([k,v])=>
`<tr><td>${names[k]||k}</td><td class="${v.r2>0.9?"ok":"bad"}">${v.r2.toFixed(4)}</td><td>${v.mae.toFixed(4)}</td></tr>`).join("");
$("note").textContent=DEMO.note+" Pesos que viajan: "+DEMO.weights_bytes+" bytes.";
$("vcs").innerHTML=
`● ${DEMO.vcs.base} base estática<br>`+
`├─● ${DEMO.vcs.vivo} rama vivo: pesos reescritos tras 20 episodios<br>`+
`└─● ${DEMO.vcs.placebo} placebo misma norma (control)<br>`+
`merge vivo → conflicto declarado en: ${DEMO.vcs.merge_conflicts.join(", ")||"ninguno"}`;
function drawWeights(ep){
  const w=DEMO.evolution[Math.min(ep,DEMO.evolution.length-1)].weights;
  $("weights").innerHTML="<h3>Pesos reescribiéndose · episodio "+(ep+1)+"/20</h3>"+
   w.map((v,i)=>{const pct=Math.min(100,Math.abs(v)/1.8*100);const left=v<0?50-pct/2:50;
   return `<div class="bar"><span>w${i}</span><div class="track"><div class="fill" style="left:${left}%;width:${pct/2}%"></div></div><span>${v.toFixed(2)}</span></div>`}).join("");
}
function drawPanel(id,key,n){
  const cv=$(id),ctx=cv.getContext("2d"),W=cv.width,H=cv.height;
  ctx.clearRect(0,0,W,H);
  const ys=DEMO.frames.flatMap(f=>[f.true,f.base,f.edited,f.placebo]);
  const lo=Math.min(...ys),hi=Math.max(...ys),X=i=>20+i/(DEMO.frames.length-1)*(W-40),
        Y=v=>H-25-(v-lo)/(hi-lo)*(H-50);
  const line=(k,color,width)=>{ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();
    DEMO.frames.slice(0,n).forEach((f,i)=>i?ctx.lineTo(X(i),Y(f[k])):ctx.moveTo(X(i),Y(f[k])));ctx.stroke();};
  line("true","#94a3c8",3);line(key,key==="edited"?"#4ade80":"#f87171",4);
  ctx.fillStyle="#94a3c8";ctx.font="22px system-ui";ctx.fillText("— verdad",24,34);
  ctx.fillStyle=key==="edited"?"#4ade80":"#f87171";ctx.fillText("— predicción",150,34);
}
let timer=null;
$("play").onclick=()=>{
  if(timer){clearInterval(timer);timer=null;$("play").textContent="▶ Reproducir sincronizado";return;}
  let n=0;$("play").textContent="⏸ Pausar";
  timer=setInterval(()=>{n++;
    drawPanel("cv-base","base",n);drawPanel("cv-edited","edited",n);drawPanel("cv-placebo","placebo",n);
    drawWeights(Math.floor(n/3));$("frame").textContent="caso sellado "+n+"/60";
    if(n>=60){clearInterval(timer);timer=null;$("play").textContent="▶ Reproducir sincronizado";}
  },90);
};
drawPanel("cv-base","base",60);drawPanel("cv-edited","edited",60);drawPanel("cv-placebo","placebo",60);
drawWeights(19);
</script></body></html>
"""
out = here / "parche/docs/paridad/index.html"
out.write_text(html.replace("__DATA__", data), encoding="utf-8")
print(out, out.stat().st_size)
