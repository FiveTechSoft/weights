#!/usr/bin/env python3
"""Genera las 4 paginas piloto en parche/scripts/ (autocontenidas,
sin red, nucleo JS verbatim de core.js, cifras de results.json)."""
import json, os
here = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(here, "core.js"), encoding="utf-8").read()
results = json.load(open(os.path.join(here, "results.json")))
META = {
 "movilidad": ("Piloto Movilidad — el corredor que aprende",
   "Un modelo nace para este corredor, vive episodios de tráfico "
   "simulados y reescribe sus pesos. Sin entrenamiento costoso.",
   "🚗", "#2563eb"),
 "logistica": ("Piloto Logística — el puerto que anticipa",
   "Un modelo nace para este puerto, vive turnos simulados y "
   "anticipa el cuello de botella reescribiendo sus pesos.", "⚓", "#0e7490"),
 "agro": ("Piloto Agrotech — el invernadero que aprende su clima",
   "Un modelo nace para este invernadero, vive días simulados y "
   "recomienda el riego reescribiendo sus pesos.", "🌱", "#15803d"),
 "gaming": ("Piloto Gaming — el NPC que se adapta al jugador",
   "Un modelo nace para este juego, vive partidas simuladas y "
   "ajusta la presión del NPC reescribiendo sus pesos.", "🎮", "#9333ea"),
}
TEMPLATE = """<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITULO__ · WSP-Lang</title><style>
:root{color-scheme:light dark}body{font-family:system-ui,sans-serif;
margin:0 auto;max-width:980px;padding:1rem;line-height:1.5}
nav a{margin-right:1rem}.hero{background:__COLOR__;color:#fff;
border-radius:16px;padding:1.4rem}.grid{display:grid;
grid-template-columns:1fr 1fr;gap:1rem}@media(max-width:700px){
.grid{grid-template-columns:1fr}}canvas{width:100%;border:1px solid
#888;border-radius:12px}label{display:block;margin:.4rem 0}
input[type=range]{width:60%}button{background:__COLOR__;color:#fff;
border:0;border-radius:10px;padding:.6rem 1rem;font-size:1rem;
cursor:pointer}.barra{height:14px;background:#ddd;border-radius:7px;
margin:2px 0 8px}.barra i{display:block;height:100%;
background:__COLOR__;border-radius:7px}table{border-collapse:collapse}
td,th{border:1px solid #888;padding:.3rem .6rem}.nota{opacity:.85}
</style></head><body>
<nav><a href="index.html">Libro</a><a href="en-vivo.html">Ejemplos
en vivo</a><a href="ejemplos.html">Probar online</a>
<a href="https://github.com/FiveTechSoft/weights">GitHub</a></nav>
<section class="hero"><h1>__ICONO__ __TITULO__</h1><p>__DESC__</p>
<p><strong>Tecnología para mejorar la vida de todos</strong></p></section>
<p class="nota"><strong>Piloto con datos simulados declarados</strong>
(no son datos reales): la ley oculta y el ruido están en el código
de esta página. Lo que se demuestra es el mecanismo: el modelo
vive episodios, reescribe sus 7 pesos (14 bytes) con una fórmula
cerrada —sin gradientes ni hardware costoso— y mejora en episodios
sellados nunca vividos. El paso al mundo real es el piloto con
Misión Andalucía, medido con la misma puerta.</p>
<div class="grid"><div><canvas id="escena" width="460" height="300">
</canvas><p id="pred" aria-live="polite"></p>
<button id="vivir">Vivir 20 episodios y reescribir pesos</button>
<button id="reiniciar">Reiniciar</button>
<p id="estado"></p></div>
<div><h2>Rasgos de hoy (muévelos)</h2><div id="rasgos"></div>
<h2>Pesos del modelo (se mueven al aprender)</h2><div id="pesos">
</div></div></div>
<h2>Hechos: prueba sellada (120 episodios nunca vividos)</h2>
<table><tr><th>Modelo</th><th>R² sellado</th><th>Error medio</th></tr>
<tr><td>Aprendiz WSP-Lang (14 bytes)</td><td>__R2__</td><td>__MAE__</td></tr>
<tr><td>Pesos revueltos (mismos bytes)</td><td>__R2R__</td><td>__MAER__</td></tr>
<tr><td>Pesos cero</td><td>__R2C__</td><td>__MAEC__</td></tr>
<tr><td>Predecir la media</td><td>__R2B__</td><td>__MAEB__</td></tr></table>
<p>Reprodúcelo: <code>python3 examples/pilotos_categorias.py --quick</code>
en el repo. Límites honestos: ley lineal construida, rasgos dados,
datos simulados; no afirma resultados reales de calle, puerto,
invernadero ni jugadores.</p>
<footer>FiveTechSoft · WSP-Lang · Tecnología para mejorar la vida
de todos</footer>
<script>
__CORE__
var CLAVE="__CLAVE__",cfg=PILOTOS[CLAVE],rng=mulberry32(cfg.semilla),
vida=[],pesos=[0,0,0,0,0,0,0],x=[.5,.5,.5,.5,.5,.5];
var rasgos=document.getElementById("rasgos");
cfg.rasgos.forEach(function(nombre,i){var l=document.createElement("label");
l.innerHTML=nombre+" ";var s=document.createElement("input");
s.type="range";s.min=0;s.max=100;s.value=50;s.setAttribute("aria-label",nombre);
s.oninput=function(){x[i]=s.value/100;dibuja();};l.appendChild(s);
rasgos.appendChild(l);});
function barras(){var d=document.getElementById("pesos");d.innerHTML="";
cfg.rasgos.concat(["Sesgo"]).forEach(function(nombre,i){
var p=document.createElement("div");p.textContent=nombre+": "+pesos[i].toFixed(3);
var b=document.createElement("div");b.className="barra";
var f=document.createElement("i");f.style.width=Math.min(100,Math.abs(pesos[i])*220)+"%";
if(pesos[i]<0)f.style.background="#dc2626";b.appendChild(f);
d.appendChild(p);d.appendChild(b);});}
function dibuja(){var c=document.getElementById("escena"),g=c.getContext("2d"),
p=predecir(pesos,x),i;
g.fillStyle="#0f172a";g.fillRect(0,0,460,300);
for(i=0;i<24;i++){var h=30+((i*37)%120)*(0.4+p);
g.fillStyle="hsl("+((i*15+200)%360)+",60%,"+(35+p*30)+"%)";
g.fillRect(10+i*19,300-h,15,h);}
g.fillStyle="#fff";g.font="20px system-ui";
g.fillText(cfg.salida,16,34);
g.fillStyle=p>0.66?"#ef4444":p>0.4?"#f59e0b":"#22c55e";
g.fillRect(16,48,428*p,22);g.strokeStyle="#fff";g.strokeRect(16,48,428,22);
document.getElementById("pred").textContent=cfg.salida+": "+
Math.round(p*100)+"% (episodios vividos: "+vida.length+")";barras();}
document.getElementById("vivir").onclick=function(){
for(var i=0;i<20;i++)vida.push(episodio(cfg,rng));
pesos=ridge(vida,0.001);
document.getElementById("estado").textContent="Pesos reescritos tras "+
vida.length+" episodios, en tu navegador, sin servidor.";
dibuja();};
document.getElementById("reiniciar").onclick=function(){
rng=mulberry32(cfg.semilla);vida=[];pesos=[0,0,0,0,0,0,0];dibuja();};
dibuja();
</script></body></html>
"""
os.makedirs(os.path.join(here, "parche", "scripts"), exist_ok=True)
for clave, (titulo, desc, icono, color) in META.items():
    r = results[clave]
    html = (TEMPLATE.replace("__TITULO__", titulo)
            .replace("__DESC__", desc).replace("__ICONO__", icono)
            .replace("__COLOR__", color).replace("__CLAVE__", clave)
            .replace("__CORE__", core)
            .replace("__R2__", "%.3f" % r["aprendiz"]["r2"])
            .replace("__MAE__", "%.3f" % r["aprendiz"]["mae"])
            .replace("__R2R__", "%.3f" % r["revuelto_m"]["r2"])
            .replace("__MAER__", "%.3f" % r["revuelto_m"]["mae"])
            .replace("__R2C__", "%.3f" % r["constante"]["r2"])
            .replace("__MAEC__", "%.3f" % r["constante"]["mae"])
            .replace("__R2B__", "%.3f" % r["base"]["r2"])
            .replace("__MAEB__", "%.3f" % r["base"]["mae"]))
    path = os.path.join(here, "parche", "scripts", f"piloto_{clave}.html")
    open(path, "w", encoding="utf-8").write(html)
    print(path, len(html.encode()))
