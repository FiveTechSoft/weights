"""Genera parche/docs/libro/musica-viva.html incrustando core.js
identico al verificado en node. Pagina autocontenida sin red."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
core = open(os.path.join(HERE, "core.js"), encoding="utf-8").read()

TEMPLATE = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Musica viva - WSP-Lang</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#14101c;color:#f3eefc}
main{max-width:880px;margin:auto;padding:24px}
h1{color:#f6a8c9} button{background:#3a2b55;color:#fff;border:1px solid #8b6fc7;
border-radius:10px;padding:10px 16px;margin:4px;cursor:pointer;font-size:16px}
button.on{background:#c94f86} input[type=range]{width:220px}
canvas{background:#1e1830;border-radius:12px;width:100%}
.bar{display:flex;align-items:center;gap:8px;font-size:12px}
.bar i{display:block;height:10px;background:#f6a8c9;border-radius:5px}
.card{background:#1e1830;border-radius:12px;padding:16px;margin:14px 0}
small{color:#cbbde8}
</style></head><body><main>
<h1>🎵 Musica viva</h1>
<p>Un modelo miniatura crea musica y aprende viviendo frases: tras cada
frase reescribe sus 138 pesos (ridge en formula cerrada, sin gradientes
ni maestro). Conforme su acierto crece, la melodia crece: 4, 8, 16 y
32 notas, con pausas, duraciones y segunda voz. Elige emocion, pausas
y tempo: sus sesgos aprenden hacia tu preferencia.</p>
<div class="card">
<div id="emotions"></div>
<p>Pausas objetivo <input id="restTarget" type="range" min="0" max="80" value="30">
<span id="restVal">30%</span></p>
<p>Tempo objetivo <input id="tempoTarget" type="range" min="60" max="180" value="110">
<span id="tempoVal">110</span> bpm</p>
<button id="live">Vivir una frase (aprende)</button>
<button id="play">▶ Escuchar su melodia</button>
<button id="reset">Reiniciar</button>
<p id="status"></p>
<canvas id="staff" width="820" height="220"></canvas>
</div>
<div class="card"><h2>Sus pesos, moviendose</h2><div id="weights"></div>
<small>Pesos de intervalo por emocion (norma de cada bloque). Miniatura
diatonica con ley y rasgos dados y valores descubiertos; no es un
compositor general ni mide gusto. El mundo de frases es simulado y
declarado; la pagina corre en tu navegador, sin backend.</small></div>
<script>
__CORE__
</script>
<script>
"use strict";
let learner = new Learner();
let rnd = mulberry32(20261231);
let emotion = 0, stage = 0;
const STAGES = [{notes:4,label:"4 notas"},{notes:8,label:"8 notas + pausas"},
 {notes:16,label:"16 notas + duraciones + emocion"},
 {notes:32,label:"32 notas + segunda voz"}];
const SEMIS = [0,2,4,5,7,9,11];
const freq = d => 261.63 * Math.pow(2, (SEMIS[d % 7] + 12 * Math.floor(d / 7)) / 12);
const $ = id => document.getElementById(id);
EMOTIONS.forEach((name, e) => {
  const b = document.createElement("button");
  b.textContent = name; if (e === 0) b.className = "on";
  b.onclick = () => { emotion = e;
    document.querySelectorAll("#emotions button").forEach((x,i)=>x.className = i===e?"on":"");
    draw(); };
  $("emotions").appendChild(b);
});
$("restTarget").oninput = e => $("restVal").textContent = e.target.value + "%";
$("tempoTarget").oninput = e => $("tempoVal").textContent = e.target.value;
function adapt() {
  const targetRest = $("restTarget").value / 100;
  let rate = 0;
  for (let p = 0; p < 32; p++)
    rate += Math.max(0, Math.min(1, learner.restProb(emotion, p)));
  rate /= 32;
  learner.pauseBias += 0.5 * (targetRest - rate);
  learner.tempoOffset += 0.5 * ($("tempoTarget").value - learner.tempo(emotion));
}
function draw() {
  const notes = learner.generate(emotion, STAGES[stage].notes);
  const c = $("staff"), ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#574a7d";
  for (let i = 0; i < 5; i++) { ctx.beginPath();
    ctx.moveTo(10, 50 + i * 30); ctx.lineTo(810, 50 + i * 30); ctx.stroke(); }
  notes.forEach((n, i) => {
    const x = 30 + i * (760 / Math.max(1, notes.length - 1 || 1));
    const y = 190 - n.degree * 11;
    ctx.fillStyle = n.rest ? "#574a7d" : "#f6a8c9";
    ctx.beginPath(); ctx.arc(x, y, n.long ? 10 : 7, 0, 7); ctx.fill();
    if (stage === 3 && !n.rest) {
      ctx.fillStyle = "#8fd0f6"; ctx.beginPath();
      ctx.arc(x, 190 - Math.min(13, n.degree + 2) * 11, 5, 0, 7); ctx.fill();
    }
  });
  const acc = evaluate(learner, 5000, 25).interval;
  $("status").textContent = "Etapa " + stage + " (" + STAGES[stage].label +
    ") · frases vividas " + learner.phrasesLived +
    " · acierto de validacion " + Math.round(acc * 100) + "%" +
    " · tempo aprendido " + Math.round(learner.tempo(emotion)) + " bpm";
  $("weights").innerHTML = EMOTIONS.map((name, e) => {
    let norm = 0;
    for (let k = 0; k < 5; k++) learner.wI[e * 5 + k].forEach(v => norm += v * v);
    norm = Math.sqrt(norm);
    return '<div class="bar"><span style="width:60px">' + name +
      '</span><i style="width:' + Math.round(norm * 90) + 'px"></i>' +
      norm.toFixed(2) + "</div>";
  }).join("");
  return notes;
}
$("live").onclick = () => {
  learner.live(livePhrase(emotion, 16, rnd));
  adapt();
  const acc = evaluate(learner, 5000, 25).interval;
  if (acc >= 0.70 && stage < 3) stage++;
  draw();
};
$("reset").onclick = () => { learner = new Learner();
  rnd = mulberry32(20261231); stage = 0; draw(); };
$("play").onclick = () => {
  const notes = draw();
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const beat = 60 / learner.tempo(emotion);
  let t = ctx.currentTime + 0.05;
  notes.forEach(n => {
    const dur = beat * (n.long && stage >= 2 ? 2 : 1);
    if (stage === 0 || !n.rest) {
      [[n.degree, 0.22]].concat(stage === 3 ? [[Math.min(13, n.degree + 2), 0.10]] : [])
      .forEach(([d, gain]) => {
        const o = ctx.createOscillator(), g = ctx.createGain();
        o.type = "sine"; o.frequency.value = freq(d);
        g.gain.setValueAtTime(gain, t);
        g.gain.exponentialRampToValueAtTime(0.001, t + dur);
        o.connect(g).connect(ctx.destination); o.start(t); o.stop(t + dur);
      });
    }
    t += dur;
  });
};
draw();
</script></body></html>
"""

html = TEMPLATE.replace("__CORE__", core)
out = os.path.join(HERE, "parche", "docs", "libro", "musica-viva.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    f.write(html)
print(out, len(html.encode("utf-8")), "bytes")
