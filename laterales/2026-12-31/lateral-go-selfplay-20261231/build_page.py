"""Genera pagina.html dinamica desde results.json (sin cifras a mano).

Muestra Go jugando consigo mismo (replay de la partida de muestra
self-play con pesos finales) y los pesos por generacion cambiando.
HTML autonomo, sin recursos externos, determinista.
"""
import json
import os

from experiment import State, apply_move

here = os.path.dirname(os.path.abspath(__file__))
results = json.load(open(os.path.join(here, "results.json"), encoding="utf-8"))


def boards_for_moves(moves):
    state = State()
    boards = [board_str(state)]
    for point in moves:
        nxt = apply_move(state, point)
        assert nxt is not None, f"jugada ilegal en replay: {point}"
        state = nxt
        boards.append(board_str(state))
    return boards, state


def board_str(state):
    out = []
    for p in range(49):
        bit = 1 << p
        out.append("B" if state.black & bit else
                   "W" if state.white & bit else ".")
    return "".join(out)


sample = results["sample_game"]
boards, final_state = boards_for_moves(sample["moves"])
assert final_state.black == sample["final_black"]
assert final_state.white == sample["final_white"]

data = {
    "feature_names": results["feature_names"],
    "weights_by_gen": results["weights_by_gen"],
    "sealed": results["sealed"],
    "verdict": results["verdict"],
    "I": results["I"],
    "boards": boards,
    "moves": sample["moves"],
    "sample_score_diff": sample["score_diff"],
    "sample_result_black": sample["result_black"],
}

html = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Go jugando consigo mismo — WSP-Lang</title>
<style>
body{font-family:system-ui,sans-serif;background:#181822;color:#eee;
margin:2rem auto;max-width:860px;padding:0 1rem}
h1{color:#ffb4d2} .cols{display:flex;gap:2rem;flex-wrap:wrap}
#board{display:grid;grid-template-columns:repeat(7,52px);gap:2px;
background:#c9a86a;padding:10px;border-radius:8px;width:max-content}
.cell{width:52px;height:52px;border-radius:50%;background:transparent;
display:flex;align-items:center;justify-content:center}
.cell.B{background:radial-gradient(circle at 35% 35%,#666,#000)}
.cell.W{background:radial-gradient(circle at 35% 35%,#fff,#bbb)}
.cell.last{outline:3px solid #ff5c8a}
button{background:#2d2341;color:#fff;border:1px solid #ff96c8;
border-radius:8px;padding:.45rem .9rem;cursor:pointer;margin:.2rem}
button.on{background:#ff5c8a}
.bar-row{display:grid;grid-template-columns:110px 220px 70px;gap:.5rem;
align-items:center;margin:.25rem 0}
.bar-track{background:#333;height:16px;border-radius:4px;position:relative}
.bar{position:absolute;top:0;height:16px;border-radius:4px;
transition:all .6s ease}
table{border-collapse:collapse}td,th{border:1px solid #555;padding:.3rem .7rem}
.note{color:#bbb}
</style>
</head>
<body>
<h1>Go jugando consigo mismo</h1>
<p>Tablero 7x7. Nadie le enseno valores: jugo 3 generaciones x 120
partidas contra si mismo y tras cada generacion reescribio sus
8 pesos con una formula cerrada (ridge, sin gradientes) desde los
resultados de sus propias partidas. Abajo, una partida self-play
con los pesos finales y los pesos cambiando por generacion.</p>
<div class="cols">
<div>
<div id="board"></div>
<p><button id="prev">&#9664;</button>
<button id="play">Reproducir</button>
<button id="next">&#9654;</button>
<span id="counter"></span></p>
<p class="note" id="sample-note"></p>
</div>
<div>
<h2>Pesos conforme aprende</h2>
<p id="gen-buttons"></p>
<div id="weights"></div>
<h2>Sellado (30 partidas por cruce)</h2>
<div id="sealed"></div>
<p class="note">Limite honesto: fuerza de patio. Contra la base
clasica dada (piedras+territorio+prisioneros) solo gana el
porcentaje de la tabla; voraz a 1 jugada, sin busqueda ni
lectura de vida/muerte, 7x7 no 19x19. La pagina muestra datos
reales del experimento; no entrena en el navegador.</p>
</div>
</div>
<script>
const DATA = __DATA__;
let ply = 0, timer = null, gen = DATA.weights_by_gen.length - 1;
const boardEl = document.getElementById('board');
for (let i = 0; i < 49; i++) {
  const d = document.createElement('div');
  d.className = 'cell'; boardEl.appendChild(d);
}
function drawBoard() {
  const b = DATA.boards[ply];
  [...boardEl.children].forEach((cell, i) => {
    cell.className = 'cell' + (b[i] === '.' ? '' : ' ' + b[i])
      + (ply > 0 && DATA.moves[ply - 1] === i ? ' last' : '');
  });
  document.getElementById('counter').textContent =
    'Jugada ' + ply + ' / ' + DATA.moves.length
    + (ply > 0 && DATA.moves[ply - 1] === -1 ? ' (paso)' : '');
}
document.getElementById('next').onclick = () => {
  ply = Math.min(ply + 1, DATA.moves.length); drawBoard(); };
document.getElementById('prev').onclick = () => {
  ply = Math.max(ply - 1, 0); drawBoard(); };
document.getElementById('play').onclick = (e) => {
  if (timer) { clearInterval(timer); timer = null;
    e.target.textContent = 'Reproducir'; return; }
  if (ply >= DATA.moves.length) ply = 0;
  e.target.textContent = 'Pausa';
  timer = setInterval(() => {
    ply++;
    if (ply >= DATA.moves.length) { ply = DATA.moves.length;
      clearInterval(timer); timer = null;
      e.target.textContent = 'Reproducir'; }
    drawBoard();
  }, 450);
};
document.getElementById('sample-note').textContent =
  'Partida de muestra: gana ' +
  (DATA.sample_result_black === 1 ? 'negro' : 'blanco') +
  ' por ' + Math.abs(DATA.sample_score_diff).toFixed(1) +
  ' puntos (komi 6,5).';
const genLabels = ['Iniciales (cero)', 'Tras generacion 1',
  'Tras generacion 2', 'Tras generacion 3 (finales)'];
const gb = document.getElementById('gen-buttons');
DATA.weights_by_gen.forEach((w, i) => {
  const btn = document.createElement('button');
  btn.textContent = genLabels[i] || ('Gen ' + i);
  btn.onclick = () => { gen = i; drawWeights(); };
  gb.appendChild(btn);
});
function drawWeights() {
  [...gb.children].forEach((btn, i) =>
    btn.className = i === gen ? 'on' : '');
  const w = DATA.weights_by_gen[gen];
  const max = Math.max(...DATA.weights_by_gen.flat().map(Math.abs), 0.001);
  document.getElementById('weights').innerHTML =
    DATA.feature_names.map((name, i) => {
      const v = w[i], pct = Math.abs(v) / max * 50;
      const left = v >= 0 ? 50 : 50 - pct;
      const color = v >= 0 ? '#ff96c8' : '#7ab8ff';
      return '<div class="bar-row"><span>' + name + '</span>' +
        '<div class="bar-track"><div class="bar" style="left:' +
        left + '%;width:' + pct + '%;background:' + color +
        '"></div></div><span>' + v.toFixed(3) + '</span></div>';
    }).join('');
}
const labels = {aprendiz_vs_aleatorio: 'Aprendiz vs aleatorio',
  aprendiz_vs_revuelto: 'Aprendiz vs revuelto (mismos bytes)',
  aprendiz_vs_base: 'Aprendiz vs base clasica dada',
  gen0_vs_aleatorio: 'Gen0 (cero) vs aleatorio',
  constante_vs_aleatorio: 'Constante vs aleatorio'};
document.getElementById('sealed').innerHTML =
  '<table><tr><th>Cruce</th><th>Victorias</th><th>%</th></tr>' +
  Object.entries(DATA.sealed).map(([k, v]) =>
    '<tr><td>' + labels[k] + '</td><td>' + v.wins + '/' + v.games +
    '</td><td>' + v.score_pct.toFixed(1) + '</td></tr>').join('') +
  '</table><p>Veredicto de puerta: <b>' + DATA.verdict +
  '</b> · I=' + DATA.I.toFixed(1) + ' en 16 bytes</p>';
drawBoard(); drawWeights();
</script>
</body>
</html>
"""

html = html.replace("__DATA__", json.dumps(data, ensure_ascii=False,
                                            sort_keys=True))
out = os.path.join(here, "pagina.html")
with open(out, "w", encoding="utf-8") as f:
    f.write(html)
os.makedirs(os.path.join(here, "parche"), exist_ok=True)
with open(os.path.join(here, "parche", "pagina-go-selfplay.html"),
          "w", encoding="utf-8") as f:
    f.write(html)
with open(os.path.join(here, "parche", "README.md"), "w",
          encoding="utf-8") as f:
    f.write(
        "# Parche pagina Go self-play para la web-libro\n\n"
        "Sin aplicar al repo: entra con el parche web-libro al "
        "cierre de la ronda 187. `pagina-go-selfplay.html` es "
        "autonoma (sin recursos externos), generada desde "
        "`results.json` del lateral go-selfplay 2026-12-31 por "
        "`build_page.py`; regenerar y verificar con "
        "`verify_page.py` antes de publicar. Enlazar desde el "
        "indice del libro como ejemplo dinamico: Go jugando "
        "consigo mismo, pesos por generacion.\n")
print(f"pagina.html {len(html)} bytes, tableros={len(boards)}")
