"""Sudoku dinamico web paso a paso: genera 20 puzles sellados
9x9 de solucion unica (semillas nuevas), ejecuta el nucleo JS
de la pagina en node (dinamico + control revuelto), verifica
con oraculo Python independiente (solucion exacta, por que de
cada paso de deduccion, determinismo), construye la pagina
autocontenida del parche y escribe results.json.
Puerta declarada en PLAN.md, validada por MCP antes de medir.
No toca el repo: todo en este scratch."""
import hashlib, json, os, random, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "parche/docs/libro/sudoku-core.js")
PAGE = os.path.join(HERE, "parche/docs/libro/sudoku-dinamico.html")


def full_solution(rng):
    base = 3
    rows = [g * base + r for g in rng.sample(range(base), base)
            for r in rng.sample(range(base), base)]
    cols = [g * base + c for g in rng.sample(range(base), base)
            for c in rng.sample(range(base), base)]
    nums = rng.sample(range(1, 10), 9)
    grid = [[nums[(base * (r % base) + r // base + c) % 9]
             for c in cols] for r in rows]
    if rng.random() < 0.5:
        grid = [list(row) for row in zip(*grid)]
    return grid


def count_solutions(board, cap=2):
    b = [row[:] for row in board]
    count = [0]

    def cand(r, c):
        used = set(b[r]) | {b[i][c] for i in range(9)} | {
            b[rr][cc] for rr in range(r // 3 * 3, r // 3 * 3 + 3)
            for cc in range(c // 3 * 3, c // 3 * 3 + 3)}
        return [d for d in range(1, 10) if d not in used]

    def rec():
        if count[0] >= cap:
            return
        best = None
        for r in range(9):
            for c in range(9):
                if b[r][c]:
                    continue
                cd = cand(r, c)
                if not cd:
                    return
                if best is None or len(cd) < len(best[2]):
                    best = (r, c, cd)
        if best is None:
            count[0] += 1
            return
        r, c, cd = best
        for d in cd:
            b[r][c] = d
            rec()
            b[r][c] = 0
    rec()
    return count[0]


def make_puzzle(seed):
    rng = random.Random(seed)
    sol = full_solution(rng)
    puzzle = [row[:] for row in sol]
    target = rng.randint(30, 36)
    cells = [(r, c) for r in range(9) for c in range(9)]
    rng.shuffle(cells)
    clues = 81
    for r, c in cells:
        if clues <= target:
            break
        saved, puzzle[r][c] = puzzle[r][c], 0
        if count_solutions(puzzle) != 1:
            puzzle[r][c] = saved
        else:
            clues -= 1
    return puzzle, sol, clues


def peers(r, c):
    out, seen = [], set()
    for i in range(9):
        for rr, cc, via in [(r, i, "fila"), (i, c, "columna")]:
            if (rr, cc) != (r, c) and (rr, cc) not in seen:
                seen.add((rr, cc)); out.append([rr, cc, via])
    for rr in range(r // 3 * 3, r // 3 * 3 + 3):
        for cc in range(c // 3 * 3, c // 3 * 3 + 3):
            if (rr, cc) != (r, c) and (rr, cc) not in seen:
                seen.add((rr, cc)); out.append([rr, cc, "caja"])
    return out


def verify_trace(puzzle, sol, trace):
    """Oraculo: replay paso a paso. Devuelve dict de chequeos."""
    board = [row[:] for row in puzzle]
    deduce = deduce_ok = search_steps = 0
    for st in trace["steps"]:
        r, c, d = st["r"], st["c"], st["d"]
        if board[r][c] != 0 or sol[r][c] != d:
            return {"exact": False, "why": "paso invalido"}
        used = {}
        for rr, cc, via in peers(r, c):
            if board[rr][cc]:
                used[board[rr][cc]] = (rr, cc, via)
        cand = [x for x in range(1, 10) if x not in used]
        if st["kind"] == "deduce":
            deduce += 1
            ok = cand == [d] and st["why"] is not None
            if ok:
                for x in range(1, 10):
                    if x == d:
                        continue
                    cite = st["why"].get(str(x))
                    if (not cite or board[cite[0]][cite[1]] != x
                            or (cite[0], cite[1], cite[2])
                            != used.get(x)):
                        ok = False
                        break
            deduce_ok += bool(ok)
        else:
            search_steps += 1
            if d not in cand:
                return {"exact": False, "why": "busqueda ilegal"}
        board[r][c] = d
    return {"exact": board == sol, "deduce": deduce,
            "deduce_ok": deduce_ok, "search": search_steps}


def build_page(puzzles):
    core = open(CORE, encoding="utf-8").read()
    html = PAGE_TEMPLATE.replace("/*__CORE__*/", core).replace(
        "/*__PUZZLES__*/", json.dumps(puzzles))
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(html)
    return html


PAGE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sudoku dinamico paso a paso — Libro WSP-Lang</title>
<style>
 body{font-family:system-ui,sans-serif;margin:2rem auto;max-width:44rem;
      padding:0 1rem;line-height:1.5;color:#1a1a2e;background:#faf7fb}
 h1{color:#8e2a5c} table{border-collapse:collapse;margin:1rem 0}
 td{width:2.4rem;height:2.4rem;text-align:center;font-size:1.3rem;
    border:1px solid #b9a8c9;background:#fff}
 td.pista{font-weight:700;background:#f3e8f5}
 td.actual{background:#ffd9ec;outline:3px solid #e754a8}
 td.citado{background:#e3f2fd}
 .grueso-r{border-right:3px solid #8e2a5c}
 .grueso-b{border-bottom:3px solid #8e2a5c}
 button{font-size:1rem;padding:.45rem 1rem;margin:.2rem;cursor:pointer;
        border-radius:.5rem;border:1px solid #8e2a5c;background:#fff}
 button:hover{background:#f3e8f5}
 #porque{min-height:3.5rem;background:#fff;border:1px solid #b9a8c9;
         border-radius:.5rem;padding:.8rem 1rem}
</style>
</head>
<body>
<h1>Sudoku dinamico, paso a paso</h1>
<p>El modelo deduce cada digito con su regla de pares
(fila, columna y caja: 8 bytes heredados) y dice el por que:
que celda descarta cada digito imposible. Cuando ninguna
celda tiene un solo candidato, la busqueda MRV —arnes
declarado, no pesos— prueba y sigue deduciendo.</p>
<label>Puzle sellado:
 <select id="puzle"></select></label>
<table id="tablero" aria-label="Tablero sudoku"></table>
<div>
 <button id="reproducir">▶ Reproducir</button>
 <button id="pausa">⏸ Pausa</button>
 <button id="paso">Paso a paso →</button>
 <button id="reiniciar">↺ Reiniciar</button>
 <label>Velocidad <input id="velocidad" type="range"
   min="1" max="10" value="4"></label>
</div>
<p id="estado"></p>
<div id="porque">Pulsa Reproducir o Paso a paso.</div>
<script>
/*__CORE__*/
</script>
<script>
var PUZZLES = /*__PUZZLES__*/;
var sel = document.getElementById("puzle");
PUZZLES.forEach(function (_, i) {
  var o = document.createElement("option");
  o.value = i; o.textContent = "Sellado " + (i + 1);
  sel.appendChild(o);
});
var puzzle, traza, indice, timer = null;

function pintar(actual, citados) {
  var t = document.getElementById("tablero");
  t.innerHTML = "";
  var board = puzzle.map(function (row) { return row.slice(); });
  for (var i = 0; i < indice; i++)
    board[traza.steps[i].r][traza.steps[i].c] = traza.steps[i].d;
  for (var r = 0; r < 9; r++) {
    var tr = document.createElement("tr");
    for (var c = 0; c < 9; c++) {
      var td = document.createElement("td");
      td.textContent = board[r][c] || "";
      if (puzzle[r][c]) td.className = "pista";
      if (c === 2 || c === 5) td.className += " grueso-r";
      if (r === 2 || r === 5) td.className += " grueso-b";
      if (actual && actual.r === r && actual.c === c)
        td.className += " actual";
      if (citados && citados[r * 9 + c]) td.className += " citado";
      tr.appendChild(td);
    }
    t.appendChild(tr);
  }
  document.getElementById("estado").textContent =
    "Paso " + indice + " de " + traza.steps.length;
}

function explicar(st) {
  var el = document.getElementById("porque");
  if (!st) { el.textContent = "Resuelto: " +
    traza.steps.length + " pasos."; return {}; }
  var donde = "fila " + (st.r + 1) + ", columna " + (st.c + 1);
  if (st.kind === "busqueda") {
    el.textContent = "Busqueda (arnes MRV): pruebo el " + st.d +
      " en " + donde + " y sigo deduciendo.";
    return {};
  }
  var citados = {}, partes = [];
  for (var x = 1; x <= 9; x++) {
    if (x === st.d) continue;
    var cite = st.why[x];
    citados[cite[0] * 9 + cite[1]] = true;
    partes.push("el " + x + " esta en su " + cite[2] +
      " (fila " + (cite[0] + 1) + ", columna " + (cite[1] + 1) + ")");
  }
  el.textContent = "En " + donde + " solo puede ir el " + st.d +
    ": " + partes.join("; ") + ".";
  return citados;
}

function avanzar() {
  if (indice >= traza.steps.length) { parar(); explicar(null);
    pintar(null, {}); return; }
  var st = traza.steps[indice];
  indice++;
  pintar(st, explicar(st));
}
function parar() { if (timer) { clearInterval(timer); timer = null; } }
function cargar() {
  parar();
  puzzle = PUZZLES[Number(sel.value)];
  traza = SudokuCore.solveTrace(puzzle);
  indice = 0;
  document.getElementById("porque").textContent =
    "Pulsa Reproducir o Paso a paso.";
  pintar(null, {});
}
document.getElementById("reproducir").onclick = function () {
  parar();
  var ms = 1100 - Number(document.getElementById("velocidad").value) * 100;
  timer = setInterval(avanzar, ms);
};
document.getElementById("pausa").onclick = parar;
document.getElementById("paso").onclick = function () { parar(); avanzar(); };
document.getElementById("reiniciar").onclick = cargar;
sel.onchange = cargar;
cargar();
</script>
</body>
</html>
"""


def main():
    t0 = time.time()
    puzzles, sols, clues = [], [], []
    for i in range(20):
        p, s, cl = make_puzzle(2026123100 + i)
        assert count_solutions(p) == 1
        puzzles.append(p); sols.append(s); clues.append(cl)
    # Control revuelto: cada celda recibe los pares de otra
    rng = random.Random(2026123199)
    order = list(range(81)); rng.shuffle(order)
    peer_map = [peers(order[i] // 9, order[i] % 9) for i in range(81)]
    inp = {"puzzles": puzzles, "peerMapRevuelto": peer_map}
    with open(os.path.join(HERE, "node_input.json"), "w") as f:
        json.dump(inp, f)
    runner = """
const core = require(process.argv[2]);
const inp = require(process.argv[3]);
function run(peerMap) {
  return inp.puzzles.map(p => core.solveTrace(p, peerMap || undefined));
}
const out = { dinamico: run(null), revuelto: run(inp.peerMapRevuelto),
              dinamico2: run(null) };
console.log(JSON.stringify(out));
"""
    with open(os.path.join(HERE, "node_runner.js"), "w") as f:
        f.write(runner)
    raw = subprocess.run(
        ["node", os.path.join(HERE, "node_runner.js"), CORE,
         os.path.join(HERE, "node_input.json")],
        capture_output=True, text=True, timeout=120)
    assert raw.returncode == 0, raw.stderr
    node = json.loads(raw.stdout)

    checks = [verify_trace(puzzles[i], sols[i], node["dinamico"][i])
              for i in range(20)]
    exact = sum(ch["exact"] for ch in checks)
    deduce = sum(ch.get("deduce", 0) for ch in checks)
    deduce_ok = sum(ch.get("deduce_ok", 0) for ch in checks)
    search = sum(ch.get("search", 0) for ch in checks)
    rev_exact = sum(
        1 for i in range(20)
        if node["revuelto"][i]["ok"]
        and node["revuelto"][i]["solution"] == sols[i])
    const_exact = sum(
        1 for i in range(20)
        if [[puzzles[i][r][c] or 1 for c in range(9)]
            for r in range(9)] == sols[i])
    determinism = node["dinamico"] == node["dinamico2"]

    html = build_page(puzzles)
    core_src = open(CORE, encoding="utf-8").read()
    core_hash = hashlib.sha256(core_src.encode()).hexdigest()
    page_checks = {
        "sin_red": ("http://" not in html and "https://" not in html
                    and "src=" not in html),
        "controles": all(x in html for x in
                         ["reproducir", "pausa", "paso", "reiniciar",
                          "velocidad"]),
        "core_inline_identico": core_src in html,
        "core_sha256": core_hash,
        "bytes_html": len(html.encode()),
    }
    why_pct = 100.0 * deduce_ok / deduce if deduce else 0.0
    gate = {
        "1_sellado_19_20": exact >= 19,
        "2_porque_95": why_pct >= 95.0,
        "3_controles": rev_exact <= 2 and const_exact == 0
                       and determinism,
        "4_pagina": all(page_checks[k] for k in
                        ["sin_red", "controles",
                         "core_inline_identico"]),
    }
    verdict = ("POSITIVO" if all(gate.values()) else
               "PARCIAL" if gate["1_sellado_19_20"]
               and gate["3_controles"] else "NEGATIVO")
    results = {
        "verdict": verdict, "gate": gate,
        "sellado_exactos": exact, "de": 20,
        "pistas": clues,
        "pasos_deduce": deduce, "pasos_deduce_ok": deduce_ok,
        "porque_pct": round(why_pct, 2),
        "pasos_busqueda": search,
        "revuelto_exactos": rev_exact,
        "constante_exactos": const_exact,
        "determinismo_identico": determinism,
        "bytes_que_viajan": 8,
        "I": round((100.0 * exact / 20
                    - 100.0 * rev_exact / 20) / 8 * 1000, 1),
        "pagina": page_checks,
        "cpu_seconds": round(time.time() - t0, 3),
        "ejemplo_traza_0": node["dinamico"][0]["steps"][:3],
    }
    with open(os.path.join(HERE, "results.json"), "w",
              encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(HERE, "puzzles.json"), "w") as f:
        json.dump({"puzzles": puzzles, "solutions": sols}, f)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
