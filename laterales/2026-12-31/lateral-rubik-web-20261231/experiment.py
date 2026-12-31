"""Rubik 2x2 web dinamica: aprende permutaciones + heuristica de sus
propios giros, reescribe pesos por lote, resuelve mezclas selladas
planificando en su modelo y ejecutando en el mundo. Sin maestro."""
import json, os, random, time
from collections import Counter

t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__))

# --- Oraculo del mundo (el aprendiz no ve esto) ---
cubies = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
positions = []
for c in cubies:
    for axis in range(3):
        n = [0, 0, 0]; n[axis] = c[axis]
        positions.append((c, tuple(n)))
COLOR = {(1,0,0):0, (-1,0,0):1, (0,1,0):2, (0,-1,0):3, (0,0,1):4, (0,0,-1):5}
solved = tuple(COLOR[n] for _, n in positions)
pos_index = {p: i for i, p in enumerate(positions)}

def rot(v, axis):
    x, y, z = v
    if axis == 0: return (x, z, -y)
    if axis == 1: return (-z, y, x)
    return (y, -x, z)

def true_perm(axis):
    perm = list(range(24))
    for i, (c, n) in enumerate(positions):
        if c[axis] == 1:
            perm[pos_index[(rot(c, axis), rot(n, axis))]] = i
    return perm

TRUE = {m: true_perm(a) for m, a in zip("URF", range(3))}

def invert(p):
    inv = [0]*24
    for d, s in enumerate(p): inv[s] = d
    return inv

def compose(p, q):  # aplicar p y luego q: perm[dest]=origen
    return [p[q[d]] for d in range(24)]

def move_perms(perms):
    out = {}
    for m in "URF":
        out[m] = perms[m]
        out[m + "'"] = invert(perms[m])
        out[m + "2"] = compose(perms[m], perms[m])
    return out

TRUE_MOVES = move_perms(TRUE)
MOVE_NAMES = list(TRUE_MOVES)

def apply(state, perm):
    return tuple(state[perm[d]] for d in range(24))

# --- Rasgos para la heuristica (forma dada, pesos descubiertos) ---
FACES = {}
for i, (c, n) in enumerate(positions):
    FACES.setdefault(n, []).append(i)
CORNERS = {}
for i, (c, n) in enumerate(positions):
    CORNERS.setdefault(c, []).append(i)

def features(state):
    correct = sum(a == b for a, b in zip(state, solved)) / 24
    uniform = sum(len({state[i] for i in idx}) == 1
                  for idx in FACES.values()) / 6
    corners = sum(all(state[i] == solved[i] for i in idx)
                  for idx in CORNERS.values()) / 8
    majority = sum(Counter(state[i] for i in idx).most_common(1)[0][1]
                   for idx in FACES.values()) / 24
    pairs = 0
    for idx in FACES.values():
        pairs += sum(state[idx[a]] == state[idx[b]]
                     for a in range(4) for b in range(a+1, 4))
    return [1.0, correct, uniform, corners, majority, pairs / 36]

# --- Aprendiz ---
def learn_perms(transitions):
    learned, unique = {}, 0
    for m in "URF":
        tr = [(s, s2) for s, g, s2 in transitions if g == m]
        perm = []
        for d in range(24):
            cand = [s for s in range(24)
                    if all(s2[d] == s1[s] for s1, s2 in tr)]
            if len(cand) == 1: unique += 1
            perm.append(cand[0] if cand else d)
        learned[m] = perm
    return learned, unique

def ridge(X, y, lam=1e-3):
    n = len(X[0])
    A = [[sum(X[k][i]*X[k][j] for k in range(len(X))) + (lam if i == j else 0)
          for j in range(n)] for i in range(n)]
    b = [sum(X[k][i]*y[k] for k in range(len(X))) for i in range(n)]
    for i in range(n):  # eliminacion gaussiana
        piv = max(range(i, n), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
        for r in range(i+1, n):
            f = A[r][i] / A[i][i]
            for c in range(i, n): A[r][c] -= f * A[i][c]
            b[r] -= f * b[i]
    w = [0.0]*n
    for i in range(n-1, -1, -1):
        w[i] = (b[i] - sum(A[i][j]*w[j] for j in range(i+1, n))) / A[i][i]
    return w

def learn_heuristic(perms, rng, walks=300):
    """Caminos propios desde resuelto en su modelo: estado tras k giros
    tiene vuelta conocida de k pasos; regresion a -k."""
    moves = move_perms(perms)
    X, y = [], []
    for _ in range(walks):
        state, last = solved, None
        depth = rng.randint(1, 8)
        for k in range(1, depth+1):
            opts = [m for m in MOVE_NAMES if m[0] != last]
            g = rng.choice(opts); last = g[0]
            state = apply(state, moves[g])
            X.append(features(state)); y.append(-float(k))
    X.append(features(solved)); y.append(0.0)
    return ridge(X, y)

def plan(state, perms, w, beam=32, max_depth=10):
    """Beam guiado por heuristica en el modelo aprendido.
    Devuelve (secuencia o None, nodos expandidos)."""
    if state == solved: return [], 0
    moves = move_perms(perms)
    frontier = [(state, [], None)]
    seen = {state}
    nodes = 0
    for _ in range(max_depth):
        cand = []
        for st, seq, last in frontier:
            for g in MOVE_NAMES:
                if g[0] == last: continue
                ns = apply(st, moves[g]); nodes += 1
                if ns == solved: return seq + [g], nodes
                if ns in seen: continue
                seen.add(ns)
                score = sum(wi*fi for wi, fi in zip(w, features(ns)))
                cand.append((score, ns, seq + [g], g[0]))
        if not cand: break
        cand.sort(key=lambda t: -t[0])
        frontier = [(ns, seq, last) for _, ns, seq, last in cand[:beam]]
    return None, nodes

def execute(state, seq):
    for g in seq:
        state = apply(state, TRUE_MOVES[g])
    return state

def scramble(rng, depth=8):
    state, last, seq = solved, None, []
    for _ in range(depth):
        opts = [m for m in MOVE_NAMES if m[0] != last]
        g = rng.choice(opts); last = g[0]; seq.append(g)
        state = apply(state, TRUE_MOVES[g])
    return state, seq

# Sellado declarado: 40 mezclas, semillas 9000..
sealed = []
for i in range(40):
    st, seq = scramble(random.Random(9000 + i))
    sealed.append({"state": st, "scramble": seq})

def evaluate(perms, w):
    solved_n, nodes_tot, traces = 0, 0, []
    for item in sealed:
        seq, nodes = plan(item["state"], perms, w)
        nodes_tot += nodes
        ok = seq is not None and execute(item["state"], seq) == solved
        solved_n += ok
        traces.append({"ok": bool(ok), "plan": seq, "nodes": nodes})
    return solved_n, nodes_tot, traces

# Vida por lotes: pesos reescritos tras cada lote de 100 giros propios
rng = random.Random(1000)
transitions, state = [], solved
curve, snapshots = [], []
early = None
for batch in range(1, 10):
    for _ in range(100):
        g = rng.choice(MOVE_NAMES)
        nxt = apply(state, TRUE_MOVES[g])
        transitions.append((state, g, nxt))
        state = nxt
        if rng.random() < 0.05: state = solved
    perms, unique = learn_perms(transitions)
    w = learn_heuristic(perms, random.Random(2000 + batch))
    n_ok, nodes, _ = evaluate(perms, w)
    curve.append({"batch": batch, "transitions": len(transitions),
                  "unique_positions": unique, "sealed_solved": n_ok,
                  "sealed_pct": 100*n_ok/40, "nodes_total": nodes,
                  "weights": [round(x, 4) for x in w]})
    snapshots.append((perms, w))
    if batch == 1: early = curve[-1]
    print(curve[-1])

perms, w = snapshots[-1]
final_n, final_nodes, traces = evaluate(perms, w)
# Determinismo: repetir sellado final
final_n2, final_nodes2, _ = evaluate(perms, w)
# Control revuelto: mismos bytes barajados
srng = random.Random(777)
shuf_perms = {}
for m in "URF":
    p = perms[m][:]; srng.shuffle(p); shuf_perms[m] = p
shuf_w = w[:]; srng.shuffle(shuf_w)
shuf_n, shuf_nodes, _ = evaluate(shuf_perms, shuf_w)
# Constante: no mover
const_n = sum(item["state"] == solved for item in sealed)

# Traza de ejemplo para la pagina: primera mezcla sellada resuelta
example = None
for item, tr in zip(sealed, traces):
    if tr["ok"]:
        states, st = [list(item["state"])], item["state"]
        for g in tr["plan"]:
            st = apply(st, TRUE_MOVES[g]); states.append(list(st))
        example = {"scramble": item["scramble"], "plan": tr["plan"],
                   "states": states, "nodes": tr["nodes"]}
        break

BYTES = 72 + 12
final_pct, shuf_pct = 100*final_n/40, 100*shuf_n/40
gate = {
    "1_final>=90": final_pct >= 90,
    "2_revuelto<=10": shuf_pct <= 10,
    "3_mejora>=30": final_pct >= early["sealed_pct"] + 30,
    "4_determinismo": (final_n, final_nodes) == (final_n2, final_nodes2),
}
verdict = ("POSITIVO" if all(gate.values())
           else "PARCIAL" if gate["1_final>=90"] and gate["3_mejora>=30"]
           else "NEGATIVO")
results = {
    "curve": curve, "early_pct": early["sealed_pct"],
    "final_solved": final_n, "final_pct": final_pct,
    "final_nodes_total": final_nodes,
    "nodes_per_solved": final_nodes / max(final_n, 1),
    "revuelto_solved": shuf_n, "revuelto_pct": shuf_pct,
    "constante_solved": const_n, "bytes": BYTES,
    "I": (final_pct - shuf_pct) / BYTES * 1000,
    "gate": gate, "verdict": verdict, "example": example,
    "final_weights": [round(x, 4) for x in w],
    "cpu_seconds": round(time.time() - t0, 2),
}
with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in results.items()
                  if k not in ("curve", "example")}, indent=2))
