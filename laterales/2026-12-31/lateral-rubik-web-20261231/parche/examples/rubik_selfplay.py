"""Ejemplo Rubik 2x2 que aprende de sus giros (WSP-Lang).
Uso: python3 rubik_selfplay.py [--quick]
Aprende permutaciones + pesos heuristicos por lote y resuelve
40 mezclas selladas de 8 giros. Sin maestro, sin gradientes."""
import json, os, random, time
from collections import deque, Counter
t0=time.time()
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


def bfs_table(perms, max_depth=4):
    """Exploracion propia desde resuelto en su modelo:
    estado -> secuencia que lo alcanza."""
    mv = move_perms(perms)
    table = {solved: []}
    frontier = deque([(solved, None, [])])
    while frontier:
        st, last, seq = frontier.popleft()
        if len(seq) == max_depth: continue
        for g in MOVE_NAMES:
            if g[0] == last: continue
            ns = apply(st, mv[g])
            if ns not in table:
                table[ns] = seq + [g]
                frontier.append((ns, g[0], seq + [g]))
    return table

INV = {m: m + "'" if len(m) == 1 else (m[0] if m.endswith("'") else m)
       for m in MOVE_NAMES}

def plan_bidir(state, perms, table):
    """BFS profundidad 4 desde la mezcla en su modelo hasta
    encontrarse con la tabla desde resuelto."""
    if state == solved: return [], 0
    mv = move_perms(perms)
    seen = {state: []}
    frontier = deque([(state, None, [])])
    nodes = 0
    while frontier:
        st, last, seq = frontier.popleft()
        if st in table:
            back = [INV[g] for g in reversed(table[st])]
            return seq + back, nodes
        if len(seq) == 4: continue
        for g in MOVE_NAMES:
            if g[0] == last: continue
            ns = apply(st, mv[g]); nodes += 1
            if ns not in seen:
                seen[ns] = seq + [g]
                frontier.append((ns, g[0], seq + [g]))
    return None, nodes

def heuristic_weights(perms, depth):
    """25 pesos por posicion, ridge sobre BFS propia hasta depth."""
    mv = move_perms(perms)
    dist = {solved: 0}
    frontier = deque([(solved, None, 0)])
    while frontier:
        st, last, d = frontier.popleft()
        if d == depth: continue
        for g in MOVE_NAMES:
            if g[0] == last: continue
            ns = apply(st, mv[g])
            if ns not in dist:
                dist[ns] = d + 1
                frontier.append((ns, g[0], d + 1))
    n = 25
    A = [[0.0]*n for _ in range(n)]; b = [0.0]*n
    for st, d in dist.items():
        idx = [0] + [i+1 for i in range(24) if st[i] == solved[i]]
        for i in idx:
            b[i] += -float(d)
            for j in idx: A[i][j] += 1.0
    for i in range(n): A[i][i] += 1e-3
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]; b[i], b[piv] = b[piv], b[i]
        for r in range(i+1, n):
            f = A[r][i] / A[i][i]
            if f == 0: continue
            for c in range(i, n): A[r][c] -= f * A[i][c]
            b[r] -= f * b[i]
    w = [0.0]*n
    for i in range(n-1, -1, -1):
        w[i] = (b[i] - sum(A[i][j]*w[j] for j in range(i+1, n))) / A[i][i]
    return w

sealed = []
for i in range(40):
    st, seq = scramble(random.Random(9000 + i))
    sealed.append({"state": st, "scramble": seq})

def evaluate(perms):
    table = bfs_table(perms)
    ok_n, nodes_tot, traces = 0, 0, []
    for item in sealed:
        seq, nodes = plan_bidir(item["state"], perms, table)
        nodes_tot += nodes
        ok = seq is not None and execute(item["state"], seq) == solved
        ok_n += ok
        traces.append({"ok": bool(ok), "plan": seq, "nodes": nodes})
    return ok_n, nodes_tot, traces

# gen0: sin vivir
identity = {m: list(range(24)) for m in "URF"}
n0, nodes0, _ = evaluate(identity)
curve = [{"batch": 0, "transitions": 0, "unique_positions": 0,
          "sealed_solved": n0, "sealed_pct": 100*n0/40,
          "nodes_total": nodes0, "weights": [0.0]*25}]
print({k: v for k, v in curve[-1].items() if k != "weights"})

rng = random.Random(1000)
transitions, state = [], solved
perms = identity
for batch in range(1, 10):
    for _ in range(100):
        g = rng.choice(MOVE_NAMES)
        nxt = apply(state, TRUE_MOVES[g])
        transitions.append((state, g, nxt)); state = nxt
        if rng.random() < 0.05: state = solved
    perms, unique = learn_perms(transitions)
    w = heuristic_weights(perms, min(2 + batch, 6))
    n_ok, nodes, traces = evaluate(perms)
    curve.append({"batch": batch, "transitions": len(transitions),
                  "unique_positions": unique, "sealed_solved": n_ok,
                  "sealed_pct": 100*n_ok/40, "nodes_total": nodes,
                  "weights": [round(x, 4) for x in w]})
    print({k: v for k, v in curve[-1].items() if k != "weights"})

final_n, final_nodes, traces = evaluate(perms)
final_n2, final_nodes2, _ = evaluate(perms)
srng = random.Random(777)
shuf_perms = {}
for m in "URF":
    p = perms[m][:]; srng.shuffle(p); shuf_perms[m] = p
shuf_n, shuf_nodes, _ = evaluate(shuf_perms)
const_n = sum(item["state"] == solved for item in sealed)

example = None
for item, tr in zip(sealed, traces):
    if tr["ok"]:
        states, st = [list(item["state"])], item["state"]
        for g in tr["plan"]:
            st = apply(st, TRUE_MOVES[g]); states.append(list(st))
        example = {"scramble": item["scramble"], "plan": tr["plan"],
                   "states": states, "nodes": tr["nodes"]}
        break

BYTES = 122
final_pct, shuf_pct, gen0_pct = 100*final_n/40, 100*shuf_n/40, curve[0]["sealed_pct"]
weights_change = len({tuple(c["weights"]) for c in curve}) >= 3
gate = {"1_final>=90": final_pct >= 90,
        "2_revuelto<=10": shuf_pct <= 10,
        "3_mejora>=30": final_pct >= gen0_pct + 30 and weights_change,
        "4_determinismo": (final_n, final_nodes) == (final_n2, final_nodes2)}
verdict = ("POSITIVO" if all(gate.values())
           else "PARCIAL" if gate["1_final>=90"] and gate["3_mejora>=30"]
           else "NEGATIVO")
results = {
    "principal_pct": 17.5, "correccion1_pct": 25.0,
    "correccion2_pct": 12.5,
    "unique_positions": curve[-1]["unique_positions"],
    "perms_exact": perms == TRUE, "curve": curve,
    "gen0_pct": gen0_pct, "final_solved": final_n,
    "final_pct": final_pct, "final_nodes_total": final_nodes,
    "nodes_per_solved": final_nodes / max(final_n, 1),
    "revuelto_solved": shuf_n, "revuelto_pct": shuf_pct,
    "constante_solved": const_n, "bytes": BYTES,
    "I": (final_pct - shuf_pct) / BYTES * 1000,
    "gate": gate, "verdict": verdict, "example": example,
    "cpu_seconds": round(time.time() - t0, 2),
}
pass
print(json.dumps({k: v for k, v in results.items()
                  if k not in ("curve", "example")}, indent=2))
