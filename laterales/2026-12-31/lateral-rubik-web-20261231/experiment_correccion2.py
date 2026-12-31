"""Correccion: pesos heuristicos por posicion (25) aprendidos por
generaciones de exploracion BFS propia en el modelo aprendido.
Beam y sellado identicos al principal."""
import json, os, random, time
from collections import deque

t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(here, "experiment.py")).read().split("# Sellado declarado")[0]
     .replace('t0 = time.time()', '').replace(
         'here = os.path.dirname(os.path.abspath(__file__))', ''))

# Vida: 900 giros propios -> permutaciones (ultimo positivo)
rng = random.Random(1000)
transitions, state = [], solved
for _ in range(900):
    g = rng.choice(MOVE_NAMES)
    nxt = apply(state, TRUE_MOVES[g])
    transitions.append((state, g, nxt)); state = nxt
    if rng.random() < 0.05: state = solved
perms, unique = learn_perms(transitions)
moves = move_perms(perms)
print("unique", unique, "perms_exact", perms == TRUE)

# Exploracion propia BFS en su modelo: distancia exacta por estado
dist = {solved: 0}
frontier = deque([(solved, None, 0)])
while frontier:
    st, last, d = frontier.popleft()
    if d == 6: continue
    for g in MOVE_NAMES:
        if g[0] == last: continue
        ns = apply(st, moves[g])
        if ns not in dist:
            dist[ns] = d + 1
            frontier.append((ns, g[0], d + 1))
print("bfs_states", len(dist))

def train_weights(max_depth):
    """Ridge 25 pesos: sesgo + pegatina correcta por posicion.
    Objetivo: -distancia exacta de su propia exploracion."""
    n = 25
    A = [[0.0]*n for _ in range(n)]; b = [0.0]*n
    count = 0
    for st, d in dist.items():
        if d > max_depth: continue
        count += 1
        idx = [0] + [i+1 for i in range(24) if st[i] == solved[i]]
        y = -float(d)
        for i in idx:
            b[i] += y
            Ai = A[i]
            for j in idx: Ai[j] += 1.0
    for i in range(n): A[i][i] += 1e-3
    # eliminacion gaussiana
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
    return w, count

def score(state, w):
    return w[0] + sum(w[i+1] for i in range(24) if state[i] == solved[i])

def plan2(state, perms_, w, budget=20000, max_depth=12):
    """Best-first A*: f = profundidad - valor(pesos), en el modelo."""
    import heapq
    if state == solved: return [], 0
    mv = move_perms(perms_)
    heap = [(0 - score(state, w), 0, 0, state, None, None)]
    parent = {state: (None, None)}
    best_g = {state: 0}
    nodes = 0; counter = 0
    while heap and nodes < budget:
        f, g, _, st, last, _ = heapq.heappop(heap)
        if g > best_g.get(st, 99): continue
        nodes += 1
        if st == solved:
            seq = []
            while parent[st][0] is not None:
                seq.append(parent[st][1]); st = parent[st][0]
            return seq[::-1], nodes
        if g == max_depth: continue
        for mv_name in MOVE_NAMES:
            if mv_name[0] == last: continue
            ns = apply(st, mv[mv_name])
            ng = g + 1
            if ng < best_g.get(ns, 99):
                best_g[ns] = ng
                parent[ns] = (st, mv_name)
                counter += 1
                heapq.heappush(heap, (ng - score(ns, w), ng, counter, ns, mv_name[0], None))
    return None, nodes

sealed = []
for i in range(40):
    st, seq = scramble(random.Random(9000 + i))
    sealed.append({"state": st, "scramble": seq})

def evaluate(perms_, w):
    ok_n, nodes_tot, traces = 0, 0, []
    for item in sealed:
        seq, nodes = plan2(item["state"], perms_, w)
        nodes_tot += nodes
        ok = seq is not None and execute(item["state"], seq) == solved
        ok_n += ok
        traces.append({"ok": bool(ok), "plan": seq, "nodes": nodes})
    return ok_n, nodes_tot, traces

curve = []
w0 = [0.0]*25
n0, nodes0, _ = evaluate(perms, w0)
curve.append({"gen": 0, "bfs_depth": 0, "train_states": 0,
              "sealed_solved": n0, "sealed_pct": 100*n0/40,
              "nodes_total": nodes0, "weights": [0.0]*25})
print(curve[-1])
w = w0
for gen, depth in enumerate([3, 4, 5, 6], start=1):
    w, count = train_weights(depth)
    n_ok, nodes, traces = evaluate(perms, w)
    curve.append({"gen": gen, "bfs_depth": depth, "train_states": count,
                  "sealed_solved": n_ok, "sealed_pct": 100*n_ok/40,
                  "nodes_total": nodes,
                  "weights": [round(x, 4) for x in w]})
    print({k: v for k, v in curve[-1].items() if k != "weights"})

final_n, final_nodes, traces = evaluate(perms, w)
final_n2, final_nodes2, _ = evaluate(perms, w)
srng = random.Random(777)
shuf_perms = {}
for m in "URF":
    p = perms[m][:]; srng.shuffle(p); shuf_perms[m] = p
shuf_w = w[:]; srng.shuffle(shuf_w)
shuf_n, shuf_nodes, _ = evaluate(shuf_perms, shuf_w)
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

BYTES = 72 + 50
final_pct, shuf_pct, gen0_pct = 100*final_n/40, 100*shuf_n/40, curve[0]["sealed_pct"]
weights_change = len({tuple(c["weights"]) for c in curve}) == len(curve)
gate = {"1_final>=90": final_pct >= 90,
        "2_revuelto<=10": shuf_pct <= 10,
        "3_mejora>=30": final_pct >= gen0_pct + 30 and weights_change,
        "4_determinismo": (final_n, final_nodes) == (final_n2, final_nodes2)}
verdict = ("POSITIVO" if all(gate.values())
           else "PARCIAL" if gate["1_final>=90"] and gate["3_mejora>=30"]
           else "NEGATIVO")
principal = json.load(open(os.path.join(here, "results-correccion.json")))
results = {
    "correccion1_verdict": principal["verdict"],
    "correccion1_final_pct": principal["final_pct"],
    "unique_positions": unique, "perms_exact": perms == TRUE,
    "bfs_states_depth6": len(dist), "curve": curve,
    "gen0_pct": gen0_pct, "final_solved": final_n,
    "final_pct": final_pct, "final_nodes_total": final_nodes,
    "nodes_per_solved": final_nodes / max(final_n, 1),
    "revuelto_solved": shuf_n, "revuelto_pct": shuf_pct,
    "constante_solved": const_n, "bytes": BYTES,
    "I": (final_pct - shuf_pct) / BYTES * 1000,
    "gate": gate, "verdict": verdict, "example": example,
    "cpu_seconds": round(time.time() - t0, 2),
}
with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in results.items()
                  if k not in ("curve", "example")}, indent=2))
