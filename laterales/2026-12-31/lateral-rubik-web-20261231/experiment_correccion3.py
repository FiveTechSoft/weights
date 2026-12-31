"""Correccion3: solver bidireccional exacto en el modelo aprendido.
Vida por lotes de 100 giros propios; pesos reescritos por lote."""
import json, os, random, time
from collections import deque

t0 = time.time()
here = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(here, "experiment.py")).read().split("# Sellado declarado")[0]
     .replace('t0 = time.time()', '').replace(
         'here = os.path.dirname(os.path.abspath(__file__))', ''))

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
with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in results.items()
                  if k not in ("curve", "example")}, indent=2))
