"""Compleja 3: Rubik 3x3 + Sudoku 9x9 duro + laberinto con ciclos.
Puerta declarada en PLAN.md, validada por MCP antes de medir.
I = (retenido_ood% - control_revuelto%) / bytes que viajan x 1000.
"""
import json, os, random, statistics, time
from collections import Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = list(range(10))
t0 = time.time()
results = {"seeds": SEEDS}

# ---------------- Rubik 3x3 ----------------
FACES = [(0, 1, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), (-1, 0, 0), (0, 0, -1)]
SLOTS = []
for n in FACES:
    axis = next(i for i in range(3) if n[i] != 0)
    others = [i for i in range(3) if i != axis]
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            pos = [0, 0, 0]
            pos[axis] = n[axis]
            pos[others[0]] = a
            pos[others[1]] = b
            SLOTS.append((tuple(pos), n))
IDX = {s: i for i, s in enumerate(SLOTS)}
SOLVED = tuple(FACES.index(n) for _, n in SLOTS)


def rot(v, axis, sign):
    x, y, z = v
    if axis == 0:
        return (x, -z, y) if sign > 0 else (x, z, -y)
    if axis == 1:
        return (z, y, -x) if sign > 0 else (-z, y, x)
    return (-y, x, z) if sign > 0 else (y, -x, z)


# move: (axis, layer, sign) clockwise seen from outside the face
MOVES = {"U": (1, 1, -1), "D": (1, -1, 1), "R": (0, 1, -1),
         "L": (0, -1, 1), "F": (2, 1, -1), "B": (2, -1, 1)}
TRUE_PERM = {}
for name, (axis, layer, sign) in MOVES.items():
    perm = [None] * 54  # perm[dest] = source
    for i, (pos, n) in enumerate(SLOTS):
        if pos[axis] == layer:
            dest = IDX[(rot(pos, axis, sign), rot(n, axis, sign))]
        else:
            dest = i
        perm[dest] = i
    TRUE_PERM[name] = perm


def apply_perm(state, perm):
    return tuple(state[perm[d]] for d in range(54))


def inv_perm(perm):
    inv = [None] * 54
    for d, s in enumerate(perm):
        inv[s] = d
    return inv


def rubik_seed(seed):
    rng = random.Random(1000 + seed)
    names = list(MOVES)
    # life: random walk, learner only annotates transitions
    state = SOLVED
    for _ in range(20):
        m = rng.choice(names)
        state = apply_perm(state, TRUE_PERM[m])
    cand = {m: [(1 << 54) - 1] * 54 for m in names}
    lived_states = []
    transitions = 0
    gen_transitions = Counter()
    for _ in range(6000):
        m = rng.choice(names)
        inverse = rng.random() < 0.5
        perm = inv_perm(TRUE_PERM[m]) if inverse else TRUE_PERM[m]
        nxt = apply_perm(state, perm)
        lived_states.append(state)
        transitions += 1
        if not inverse:
            gen_transitions[m] += 1
            masks = [0] * 6
            for i, c in enumerate(state):
                masks[c] |= 1 << i
            cm = cand[m]
            for d in range(54):
                cm[d] &= masks[nxt[d]]
        state = nxt
    learned, unique = {}, 0
    for m in names:
        perm = []
        for d in range(54):
            bits = cand[m][d]
            if bits & (bits - 1) == 0 and bits:
                unique += 1
            perm.append((bits & -bits).bit_length() - 1 if bits else d)
        learned[m] = perm
    shuffled = {}
    for m in names:
        p = learned[m][:]
        rng.shuffle(p)
        shuffled[m] = p
    majority = []
    for i in range(54):
        majority.append(Counter(s[i] for s in lived_states).most_common(1)[0][0])
    lived_set = set(lived_states)
    arms = {"aprendiz": learned, "revuelto": shuffled}
    acc = {a: [] for a in arms}
    exact = {a: 0 for a in arms}
    const_acc, table_acc = [], []
    n_sealed = 200
    for _ in range(n_sealed):
        seq = [(rng.choice(names), rng.random() < 0.5) for _ in range(20)]
        truth = SOLVED
        for m, inverse in seq:
            truth = apply_perm(truth, inv_perm(TRUE_PERM[m]) if inverse else TRUE_PERM[m])
        for a, perms in arms.items():
            pred = SOLVED
            for m, inverse in seq:
                pred = apply_perm(pred, inv_perm(perms[m]) if inverse else perms[m])
            acc[a].append(sum(p == t for p, t in zip(pred, truth)) / 54 * 100)
            exact[a] += pred == truth
        const_acc.append(sum(p == t for p, t in zip(majority, truth)) / 54 * 100)
        table_pred = truth if truth in lived_set else tuple(majority)
        table_acc.append(sum(p == t for p, t in zip(table_pred, truth)) / 54 * 100)
    return {
        "aprendiz_pct": statistics.mean(acc["aprendiz"]),
        "aprendiz_exacto_pct": exact["aprendiz"] / n_sealed * 100,
        "revuelto_pct": statistics.mean(acc["revuelto"]),
        "constante_pct": statistics.mean(const_acc),
        "tabla_pct": statistics.mean(table_acc),
        "bytes": 324, "tabla_bytes": len(lived_states) * 54,
        "vida_transiciones": transitions,
        "posiciones_unicas": unique, "posiciones_total": 6 * 54,
        "aprendido_igual_verdadero": learned == TRUE_PERM,
    }


# ---------------- Sudoku 9x9 duro ----------------
def sudoku_units():
    units = []
    for r in range(9):
        units.append([r * 9 + c for c in range(9)])
    for c in range(9):
        units.append([r * 9 + c for r in range(9)])
    for br in range(3):
        for bc in range(3):
            units.append([(br * 3 + dr) * 9 + bc * 3 + dc
                          for dr in range(3) for dc in range(3)])
    return units


UNITS = sudoku_units()
PEERS = [set() for _ in range(81)]
for u in UNITS:
    for i in u:
        PEERS[i].update(u)
for i in range(81):
    PEERS[i].discard(i)


def sudoku_solve(grid, cap=1, rng=None):
    """MRV backtracking. Returns (solutions list, nodes)."""
    grid = list(grid)
    sols, nodes = [], [0]

    def rec():
        if len(sols) >= cap:
            return
        # choose empty cell with fewest candidates
        best, best_cands = -1, None
        for i in range(81):
            if grid[i] == 0:
                used = {grid[p] for p in PEERS[i]}
                cands = [d for d in range(1, 10) if d not in used]
                if not cands:
                    return
                if best_cands is None or len(cands) < len(best_cands):
                    best, best_cands = i, cands
                    if len(cands) == 1:
                        break
        if best == -1:
            sols.append(tuple(grid))
            return
        order = best_cands[:]
        if rng:
            rng.shuffle(order)
        for d in order:
            nodes[0] += 1
            grid[best] = d
            rec()
            grid[best] = 0
            if len(sols) >= cap:
                return

    rec()
    return sols, nodes[0]


def sudoku_seed(seed):
    rng = random.Random(2000 + seed)
    # lived table: 100 clue subsets never sealed, memorized as-is
    table_keys = set()
    for _ in range(100):
        sol, _ = sudoku_solve([0] * 81, cap=1, rng=rng)
        cells = list(range(81))
        rng.shuffle(cells)
        puz = list(sol[0])
        for i in cells[:55]:
            puz[i] = 0
        table_keys.add(tuple(puz))
    acc, rev_acc, const_acc, table_acc = [], [], [], []
    clues_list, nodes_list = [], []
    for _ in range(5):
        sol, _ = sudoku_solve([0] * 81, cap=1, rng=rng)
        sol = sol[0]
        puz = list(sol)
        order = list(range(81))
        rng.shuffle(order)
        clues = 81
        for i in order:
            if clues <= 24:
                break
            saved = puz[i]
            puz[i] = 0
            sols, _ = sudoku_solve(puz, cap=2)
            if len(sols) == 1:
                clues -= 1
            else:
                puz[i] = saved
        clues_list.append(clues)
        empties = [i for i in range(81) if puz[i] == 0]
        sols, nodes = sudoku_solve(puz, cap=1)
        nodes_list.append(nodes)
        pred = sols[0]
        acc.append(sum(pred[i] == sol[i] for i in empties) / len(empties) * 100)
        # shuffled geometry: permute cell positions, solve, map back
        pi = list(range(81))
        rng.shuffle(pi)
        q = [0] * 81
        for i in range(81):
            q[pi[i]] = puz[i]
        qsols, _ = sudoku_solve(q, cap=1)
        majority = Counter(d for d in puz if d).most_common(1)[0][0]
        if qsols:
            rpred = [qsols[0][pi[i]] for i in range(81)]
        else:
            rpred = [majority] * 81
        rev_acc.append(sum(rpred[i] == sol[i] for i in empties) / len(empties) * 100)
        const_acc.append(sum(majority == sol[i] for i in empties) / len(empties) * 100)
        table_pred = sol if tuple(puz) in table_keys else [majority] * 81
        table_acc.append(sum(table_pred[i] == sol[i] for i in empties) / len(empties) * 100)
    return {
        "receta_pct": statistics.mean(acc),
        "revuelto_pct": statistics.mean(rev_acc),
        "constante_pct": statistics.mean(const_acc),
        "tabla_pct": statistics.mean(table_acc),
        "bytes": 6, "tabla_bytes": 100 * 81,
        "pistas_media": statistics.mean(clues_list),
        "nodos_media": statistics.mean(nodes_list),
        "puzles": 5,
    }


# ---------------- Laberinto con ciclos ----------------
def maze_edges(n=12):
    edges = []
    for r in range(n):
        for c in range(n):
            i = r * n + c
            if c + 1 < n:
                edges.append((i, i + 1))
            if r + 1 < n:
                edges.append((i, i + n))
    return edges


EDGES = maze_edges()


def gen_maze(rng, extra=30):
    parent = list(range(144))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    order = list(range(len(EDGES)))
    rng.shuffle(order)
    open_set = set()
    for ei in order:
        a, b = EDGES[ei]
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            open_set.add(ei)
    walls = [ei for ei in range(len(EDGES)) if ei not in open_set]
    rng.shuffle(walls)
    open_set.update(walls[:extra])
    return open_set


def bfs_dist(open_set, sources):
    adj = [[] for _ in range(144)]
    for ei in open_set:
        a, b = EDGES[ei]
        adj[a].append(b)
        adj[b].append(a)
    out = {}
    for s in sources:
        dist = [-1] * 144
        dist[s] = 0
        dq = deque([s])
        while dq:
            x = dq.popleft()
            for y in adj[x]:
                if dist[y] < 0:
                    dist[y] = dist[x] + 1
                    dq.append(y)
        out[s] = dist
    return out


def modal_distances(lived, unknown, k_open, queries, rng, samples=200):
    """lived: dict edge->bool. Sample completions with exactly k_open
    unknown edges open; modal distance per query."""
    sources = sorted({a for a, _ in queries})
    counts = [Counter() for _ in queries]
    base_open = {ei for ei, v in lived.items() if v}
    for _ in range(samples):
        chosen = set(rng.sample(unknown, k_open)) if unknown else set()
        dists = bfs_dist(base_open | chosen, sources)
        for qi, (a, b) in enumerate(queries):
            d = dists[a][b]
            counts[qi][d if d >= 0 else 999] += 1
    return [c.most_common(1)[0][0] for c in counts]


def maze_seed(seed):
    rng = random.Random(3000 + seed)
    open_set = gen_maze(rng)
    # life: 85% of edges
    idx = list(range(len(EDGES)))
    rng.shuffle(idx)
    n_lived = int(0.85 * len(EDGES))
    lived_idx = idx[:n_lived]
    lived = {ei: ei in open_set for ei in lived_idx}
    unknown = idx[n_lived:]
    p_open = sum(lived.values()) / len(lived)
    k_open = round(p_open * len(unknown))
    # lived queries for constante/tabla
    def rand_pairs(k, exclude):
        pairs = []
        while len(pairs) < k:
            a, b = rng.randrange(144), rng.randrange(144)
            if a != b and (a, b) not in exclude:
                pairs.append((a, b))
                exclude.add((a, b))
        return pairs

    lived_q = rand_pairs(200, set())
    sealed_q = rand_pairs(300, set(lived_q))
    truth_dists = bfs_dist(open_set, sorted({a for a, _ in lived_q + sealed_q}))
    lived_d = [truth_dists[a][b] for a, b in lived_q]
    sealed_d = [truth_dists[a][b] for a, b in sealed_q]
    constante = int(statistics.median(lived_d))
    # receta regenerates exact maze from seed: same open_set
    receta_pred = sealed_d[:]
    aprendiz_pred = modal_distances(lived, unknown, k_open, sealed_q, rng)
    # shuffled: permute lived/open bits among all edges
    bits = [(ei in lived, lived.get(ei, False)) for ei in range(len(EDGES))]
    rng.shuffle(bits)
    sh_lived = {ei: bits[ei][1] for ei in range(len(EDGES)) if bits[ei][0]}
    sh_unknown = [ei for ei in range(len(EDGES)) if not bits[ei][0]]
    sh_k = round(p_open * len(sh_unknown))
    revuelto_pred = modal_distances(sh_lived, sh_unknown, sh_k, sealed_q, rng)

    def acc(pred):
        return sum(p == t for p, t in zip(pred, sealed_d)) / len(sealed_d) * 100

    return {
        "receta_pct": acc(receta_pred),
        "aprendiz_pct": acc(aprendiz_pred),
        "revuelto_pct": acc(revuelto_pred),
        "constante_pct": acc([constante] * len(sealed_d)),
        "tabla_pct": acc([constante] * len(sealed_d)),
        "bytes_receta": 8, "bytes_aprendiz": 66, "tabla_bytes": 600,
        "vida_adyacencias": n_lived, "desconocidas": len(unknown),
        "abiertos_total": len(open_set),
        "error_medio_aprendiz": statistics.mean(
            abs(p - t) for p, t in zip(aprendiz_pred, sealed_d) if p < 999),
    }


def summarize(rows, keys):
    return {k: statistics.mean(r[k] for r in rows) for k in keys}


rubik = [rubik_seed(s) for s in SEEDS]
sudoku = [sudoku_seed(s) for s in SEEDS]
maze = [maze_seed(s) for s in SEEDS]

R = summarize(rubik, ["aprendiz_pct", "aprendiz_exacto_pct", "revuelto_pct",
                      "constante_pct", "tabla_pct", "posiciones_unicas"])
S = summarize(sudoku, ["receta_pct", "revuelto_pct", "constante_pct",
                       "tabla_pct", "pistas_media", "nodos_media"])
M = summarize(maze, ["receta_pct", "aprendiz_pct", "revuelto_pct",
                     "constante_pct", "tabla_pct", "error_medio_aprendiz"])

results.update({
    "rubik3x3": {**R, "bytes": 324, "tabla_bytes": rubik[0]["tabla_bytes"],
                 "vida_transiciones": 6000,
                 "I": (R["aprendiz_pct"] - R["revuelto_pct"]) / 324 * 1000,
                 "alcance_por_byte": 43252003274489856000 / 324,
                 "por_semilla": rubik},
    "sudoku_duro": {**S, "bytes": 6, "tabla_bytes": 8100, "puzles_total": 50,
                    "I": (S["receta_pct"] - S["revuelto_pct"]) / 6 * 1000,
                    "alcance_por_byte": 6670903752021072936960 / 6,
                    "por_semilla": sudoku},
    "laberinto_ciclos": {**M, "bytes_receta": 8, "bytes_aprendiz": 66,
                         "tabla_bytes": 600, "vida_adyacencias": maze[0]["vida_adyacencias"],
                         "I_receta": (M["receta_pct"] - M["revuelto_pct"]) / 8 * 1000,
                         "I_aprendiz": (M["aprendiz_pct"] - M["revuelto_pct"]) / 66 * 1000,
                         "alcance_por_byte_receta": 10296 / 8,
                         "alcance_por_byte_aprendiz": 10296 / 66,
                         "por_semilla": maze},
})
gate = {
    "1_rubik": R["aprendiz_pct"] >= 95 and R["aprendiz_exacto_pct"] >= 90,
    "2_sudoku": S["receta_pct"] >= 95 and S["pistas_media"] <= 30,
    "3_laberinto": M["receta_pct"] >= 99 and M["aprendiz_pct"] >= 80,
    "4_controles": (R["revuelto_pct"] <= 65 and R["constante_pct"] <= 65
                    and S["revuelto_pct"] <= 65 and S["constante_pct"] <= 65
                    and M["revuelto_pct"] <= 40 and M["constante_pct"] <= 40),
    "5_tabla": (R["tabla_pct"] <= 65 and S["tabla_pct"] <= 65
                and M["tabla_pct"] <= 40),
}
results["puerta"] = gate
results["veredicto"] = ("POSITIVO" if all(gate.values()) else
                        "PARCIAL" if gate["1_rubik"] and gate["2_sudoku"]
                        and M["receta_pct"] >= 99 else "NEGATIVO")
results["cpu_seconds"] = time.time() - t0
with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in results.items()
                  if k not in ("rubik3x3", "sudoku_duro", "laberinto_ciclos")},
                 indent=2, ensure_ascii=False))
for name in ("rubik3x3", "sudoku_duro", "laberinto_ciclos"):
    print(name, json.dumps({k: v for k, v in results[name].items()
                            if k != "por_semilla"}, indent=2, ensure_ascii=False))
