"""Correccion puzles grandes: aprendiz laberinto con ciclos usa las
200 distancias vividas como restriccion exacta (una sola cosa cambia
respecto al principal). Puerta en PLAN-CORRECCION.md, validada MCP
antes de medir. Mismo mundo/semillas/preguntas selladas que el
principal: se replica la secuencia RNG de maze_seed hasta generar
laberinto, vida y preguntas."""
import json, os, random, statistics, time
from collections import Counter, deque

HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()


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


def eval_objective(adj, by_source, cap):
    total = 0
    for s, dests in by_source:
        dist = [-1] * 144
        dist[s] = 0
        dq = [s]
        head = 0
        while head < len(dq):
            x = dq[head]
            head += 1
            dx = dist[x] + 1
            for y in adj[x]:
                if dist[y] < 0:
                    dist[y] = dx
                    dq.append(y)
        for b, d in dests:
            dd = dist[b]
            total += abs((dd if dd >= 0 else 999) - d)
            if total > cap:
                return total
    return total


def maze_seed_correccion(seed):
    rng = random.Random(3000 + seed)
    open_set = gen_maze(rng)
    idx = list(range(len(EDGES)))
    rng.shuffle(idx)
    n_lived = int(0.85 * len(EDGES))
    lived_idx = idx[:n_lived]
    lived = {ei: ei in open_set for ei in lived_idx}
    unknown = idx[n_lived:]
    p_open = sum(lived.values()) / len(lived)
    k_open = round(p_open * len(unknown))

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
    truth = bfs_dist(open_set, sorted({a for a, _ in lived_q + sealed_q}))
    lived_d = [truth[a][b] for a, b in lived_q]
    sealed_d = [truth[a][b] for a, b in sealed_q]
    by_source_map = {}
    for (a, b), d in zip(lived_q, lived_d):
        by_source_map.setdefault(a, []).append((b, d))
    by_source = sorted(by_source_map.items())

    search_rng = random.Random(9000 + seed)
    base_open = {ei for ei, v in lived.items() if v}
    adj = [set() for _ in range(144)]

    def set_edge(ei, open_):
        a, b = EDGES[ei]
        if open_:
            adj[a].add(b)
            adj[b].add(a)
        else:
            adj[a].discard(b)
            adj[b].discard(a)

    for ei in base_open:
        set_edge(ei, True)
    chosen = set(search_rng.sample(unknown, k_open))
    for ei in chosen:
        set_edge(ei, True)
    cur = eval_objective(adj, by_source, 10 ** 9)
    best_obj, best_chosen = cur, set(chosen)
    completions = []
    seen = set()
    proposals = 0
    since_improve = 0
    BUDGET = 6000
    while proposals < BUDGET and len(completions) < 20:
        if cur == 0:
            key = frozenset(chosen)
            if key not in seen:
                seen.add(key)
                completions.append(set(chosen))
                if len(completions) >= 20:
                    break
            # perturb 4 swaps and research
            for _ in range(4):
                a = search_rng.choice(sorted(chosen))
                closed = [e for e in unknown if e not in chosen]
                b = search_rng.choice(closed)
                chosen.discard(a)
                chosen.add(b)
                set_edge(a, False)
                set_edge(b, True)
            cur = eval_objective(adj, by_source, 10 ** 9)
            since_improve = 0
            continue
        proposals += 1
        since_improve += 1
        a = search_rng.choice(sorted(chosen))
        closed = [e for e in unknown if e not in chosen]
        b = search_rng.choice(closed)
        chosen.discard(a)
        chosen.add(b)
        set_edge(a, False)
        set_edge(b, True)
        obj = eval_objective(adj, by_source, cur)
        if obj <= cur:
            if obj < cur:
                since_improve = 0
            cur = obj
            if cur < best_obj:
                best_obj, best_chosen = cur, set(chosen)
        else:
            chosen.discard(b)
            chosen.add(a)
            set_edge(b, False)
            set_edge(a, True)
        if since_improve > 1500:
            # restart from a fresh random completion
            for ei in list(chosen):
                set_edge(ei, False)
            chosen = set(search_rng.sample(unknown, k_open))
            for ei in chosen:
                set_edge(ei, True)
            cur = eval_objective(adj, by_source, 10 ** 9)
            if cur < best_obj:
                best_obj, best_chosen = cur, set(chosen)
            since_improve = 0
    if not completions:
        completions = [best_chosen]
    # modal sealed distance among completions
    sources = sorted({a for a, _ in sealed_q})
    counts = [Counter() for _ in sealed_q]
    for comp in completions:
        dists = bfs_dist(base_open | comp, sources)
        for qi, (a, b) in enumerate(sealed_q):
            d = dists[a][b]
            counts[qi][d if d >= 0 else 999] += 1
    pred = [c.most_common(1)[0][0] for c in counts]
    acc = sum(p == t for p, t in zip(pred, sealed_d)) / len(sealed_d) * 100
    return {
        "aprendiz_corregido_pct": acc,
        "completaciones_consistentes": len(completions) if best_obj == 0 else 0,
        "completaciones_usadas": len(completions),
        "objetivo_mejor": best_obj,
        "propuestas": proposals,
        "bytes": 166,
        "error_medio": statistics.mean(abs(p - t) for p, t in zip(pred, sealed_d) if p < 999),
    }


rows = [maze_seed_correccion(s) for s in range(10)]
principal = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))
acc = statistics.mean(r["aprendiz_corregido_pct"] for r in rows)
rev = principal["laberinto_ciclos"]["revuelto_pct"]
gate = {
    "1_rubik": principal["puerta"]["1_rubik"],
    "2_sudoku": principal["puerta"]["2_sudoku"],
    "3_laberinto": principal["laberinto_ciclos"]["receta_pct"] >= 99 and acc >= 80,
    "4_controles": principal["puerta"]["4_controles"],
    "5_tabla": principal["puerta"]["5_tabla"],
}
out = {
    "aprendiz_corregido_pct": acc,
    "revuelto_pct_principal": rev,
    "bytes": 166,
    "I_aprendiz_corregido": (acc - rev) / 166 * 1000,
    "alcance_por_byte": 10296 / 166,
    "completaciones_consistentes_media": statistics.mean(
        r["completaciones_consistentes"] for r in rows),
    "objetivo_mejor_media": statistics.mean(r["objetivo_mejor"] for r in rows),
    "puerta": gate,
    "veredicto": ("POSITIVO" if all(gate.values()) else "PARCIAL"),
    "cpu_seconds": time.time() - t0,
    "por_semilla": rows,
}
with open(os.path.join(HERE, "results-correccion.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "por_semilla"},
                 indent=2, ensure_ascii=False))
print(json.dumps(rows, indent=2, ensure_ascii=False))
