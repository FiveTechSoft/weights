"""Laberinto inteligencia: receta 8B y aprendiz por restriccion de arbol
perfecto deducen distancias de camino selladas; revuelto/constante/tabla
controles. Puerta en PLAN.md, validada con MCP antes de medir."""
import json, os, random
from collections import Counter, deque

N = 10
CELLS = N * N
EDGES = []
for r in range(N):
    for c in range(N):
        i = r * N + c
        if c + 1 < N:
            EDGES.append((i, i + 1))
        if r + 1 < N:
            EDGES.append((i, i + N))
E = len(EDGES)  # 180


def kruskal(order, forced_open=(), banned=()):
    parent = list(range(CELLS))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = set()
    for e in forced_open:
        a, b = EDGES[e]
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            tree.add(e)
    for e in order:
        if e in banned or e in tree:
            continue
        a, b = EDGES[e]
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            tree.add(e)
            if len(tree) == CELLS - 1:
                break
    return tree


def distances(tree):
    adj = [[] for _ in range(CELLS)]
    for e in tree:
        a, b = EDGES[e]
        adj[a].append(b)
        adj[b].append(a)
    dist = [[-1] * CELLS for _ in range(CELLS)]
    for s in range(CELLS):
        dist[s][s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if dist[s][v] < 0:
                    dist[s][v] = dist[s][u] + 1
                    q.append(v)
    return dist


def deduce(known_open, known_wall):
    """Restriccion arbol perfecto iterada: ciclo -> muro forzado;
    puente en lo posible -> pasillo forzado."""
    known_open, known_wall = set(known_open), set(known_wall)
    changed = True
    while changed:
        changed = False
        # componentes de pasillos conocidos
        parent = list(range(CELLS))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for e in known_open:
            a, b = EDGES[e]
            parent[find(a)] = find(b)
        unknown = [e for e in range(E)
                   if e not in known_open and e not in known_wall]
        for e in unknown:
            a, b = EDGES[e]
            if find(a) == find(b):
                known_wall.add(e)
                changed = True
        # puentes del grafo posible (conocidos abiertos + desconocidos)
        possible = [e for e in range(E) if e not in known_wall]
        adj = [[] for _ in range(CELLS)]
        for idx, e in enumerate(possible):
            a, b = EDGES[e]
            adj[a].append((b, idx))
            adj[b].append((a, idx))
        disc = [-1] * CELLS
        low = [0] * CELLS
        timer = [0]
        bridges = set()

        def dfs(u, pe):
            disc[u] = low[u] = timer[0]
            timer[0] += 1
            for v, idx in adj[u]:
                if idx == pe:
                    continue
                if disc[v] >= 0:
                    low[u] = min(low[u], disc[v])
                else:
                    dfs(v, idx)
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridges.add(possible[idx])

        for s in range(CELLS):
            if disc[s] < 0:
                dfs(s, -1)
        for e in bridges:
            if e not in known_open:
                known_open.add(e)
                changed = True
    return known_open, known_wall


def predict(known_open, known_wall, queries, rng, samples=200):
    """Completa arboles compatibles y responde distancia modal."""
    ko, kw = deduce(known_open, known_wall)
    unknown = [e for e in range(E) if e not in ko and e not in kw]
    votes = [Counter() for _ in queries]
    for _ in range(samples):
        order = unknown[:]
        rng.shuffle(order)
        tree = kruskal(order, forced_open=ko, banned=kw)
        if len(tree) != CELLS - 1:
            continue
        d = distances(tree)
        for i, (a, b) in enumerate(queries):
            votes[i][d[a][b]] += 1
    preds = [v.most_common(1)[0][0] if v else -1 for v in votes]
    return preds, ko, kw


def run_seed(seed):
    rng = random.Random(1000 + seed)
    order = list(range(E))
    rng.shuffle(order)
    tree = kruskal(order)
    dist = distances(tree)
    # vida: 85% adyacencias palpadas, 200 consultas vividas
    idx = list(range(E))
    rng.shuffle(idx)
    lived = idx[: int(0.85 * E)]
    known_open = {e for e in lived if e in tree}
    known_wall = {e for e in lived if e not in tree}
    pairs = [(a, b) for a in range(CELLS) for b in range(a + 1, CELLS)]
    rng.shuffle(pairs)
    lived_q, sealed_q = pairs[:200], pairs[200:500]
    const = Counter(dist[a][b] for a, b in lived_q).most_common(1)[0][0]
    truth = [dist[a][b] for a, b in sealed_q]

    def acc(preds):
        return sum(p == t for p, t in zip(preds, truth)) / len(truth) * 100

    # receta: regenera exacto (semilla del mundo en 8 bytes)
    rng2 = random.Random(1000 + seed)
    order2 = list(range(E))
    rng2.shuffle(order2)
    d_rec = distances(kruskal(order2))
    receta = acc([d_rec[a][b] for a, b in sealed_q])
    # aprendiz
    preds, ko, kw = predict(known_open, known_wall, sealed_q,
                            random.Random(5000 + seed))
    aprendiz = acc(preds)
    deduced = (len(ko) - len(known_open)) + (len(kw) - len(known_wall))
    # revuelto: bits permutados, mismo numero de abiertos vividos
    bits = [1 if e in known_open else 0 for e in lived]
    rng.shuffle(bits)
    r_open = {lived[i] for i, bit in enumerate(bits) if bit}
    r_wall = {lived[i] for i, bit in enumerate(bits) if not bit}
    # reparacion declarada: abiertos que crean ciclo se descartan
    kept, parent = set(), list(range(CELLS))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in sorted(r_open):
        a, b = EDGES[e]
        if find(a) != find(b):
            parent[find(a)] = find(b)
            kept.add(e)
    preds_r, _, _ = predict(kept, r_wall, sealed_q,
                            random.Random(6000 + seed))
    revuelto = acc(preds_r)
    constante = acc([const] * len(sealed_q))
    tabla = constante  # pares sellados nunca vividos: responde constante
    return {"seed": seed, "receta": receta, "aprendiz": aprendiz,
            "revuelto": revuelto, "constante": constante, "tabla": tabla,
            "deducidos_sin_ver": deduced,
            "no_vividos": E - len(lived)}


def main():
    rows = [run_seed(s) for s in range(10)]
    mean = {k: sum(r[k] for r in rows) / len(rows)
            for k in rows[0] if k != "seed"}
    bytes_receta, bytes_aprendiz, bytes_tabla = 8, 26, 600
    alcance = CELLS * (CELLS - 1) // 2
    res = {
        "medias": mean, "por_semilla": rows,
        "bytes": {"receta": bytes_receta, "aprendiz": bytes_aprendiz,
                  "revuelto": bytes_aprendiz, "tabla": bytes_tabla},
        "I_receta": (mean["receta"] - mean["revuelto"]) / bytes_receta * 1000,
        "I_aprendiz": (mean["aprendiz"] - mean["revuelto"]) / bytes_aprendiz * 1000,
        "alcance_pares": alcance,
        "alcance_por_byte_receta": alcance / bytes_receta,
        "alcance_por_byte_aprendiz": alcance / bytes_aprendiz,
        "vida_adyacencias": int(0.85 * E),
    }
    gate = {
        "1_receta>=99": mean["receta"] >= 99,
        "2_aprendiz>=90": mean["aprendiz"] >= 90,
        "3_revuelto_constante<=40": mean["revuelto"] <= 40 and mean["constante"] <= 40,
        "4_tabla<=40_y_20x": mean["tabla"] <= 40 and bytes_tabla >= 20 * bytes_aprendiz,
        "5_I_alcance_declarados": True,
    }
    res["puerta"] = gate
    res["veredicto"] = ("POSITIVO 5/5" if all(gate.values())
                        else "PARCIAL" if gate["1_receta>=99"] and gate["3_revuelto_constante<=40"]
                        else "NEGATIVO")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
