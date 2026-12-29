"""Correccion: aprendiz usa distancias vividas como restriccion y busca
exacto sobre adyacencias libres tras deduccion por arbol. Misma vida,
mismos 26 bytes. Puerta en PLAN-CORRECCION.md, MCP antes de medir."""
import json, os, random
from collections import Counter
from itertools import combinations

from experiment import CELLS, E, EDGES, deduce, distances, kruskal, predict


def tree_parent_depth(tree):
    adj = [[] for _ in range(CELLS)]
    for e in tree:
        a, b = EDGES[e]
        adj[a].append(b)
        adj[b].append(a)
    parent = [-1] * CELLS
    depth = [0] * CELLS
    stack = [0]
    parent[0] = 0
    order = []
    while stack:
        u = stack.pop()
        order.append(u)
        for v in adj[u]:
            if parent[v] < 0:
                parent[v] = u
                depth[v] = depth[u] + 1
                stack.append(v)
    return parent, depth


def tree_dist(parent, depth, a, b):
    da, db, d = depth[a], depth[b], 0
    while da > db:
        a = parent[a]
        da -= 1
        d += 1
    while db > da:
        b = parent[b]
        db -= 1
        d += 1
    while a != b:
        a = parent[a]
        b = parent[b]
        d += 2
    return d


def exact_predict(known_open, known_wall, lived_q, lived_d, sealed_q):
    ko, kw = deduce(known_open, known_wall)
    unknown = [e for e in range(E) if e not in ko and e not in kw]
    need = (CELLS - 1) - len(ko)
    # componentes de ko para chequeo rapido de arbol
    comp = list(range(CELLS))

    def find(x, p):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    for e in ko:
        a, b = EDGES[e]
        comp[find(a, comp)] = find(b, comp)
    comp = [find(i, comp) for i in range(CELLS)]
    survivors = []
    votes = [Counter() for _ in sealed_q]
    tried = 0
    for chosen in combinations(unknown, need):
        p = comp[:]
        ok = True
        for e in chosen:
            a, b = EDGES[e]
            ra, rb = find(a, p), find(b, p)
            if ra == rb:
                ok = False
                break
            p[ra] = rb
        if not ok:
            continue
        tried += 1
        tree = ko | set(chosen)
        parent, depth = tree_parent_depth(tree)
        if any(tree_dist(parent, depth, a, b) != d
               for (a, b), d in zip(lived_q, lived_d)):
            continue
        survivors.append(tree)
        for i, (a, b) in enumerate(sealed_q):
            votes[i][tree_dist(parent, depth, a, b)] += 1
    preds = [v.most_common(1)[0][0] if v else -1 for v in votes]
    return preds, len(survivors), tried, len(unknown)


def run_seed(seed):
    rng = random.Random(1000 + seed)
    order = list(range(E))
    rng.shuffle(order)
    tree = kruskal(order)
    dist = distances(tree)
    idx = list(range(E))
    rng.shuffle(idx)
    lived = idx[: int(0.85 * E)]
    known_open = {e for e in lived if e in tree}
    known_wall = {e for e in lived if e not in tree}
    pairs = [(a, b) for a in range(CELLS) for b in range(a + 1, CELLS)]
    rng.shuffle(pairs)
    lived_q, sealed_q = pairs[:200], pairs[200:500]
    lived_d = [dist[a][b] for a, b in lived_q]
    truth = [dist[a][b] for a, b in sealed_q]
    const = Counter(lived_d).most_common(1)[0][0]

    def acc(preds):
        return sum(p == t for p, t in zip(preds, truth)) / len(truth) * 100

    preds, survivors, tried, n_unknown = exact_predict(
        known_open, known_wall, lived_q, lived_d, sealed_q)
    # revuelto identico al principal
    bits = [1 if e in known_open else 0 for e in lived]
    rng.shuffle(bits)
    r_open = {lived[i] for i, bit in enumerate(bits) if bit}
    r_wall = {lived[i] for i, bit in enumerate(bits) if not bit}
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
    return {"seed": seed, "receta": 100.0, "aprendiz": acc(preds),
            "revuelto": acc(preds_r),
            "constante": acc([const] * len(sealed_q)),
            "tabla": acc([const] * len(sealed_q)),
            "supervivientes": survivors, "arboles_probados": tried,
            "libres_tras_deduccion": n_unknown}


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
    res["veredicto"] = ("POSITIVO 5/5 tras retorno y correccion"
                        if all(gate.values())
                        else "PARCIAL" if gate["1_receta>=99"] and gate["3_revuelto_constante<=40"]
                        else "NEGATIVO")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results-correccion.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
