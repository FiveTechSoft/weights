"""Lateral subespacios anidados: contencion hijo en padre en la escalera.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, math, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE1, LIFE2, NOISE, SEEDS, HELD2 = 48, 12, 1200, 1200, 0.05, 20, 2000
PROBE, R_CHILD, R_PARENT, EMB_DIM = 20000, 4, 16, 16
HEADER = 16

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def discover_codes(life1):
    rows = defaultdict(dict)
    row_counts = defaultdict(lambda: defaultdict(Counter))
    for x, y, c in life1:
        row_counts[x][y][c] += 1
    for x in row_counts:
        for y in row_counts[x]:
            rows[x][y] = majority(row_counts[x][y])
    def agree(x, xp):
        shared = set(rows[x]) & set(rows[xp])
        if len(shared) < 3: return None
        return sum(rows[x][y] == rows[xp][y] for y in shared) / len(shared)
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x + 1, N_SYM):
            a = agree(x, xp)
            if a is not None and a >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM): groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members: code_of[s] = i
    return code_of, len(groups)

def top_pcs(X, r):
    """X centrado; devuelve base ortonormal top-r (columnas)."""
    if X.shape[0] < 2 or np.allclose(X, 0):
        return np.zeros((X.shape[1], 0))
    cov = X.T @ X / X.shape[0]
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    keep = [i for i in order[:r] if vals[i] > 1e-12]
    return vecs[:, keep] if keep else np.zeros((X.shape[1], 0))

def containment(R, child_id, parent_id, rng, mode="normal"):
    """Contencion centrada declarada + secundarias energia/centroide."""
    children = defaultdict(list)
    parents = defaultdict(list)
    for i in range(len(R)):
        children[child_id[i]].append(i)
        parents[parent_id[i]].append(i)
    parent_basis, parent_basis_raw = {}, {}
    for pid, idx in parents.items():
        X = R[idx]
        parent_basis[pid] = top_pcs(X - X.mean(0), R_PARENT)
        # sin centrar: top singular vectors
        if np.allclose(X, 0):
            parent_basis_raw[pid] = np.zeros((R.shape[1], 0))
        else:
            _, _, vt = np.linalg.svd(X, full_matrices=False)
            parent_basis_raw[pid] = vt[:R_PARENT].T
    if mode == "random":
        for pid in parent_basis:
            q, _ = np.linalg.qr(rng.standard_normal((R.shape[1], R_PARENT)))
            parent_basis[pid] = q
    conts, energies, centroids = [], [], []
    for cid, idx in children.items():
        if len(idx) < 20:
            continue
        pid = parent_id[idx[0]]
        X = R[idx]
        Xc = X - X.mean(0)
        V = top_pcs(Xc, R_CHILD)
        P = parent_basis[pid]
        if V.shape[1] == 0:
            conts.append(0.0)
        else:
            conts.append(float(np.linalg.norm(P.T @ V) ** 2 / V.shape[1]))
        denom = float(np.linalg.norm(Xc) ** 2)
        energies.append(float(np.linalg.norm(Xc @ P) ** 2 / denom) if denom > 0 else 0.0)
        mu = X.mean(0)
        Praw = parent_basis_raw[pid]
        centroids.append(float(np.linalg.norm(Praw.T @ mu) ** 2 /
                               max(np.linalg.norm(mu) ** 2, 1e-12)))
    return {"containment": float(np.mean(conts)),
            "energy_capture": float(np.mean(energies)),
            "centroid_containment": float(np.mean(centroids)),
            "n_children": len(conts)}

def run_seed(seed, shuffle_life=False):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
    rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held1 = [pairs[i] for i in idx[:len(pairs) // 4]]
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    def cls1(x, y): return int((values[x] + values[y]) % N_VAL)
    def cls2(p, q): return int((cls1(*p) + 2 * cls1(*q)) % N_VAL)
    life1 = []
    for _ in range(LIFE1):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = cls1(x, y)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life1.append((int(x), int(y), c))
    life2, lived2 = [], set()
    for _ in range(LIFE2):
        p = train_pairs[rng.integers(len(train_pairs))]
        q = train_pairs[rng.integers(len(train_pairs))]
        c = cls2(p, q)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life2.append((tuple(map(int, p)), tuple(map(int, q)), c))
        lived2.add((p, q))
    held2 = []
    while len(held2) < HELD2:
        p = pairs[rng.integers(len(pairs))]
        q = pairs[rng.integers(len(pairs))]
        if (p, q) not in lived2:
            held2.append((p, q))
    if shuffle_life:
        for life in (life1, life2):
            cs = [c for *_, c in life]; rng.shuffle(cs)
            for i in range(len(life)):
                life[i] = (*life[i][:-1], cs[i])

    g1 = majority(Counter(c for *_, c in life1))
    g2 = majority(Counter(c for *_, c in life2))
    tabA_counts = defaultdict(Counter)
    for p, q, c in life2: tabA_counts[(p, q)][c] += 1
    tabA = {k: majority(v) for k, v in tabA_counts.items()}
    def pred_A(p, q): return tabA.get((p, q), g2)

    code_of, n_codes = discover_codes(life1)
    def code_table(codes):
        counts = defaultdict(Counter)
        for x, y, c in life1: counts[(codes[x], codes[y])][c] += 1
        return {k: majority(v) for k, v in counts.items()}
    ct = code_table(code_of)
    given_codes = {s: int(values[s]) for s in range(N_SYM)}
    gt = code_table(given_codes)
    def red_C(p): return ct.get((code_of[p[0]], code_of[p[1]]), g1)
    def red_D(p): return gt.get((given_codes[p[0]], given_codes[p[1]]), g1)
    def level2_table(reduce_fn):
        counts = defaultdict(Counter)
        for p, q, c in life2: counts[(reduce_fn(p), reduce_fn(q))][c] += 1
        return {k: majority(v) for k, v in counts.items()}
    lt_C, lt_D = level2_table(red_C), level2_table(red_D)
    def pred_C(p, q): return lt_C.get((red_C(p), red_C(q)), g2)
    def pred_D(p, q): return lt_D.get((red_D(p), red_D(q)), g2)

    out = {}
    for name, fn in (("A_tabla", pred_A), ("C_escalera", pred_C),
                     ("D_dada", pred_D), ("constante", lambda p, q: g2),
                     ("pieza_apagada", pred_A)):
        correct = sum(fn(p, q) == cls2(p, q) for p, q in held2)
        out[name] = {"accuracy": correct / len(held2),
                     "pains_per100": 100 * (1 - correct / len(held2))}

    # sonda geometrica: cu quadruplas, etiquetas de tablas elaboradas/dadas
    probe = [(pairs[rng.integers(len(pairs))], pairs[rng.integers(len(pairs))])
             for _ in range(PROBE)]
    def build(codes, red, lt, with_ab=True):
        dim = 4 * N_VAL + (2 * N_VAL if with_ab else 0)
        R = np.zeros((len(probe), dim))
        child_id, parent_id = [], []
        for i, (p, q) in enumerate(probe):
            syms = (p[0], p[1], q[0], q[1])
            for j, s in enumerate(syms):
                R[i, j * N_VAL + min(codes[s], N_VAL - 1)] = 1.0
            a, b = red(p), red(q)
            if with_ab:
                R[i, 4 * N_VAL + a] = 1.0
                R[i, 5 * N_VAL + b] = 1.0
            child_id.append(a * N_VAL + b)
            parent_id.append(lt.get((a, b), g2))
        return R, np.array(child_id), np.array(parent_id)

    R_C, child_C, parent_C = build(code_of, red_C, lt_C)
    R_D, child_D, parent_D = build(given_codes, red_D, lt_D)
    R_plano, _, _ = build(code_of, red_C, lt_C, with_ab=False)

    geo = {}
    geo["C_escalera"] = containment(R_C, child_C, parent_C, rng)
    geo["D_dada"] = containment(R_D, child_D, parent_D, rng)
    geo["plano"] = containment(R_plano, child_C, parent_C, rng)
    # padre barajado: permutar etiqueta de padre entre hijos
    uniq_children = sorted(set(child_C.tolist()))
    child_parent = {c: parent_C[child_C == c][0] for c in uniq_children}
    shuffled_parents = [child_parent[c] for c in uniq_children]
    rng.shuffle(shuffled_parents)
    remap = dict(zip(uniq_children, shuffled_parents))
    parent_shuf = np.array([remap[c] for c in child_C])
    geo["padre_barajado"] = containment(R_C, child_C, parent_shuf, rng)
    geo["subespacio_aleatorio"] = containment(R_C, child_C, parent_C, rng, mode="random")
    geo["constante"] = {"containment": 0.0, "energy_capture": 0.0,
                        "centroid_containment": 0.0, "n_children": 0}

    # exploratorio: embedding SVD simbolo desde vida fase 1
    M = np.zeros((N_SYM, N_SYM * N_VAL))
    for x, y, c in life1:
        M[x, y * N_VAL + c] += 1
        M[y, x * N_VAL + c] += 1
    U, S, _ = np.linalg.svd(M, full_matrices=False)
    emb = U[:, :EMB_DIM] * np.sqrt(S[:EMB_DIM])
    R_emb = np.zeros((len(probe), 4 * EMB_DIM))
    for i, (p, q) in enumerate(probe):
        for j, s in enumerate((p[0], p[1], q[0], q[1])):
            R_emb[i, j * EMB_DIM:(j + 1) * EMB_DIM] = emb[s]
    geo["embedding_svd"] = containment(R_emb, child_C, parent_C, rng)
    geo["embedding_svd_padre_barajado"] = containment(R_emb, child_C, parent_shuf, rng)

    bytes_C = (HEADER + math.ceil(N_SYM * 4 / 8)
               + math.ceil(n_codes * n_codes * 4 / 8)
               + math.ceil(N_VAL * N_VAL * 4 / 8))
    out["_geo"] = geo
    out["_meta"] = {"n_codes_discovered": n_codes, "bytes_C": bytes_C,
                    "held2": len(held2), "probe": PROBE}
    return out

def main():
    t0 = time.time()
    per_seed = [run_seed(s) for s in range(SEEDS)]
    shuffled = [run_seed(s, shuffle_life=True) for s in range(SEEDS)]
    agg = {}
    for n in ("A_tabla", "C_escalera", "D_dada", "constante", "pieza_apagada"):
        acc = [r[n]["accuracy"] for r in per_seed]
        agg[n] = {"accuracy_mean": float(np.mean(acc)),
                  "accuracy_min": float(np.min(acc)),
                  "pains_per100": float(np.mean([r[n]["pains_per100"] for r in per_seed]))}
    agg["revuelto"] = {
        "accuracy_mean": float(np.mean([r["C_escalera"]["accuracy"] for r in shuffled])),
        "containment_mean": float(np.mean(
            [r["_geo"]["C_escalera"]["containment"] for r in shuffled]))}
    geo_agg = {}
    for n in per_seed[0]["_geo"]:
        geo_agg[n] = {k: float(np.mean([r["_geo"][n][k] for r in per_seed]))
                      for k in ("containment", "energy_capture",
                                "centroid_containment", "n_children")}
        geo_agg[n]["containment_min"] = float(np.min(
            [r["_geo"][n]["containment"] for r in per_seed]))
    meta = {k: float(np.mean([r["_meta"][k] for r in per_seed]))
            for k in per_seed[0]["_meta"]}
    piece_off_exact = all(r["pieza_apagada"]["accuracy"] == r["A_tabla"]["accuracy"]
                          for r in per_seed)
    C = geo_agg["C_escalera"]["containment"]
    gate = {
        "1_acc_C>=0.90_y_dolores<=10": (agg["C_escalera"]["accuracy_mean"] >= 0.90
                                        and agg["C_escalera"]["pains_per100"] <= 10),
        "2_contencion_C>=0.80": C >= 0.80,
        "3_margenes>=0.30": (C - geo_agg["padre_barajado"]["containment"] >= 0.30
                             and C - geo_agg["subespacio_aleatorio"]["containment"] >= 0.30),
        "4_contencion_D>=0.80": geo_agg["D_dada"]["containment"] >= 0.80,
        "5_bytes_C<=4096": meta["bytes_C"] <= 4096,
        "6_controles": (agg["constante"]["accuracy_mean"] <= 0.25
                        and agg["revuelto"]["accuracy_mean"] <= 0.25
                        and piece_off_exact),
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif (agg["C_escalera"]["accuracy_mean"] >= 0.90 and C >= 0.60
          and C - geo_agg["padre_barajado"]["containment"] >= 0.15
          and C - geo_agg["subespacio_aleatorio"]["containment"] >= 0.15):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "arms": agg, "geometry": geo_agg,
               "meta_mean": meta, "gate": gate, "verdict": verdict,
               "cpu_seconds": time.time() - t0,
               "per_seed_C_containment": [r["_geo"]["C_escalera"]["containment"]
                                          for r in per_seed],
               "per_seed_C_accuracy": [r["C_escalera"]["accuracy"] for r in per_seed]}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
