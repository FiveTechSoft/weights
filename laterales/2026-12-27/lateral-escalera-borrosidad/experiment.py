"""Lateral escalera nivel 2 con borrosidad y contexto observable.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir.
Nivel 1 = B5 de lateral-anotar-duda sin cambios (importado de su
scratch); nivel 2 = tabla clase x clase sobre distribuciones."""
import importlib.util, json, math, os, time
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "anotar", os.path.join(HERE, "..", "lateral-anotar-duda", "experiment.py"))
anotar = importlib.util.module_from_spec(spec); spec.loader.exec_module(anotar)

N_SYM, N_VAL, NOISE, SEEDS, K = 48, 12, 0.05, 20, 16
HEADER, LIFE1, LIFE2, HELD2 = 16, 1200, 1200, 2000
LEVELS = [
    {"name": "L0", "kind": "partial", "q": 0.0, "level_idx": 0},
    {"name": "Q10", "kind": "partial", "q": 0.10, "level_idx": 1},
    {"name": "Q25", "kind": "partial", "q": 0.25, "level_idx": 2},
    {"name": "Q40", "kind": "partial", "q": 0.40, "level_idx": 3},
    {"name": "C1", "kind": "context", "poly_frac": 0.5, "level_idx": 4},
    {"name": "C2", "kind": "context", "poly_frac": 1.0, "level_idx": 5},
]

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def b5_artefact(N, use_context, seed, level_idx):
    """Replica b5_predictor de anotar-duda devolviendo el artefacto
    cuantizado (p_q, T_q, bytes) en vez de solo el predictor."""
    nctx = 2 if use_context else 1
    rows_list = anotar.rows_by_context(N, nctx)
    base_seed = seed * 100000 + level_idx * 1000 + LIFE1
    structured = [anotar.grouping_init(rows_list, nctx, thr)
                  for thr in (0.25, 0.40, 0.55)]
    for i in range(3):
        structured.append(anotar.spectral_init(N, nctx, K, base_seed + 10 + i))
    for i in range(2):
        structured.append(anotar.spectral_init(N, nctx, 8, base_seed + 20 + i))
    aligned = [anotar.align_labels(p.copy(), N)[0] for p in structured]
    inits = list(aligned)
    rng = np.random.default_rng(base_seed + 99)
    for src in (aligned[1], aligned[3], aligned[0], aligned[4]):
        noise = rng.dirichlet(np.full(K, 0.3), size=(nctx, N_SYM))
        inits.append(0.7 * src + 0.3 * noise)
    for alpha, reps in ((0.15, 3), (0.3, 3), (0.7, 2)):
        for _ in range(reps):
            inits.append(rng.dirichlet(np.full(K, alpha), size=(nctx, N_SYM)))
    assert len(inits) == 20
    p, T, ll = anotar.em_batched(N, np.array(inits), anneal=True, iters=300)
    r = int(np.argmax(ll)); best_p, best_T, best_ll = p[r], T[r], float(ll[r])
    if use_context:
        pa, swaps = anotar.align_labels(best_p.copy(), N)
        if swaps > 0:
            p2, T2, ll2 = anotar.em_batched(N, pa[None], anneal=False,
                                            iters=200, T_init=best_T)
            if float(ll2[0]) > best_ll:
                best_p, best_T, best_ll = p2[0], T2[0], float(ll2[0])
    p_q, T_q, nbytes = anotar.quantize(best_p, best_T)
    return p_q, T_q, nbytes

def pair_dist(p_q, T_q, use_context):
    """Distribucion sobre clase de nivel 1 para cada pareja y contexto,
    solo desde el artefacto cuantizado. Devuelve [z,x,y,c]."""
    nctx = p_q.shape[0]
    out = np.zeros((2, N_SYM, N_SYM, N_VAL))
    for z in range(2):
        zz = z if use_context else 0
        # U[x,a,c] = sum_b p[y? no: T[a,b,c] p[zz,x,a] -> por x,a,c
        U = np.einsum('xa,abc->xbc', p_q[zz], T_q)          # [x,b,c]
        out[z] = np.einsum('xbc,yb->xyc', U, p_q[zz])       # [x,y,c]
    return out

def learn_level2(dist, life2):
    """Tabla clase x clase -> distribucion final, conteos ponderados,
    suavizado 0,1, artefacto top-2 cuantizado 4 bits (288 B)."""
    counts = np.full((N_VAL, N_VAL, N_VAL), 0.1)
    for (x, y), (u, w), z, c in life2:
        counts[:, :, c] += np.outer(dist[z, x, y], dist[z, u, w])
    S = counts / counts.sum(axis=2, keepdims=True)
    S_q = np.zeros_like(S)
    for a in range(N_VAL):
        for b in range(N_VAL):
            top = np.argsort(-S[a, b])[:2]
            wt = np.round(S[a, b][top] * 15) / 15
            if wt.sum() > 1: wt = wt / wt.sum()
            rest = max(0.0, 1 - wt.sum())
            S_q[a, b, :] = rest / (N_VAL - 2)
            S_q[a, b, top] = wt
    return S_q, N_VAL * N_VAL * 2

def pred_soft(dist, S_q):
    def fn(p, q, z):
        score = np.einsum('a,b,abc->c', dist[z, p[0], p[1]],
                          dist[z, q[0], q[1]], S_q)
        return int(np.argmax(score))
    return fn

def hard_codes(life1):
    rc = defaultdict(lambda: defaultdict(Counter))
    for x, y, z, c in life1: rc[x][y][c] += 1
    rows = {x: {y: majority(rc[x][y]) for y in rc[x]} for x in rc}
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x + 1, N_SYM):
            shared = set(rows.get(x, {})) & set(rows.get(xp, {}))
            if len(shared) >= 3 and sum(rows[x][y] == rows[xp][y]
                                         for y in shared) / len(shared) >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM): groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members: code_of[s] = i
    return code_of, len(groups)

def run_level(seed, level, values, held1, train_pairs):
    kind, q = level["kind"], level.get("q", 0.0)
    rng = np.random.default_rng(seed * 100 + level["level_idx"])
    v2 = np.array([(values[s] + 1 + rng.integers(N_VAL - 1)) % N_VAL
                   for s in range(N_SYM)])
    if kind == "context":
        poly = np.zeros(N_SYM, bool)
        poly[rng.permutation(N_SYM)[:int(level["poly_frac"] * N_SYM)]] = True
    else:
        poly = np.ones(N_SYM, bool)
    def draw_value(s, z):
        if kind == "partial":
            return int(v2[s]) if rng.random() < q else int(values[s])
        return int(v2[s]) if (z == 1 and poly[s]) else int(values[s])
    def true_value(s, z):
        return int(v2[s]) if (kind == "context" and z == 1 and poly[s]) else int(values[s])
    life1 = []
    for _ in range(LIFE1):
        x, y = map(int, train_pairs[rng.integers(len(train_pairs))])
        z = int(rng.integers(2)) if kind == "context" else 0
        c = (draw_value(x, z) + draw_value(y, z)) % N_VAL
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life1.append((x, y, z, c))
    life2, lived2 = [], set()
    for _ in range(LIFE2):
        p = tuple(map(int, train_pairs[rng.integers(len(train_pairs))]))
        qq = tuple(map(int, train_pairs[rng.integers(len(train_pairs))]))
        z = int(rng.integers(2)) if kind == "context" else 0
        a = (draw_value(p[0], z) + draw_value(p[1], z)) % N_VAL
        b = (draw_value(qq[0], z) + draw_value(qq[1], z)) % N_VAL
        c = (a + 2 * b) % N_VAL
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life2.append((p, qq, z, c)); lived2.add((p, qq))
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    held2 = []
    while len(held2) < HELD2:
        p = pairs[rng.integers(len(pairs))]; qq = pairs[rng.integers(len(pairs))]
        if (p, qq) not in lived2: held2.append((p, qq))

    g2 = majority(Counter(c for *_, c in life2))
    g1 = majority(Counter(c for *_, c in life1))
    # A tabla concreta
    tabA_c = defaultdict(Counter)
    for p, qq, z, c in life2: tabA_c[(p, qq)][c] += 1
    tabA = {k: majority(v) for k, v in tabA_c.items()}
    pred_A = lambda p, qq, z: tabA.get((p, qq), g2)
    bytes_A = HEADER + math.ceil(len(tabA) * (4 * 6 + 4) / 8)

    use_ctx = kind == "context"
    # C candidato
    N1 = anotar.counts_tensor(life1, 2 if use_ctx else 1)
    p_q, T_q, bytes_l1 = b5_artefact(N1, use_ctx, seed, level["level_idx"])
    dist = pair_dist(p_q, T_q, use_ctx)
    S_q, bytes_l2 = learn_level2(dist, life2)
    pred_C = pred_soft(dist, S_q)
    bytes_C = bytes_l1 + bytes_l2
    arms = {"A_tabla": pred_A, "C_escalera_borrosa": pred_C,
            "constante": lambda p, qq, z: g2, "pieza_apagada": pred_A}
    meta = {"bytes_A": bytes_A, "bytes_C": bytes_C,
            "bytes_C_nivel1": bytes_l1, "bytes_C_nivel2": bytes_l2}
    if use_ctx:
        p_s, T_s, bytes_s1 = b5_artefact(
            anotar.counts_tensor(life1, 1), False, seed, level["level_idx"])
        dist_s = pair_dist(p_s, T_s, False)
        S_s, _ = learn_level2(dist_s, life2)
        arms["C_sin_contexto"] = pred_soft(dist_s, S_s)
        meta["bytes_C_sin_contexto"] = bytes_s1 + bytes_l2
    # H escalera dura
    code_of, n_codes = hard_codes(life1)
    ct_c = defaultdict(Counter)
    for x, y, z, c in life1: ct_c[(code_of[x], code_of[y])][c] += 1
    ct = {k: majority(v) for k, v in ct_c.items()}
    red_H = lambda p: ct.get((code_of[p[0]], code_of[p[1]]), g1)
    # E sin nivel 1
    tab1_c = defaultdict(Counter)
    for x, y, z, c in life1: tab1_c[(x, y)][c] += 1
    tab1 = {k: majority(v) for k, v in tab1_c.items()}
    red_E = lambda p: tab1.get(p, g1)
    def hard_level2(red):
        counts = defaultdict(Counter)
        for p, qq, z, c in life2: counts[(red(p), red(qq))][c] += 1
        lt = {k: majority(v) for k, v in counts.items()}
        return lambda p, qq, z: lt.get((red(p), red(qq)), g2)
    arms["H_escalera_dura"] = hard_level2(red_H)
    arms["E_sin_nivel1"] = hard_level2(red_E)
    bits_code = max(1, int(np.ceil(np.log2(max(n_codes, 2)))))
    meta["bytes_H"] = (HEADER + math.ceil(N_SYM * bits_code / 8)
                       + math.ceil(n_codes * n_codes * 4 / 8)
                       + math.ceil(N_VAL * N_VAL * 4 / 8))
    meta["bytes_E"] = (HEADER + math.ceil(len(tab1) * (2 * 6 + 4) / 8)
                       + math.ceil(N_VAL * N_VAL * 4 / 8))
    meta["n_codes_H"] = n_codes
    # techo / estructura dada
    if kind == "partial":
        def oracle_dist(p, qq):
            d = np.zeros(N_VAL)
            syms = [p[0], p[1], qq[0], qq[1]]
            for mask in range(16):
                prob, vals = 1.0, []
                for i, s in enumerate(syms):
                    sec = (mask >> i) & 1
                    prob *= q if sec else (1 - q)
                    vals.append(v2[s] if sec else values[s])
                a = (vals[0] + vals[1]) % N_VAL
                b = (vals[2] + vals[3]) % N_VAL
                d[(a + 2 * b) % N_VAL] += prob
            return d
        ceiling = float(np.mean([oracle_dist(p, qq).max() for p, qq in held2]))
        arms["techo_oraculo"] = lambda p, qq, z: int(np.argmax(oracle_dist(p, qq)))
    else:
        ceiling = None
        gc = defaultdict(Counter)
        for x, y, z, c in life1:
            gc[(true_value(x, z), true_value(y, z))][c] += 1
        gt = {k: majority(v) for k, v in gc.items()}
        def red_D(p, z): return gt.get((true_value(p[0], z),
                                         true_value(p[1], z)), g1)
        counts = defaultdict(Counter)
        for p, qq, z, c in life2: counts[(red_D(p, z), red_D(qq, z))][c] += 1
        lt = {k: majority(v) for k, v in counts.items()}
        arms["estructura_dada"] = lambda p, qq, z: lt.get(
            (red_D(p, z), red_D(qq, z)), g2)
    meta["ceiling_oracle"] = ceiling
    # revuelto en C2 y Q25
    if level["name"] in ("C2", "Q25"):
        rng_s = np.random.default_rng(seed * 77 + level["level_idx"])
        cs1 = [c for *_, c in life1]; rng_s.shuffle(cs1)
        life1_sh = [(x, y, z, cs1[i]) for i, (x, y, z, _) in enumerate(life1)]
        cs2 = [c for *_, c in life2]; rng_s.shuffle(cs2)
        life2_sh = [(p, qq, z, cs2[i]) for i, (p, qq, z, _) in enumerate(life2)]
        p_r, T_r, _ = b5_artefact(
            anotar.counts_tensor(life1_sh, 2 if use_ctx else 1),
            use_ctx, seed, level["level_idx"])
        dist_r = pair_dist(p_r, T_r, use_ctx)
        S_r, _ = learn_level2(dist_r, life2_sh)
        arms["revuelto_C"] = pred_soft(dist_r, S_r)
    # evaluacion
    out = {}
    for name, fn in arms.items():
        if kind == "partial":
            acc = float(np.mean([oracle_dist(p, qq)[fn(p, qq, 0)]
                                 for p, qq in held2]))
        else:
            correct = 0
            for p, qq in held2:
                for z in (0, 1):
                    a = (true_value(p[0], z) + true_value(p[1], z)) % N_VAL
                    b = (true_value(qq[0], z) + true_value(qq[1], z)) % N_VAL
                    correct += fn(p, qq, z) == (a + 2 * b) % N_VAL
            acc = correct / (len(held2) * 2)
        out[name] = {"accuracy": acc, "pains_per100": 100 * (1 - acc)}
    # no-regresion nivel 1 del candidato (argmax de la distribucion)
    if kind == "partial":
        def od1(x, y):
            d = np.zeros(N_VAL)
            for vx, px in [(values[x], 1 - q), (v2[x], q)]:
                for vy, py in [(values[y], 1 - q), (v2[y], q)]:
                    d[int((vx + vy) % N_VAL)] += px * py
            return d
        acc1 = float(np.mean([od1(x, y)[int(np.argmax(dist[0, x, y]))]
                              for x, y in held1]))
    else:
        correct = sum(int(np.argmax(dist[z, x, y])) ==
                      (true_value(x, z) + true_value(y, z)) % N_VAL
                      for x, y in held1 for z in (0, 1))
        acc1 = correct / (len(held1) * 2)
    out["C_nivel1"] = {"accuracy": acc1, "pains_per100": 100 * (1 - acc1)}
    out["_meta"] = meta
    return out

def main():
    t0 = time.time()
    cells = {lv["name"]: [] for lv in LEVELS}
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
        pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
        idx = rng.permutation(len(pairs))
        held1 = [pairs[i] for i in idx[:len(pairs) // 4]]
        train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
        for lv in LEVELS:
            cells[lv["name"]].append(run_level(seed, lv, values, held1,
                                               train_pairs))
        print(f"seed {seed} done {time.time()-t0:.1f}s", flush=True)
        with open(os.path.join(HERE, "checkpoint.json"), "w") as f:
            json.dump({"seeds_done": seed + 1}, f)
    agg = {}
    for name, runs in cells.items():
        agg[name] = {"arms": {}, "meta_mean": {}}
        for a in [k for k in runs[0] if not k.startswith("_")]:
            acc = [r[a]["accuracy"] for r in runs]
            agg[name]["arms"][a] = {
                "accuracy_mean": float(np.mean(acc)),
                "accuracy_min": float(np.min(acc)),
                "pains_per100": float(np.mean([r[a]["pains_per100"]
                                               for r in runs]))}
        for k in runs[0]["_meta"]:
            vals = [r["_meta"][k] for r in runs if r["_meta"][k] is not None]
            agg[name]["meta_mean"][k] = float(np.mean(vals)) if vals else None
    def acc(cell, arm): return agg[cell]["arms"][arm]["accuracy_mean"]
    def ceil(cell): return agg[cell]["meta_mean"]["ceiling_oracle"]
    controls = (
        all(acc(c, "constante") <= 0.25 for c in agg)
        and acc("C2", "revuelto_C") <= 0.25 and acc("Q25", "revuelto_C") <= 0.25
        and all(r["pieza_apagada"]["accuracy"] == r["A_tabla"]["accuracy"]
                for runs in cells.values() for r in runs)
        and all(acc(c, "estructura_dada") >= 0.90 for c in ("C1", "C2")))
    gate = {
        "1_L0_C>=0.90": acc("L0", "C_escalera_borrosa") >= 0.90,
        "2_contexto_C1>=0.85_C2>=0.85_C2_sinctx+0.15_C2_H+0.20":
            acc("C1", "C_escalera_borrosa") >= 0.85
            and acc("C2", "C_escalera_borrosa") >= 0.85
            and acc("C2", "C_escalera_borrosa") >= acc("C2", "C_sin_contexto") + 0.15
            and acc("C2", "C_escalera_borrosa") >= acc("C2", "H_escalera_dura") + 0.20,
        "3_invisible_Q10>=techo-0.10_Q25>=techo-0.15":
            acc("Q10", "C_escalera_borrosa") >= ceil("Q10") - 0.10
            and acc("Q25", "C_escalera_borrosa") >= ceil("Q25") - 0.15,
        "4_bytes_y_dolores":
            all(agg[c]["meta_mean"]["bytes_C"] <= 4096
                and agg[c]["meta_mean"]["bytes_C"] <= agg[c]["meta_mean"]["bytes_A"] / 2
                for c in agg)
            and all(agg[c]["arms"]["C_escalera_borrosa"]["pains_per100"] <= 15
                    for c in ("L0", "C1", "C2"))
            and agg["Q25"]["arms"]["C_escalera_borrosa"]["pains_per100"]
                <= 100 * (1 - ceil("Q25")) + 15,
        "5_controles_y_E":
            controls and acc("L0", "C_escalera_borrosa")
            >= acc("L0", "E_sin_nivel1") + 0.20,
    }
    if all(gate.values()): verdict = "POSITIVO"
    elif (acc("L0", "C_escalera_borrosa") >= 0.90 and controls
          and (acc("C2", "C_escalera_borrosa") >= 0.70
               or acc("Q10", "C_escalera_borrosa") >= ceil("Q10") - 0.15)):
        verdict = "PARCIAL"
    else: verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "cells": agg, "gate": gate,
               "verdict": verdict, "cpu_seconds": time.time() - t0}
    print(json.dumps(results, indent=2))
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
