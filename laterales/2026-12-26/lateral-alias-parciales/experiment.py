"""Lateral alias parciales/contexto: tabla vs relacion vs simbolo duro
vs simbolo suave (EM, codigos probabilisticos, asignacion por contexto).
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE, NOISE, SEEDS, K = 48, 12, 1200, 0.05, 20, 16
HEADER = 16
LEVELS = [
    {"name": "L0_exacto", "kind": "exact", "q": 0.0},
    {"name": "L1_q010", "kind": "partial", "q": 0.10},
    {"name": "L2_q025", "kind": "partial", "q": 0.25},
    {"name": "L3_q040", "kind": "partial", "q": 0.40},
    {"name": "C1_contexto_mitad", "kind": "context", "poly_frac": 0.5},
    {"name": "C2_contexto_fuerte", "kind": "context", "poly_frac": 1.0},
]

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

# ---------- B4: EM de codigos suaves ----------
def em_fit(life, nctx, init_p_list, rng, iters=200):
    """life: lista (x,y,z,c). p[z,s,a], T[a,b,c]. Devuelve mejor por loglik."""
    N = np.zeros((nctx, N_SYM, N_SYM, N_VAL))
    for x, y, z, c in life:
        N[z if nctx > 1 else 0, x, y, c] += 1
    best = None
    for init_p in init_p_list:
        p = init_p.copy()
        # T inicial desde asignacion dura de p
        hard = p.argmax(axis=2)  # [z,s]
        T = np.full((K, K, N_VAL), 0.5)
        for x, y, z, c in life:
            zz = z if nctx > 1 else 0
            T[hard[zz, x], hard[zz, y], c] += 1
        T /= T.sum(axis=2, keepdims=True)
        prev_ll = -np.inf
        for _ in range(iters):
            # mismas ecuaciones EM, con matmuls (einsum sin optimizar era lento)
            U = np.tensordot(p, T, axes=([2], [0]))          # [z,x,b,c]
            U2 = U.transpose(0, 3, 1, 2)                     # [z,c,x,b]
            denom = np.matmul(U2, p[:, None].transpose(0, 1, 3, 2))
            denom = np.maximum(denom.transpose(0, 2, 3, 1), 1e-300)  # [z,x,y,c]
            ll = float(np.sum(N * np.log(denom)))
            W = np.where(N > 0, N / denom, 0.0)
            W2 = W.transpose(0, 3, 1, 2)                     # [z,c,x,y]
            V = np.tensordot(p, T, axes=([2], [1]))          # [z,y,a,c]
            px_up = p * np.matmul(W2, V.transpose(0, 3, 1, 2)).sum(axis=1)
            py_up = p * np.matmul(W2.transpose(0, 1, 3, 2), U2).sum(axis=1)
            p_new = px_up + py_up + 0.05
            p_new /= p_new.sum(axis=2, keepdims=True)
            Q = np.matmul(W2, p[:, None]).transpose(0, 2, 3, 1)  # [z,x,b,c]
            H = np.tensordot(Q, p, axes=([0, 1], [0, 1])).transpose(2, 0, 1)
            T_new = T * H + 0.05
            T_new /= T_new.sum(axis=2, keepdims=True)
            p, T = p_new, T_new
            if abs(ll - prev_ll) < 1e-7 * (abs(ll) + 1):
                prev_ll = ll
                break
            prev_ll = ll
        if best is None or prev_ll > best[0]:
            best = (prev_ll, p, T)
    return best[1], best[2], best[0]

def quantize_b4(p, T):
    """Artefacto top-2 cuantizado 4 bits; prediccion usa solo el artefacto."""
    nctx = p.shape[0]
    p_q = np.zeros_like(p)
    for z in range(nctx):
        for s in range(N_SYM):
            top = np.argsort(-p[z, s])[:2]
            w = np.maximum(np.round(p[z, s][top] * 15) / 15, 1/15)
            p_q[z, s, top] = w / w.sum()
    T_q = np.zeros_like(T)
    for a in range(K):
        for b in range(K):
            top = np.argsort(-T[a, b])[:2]
            w = np.round(T[a, b][top] * 15) / 15
            if w.sum() > 1:
                w = w / w.sum()
            rest = max(0.0, 1 - w.sum())
            T_q[a, b, :] = rest / (N_VAL - 2)
            T_q[a, b, top] = w
    nbytes = HEADER + nctx * N_SYM * 2 + K * K * 2
    return p_q, T_q, nbytes

def b4_predictor(life, rows_z0, use_context, seed, level_idx):
    nctx = 2 if use_context else 1
    # init 1: agrupacion de filas (contexto 0 si hay contexto) umbral 25%
    rows = rows_z0
    def agree(x, xp):
        shared = set(rows[x]) & set(rows[xp])
        if len(shared) < 3:
            return None
        return sum(rows[x][y] == rows[xp][y] for y in shared) / len(shared)
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x + 1, N_SYM):
            a = agree(x, xp)
            if a is not None and a >= 0.25:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM):
        groups[find(s)].append(s)
    glist = sorted(groups.values(), key=lambda m: -len(m))
    p0 = np.full((nctx, N_SYM, K), 0.1 / K)
    for gi, members in enumerate(glist[:K]):
        for s in members:
            p0[:, s, gi] += 0.9
    for members in glist[K:]:
        for s in members:
            p0[:, s, :] = 1.0 / K
    p0 /= p0.sum(axis=2, keepdims=True)
    inits = [p0]
    rng = np.random.default_rng(seed * 1000 + level_idx * 10 + (0 if use_context else 5))
    for _ in range(2):  # 2 reinicios aleatorios declarados
        pr = rng.dirichlet(np.full(K, 0.3), size=(nctx, N_SYM))
        inits.append(pr)
    p, T, ll = em_fit(life, nctx, inits, rng)
    p_q, T_q, nbytes = quantize_b4(p, T)
    def pred(x, y, z):
        zz = z if use_context else 0
        score = np.einsum('a,b,abc->c', p_q[zz, x], p_q[zz, y], T_q)
        return int(np.argmax(score))
    return pred, nbytes, ll

# ---------- un nivel, una semilla ----------
def run_level(seed, level_idx, level, values, held, train_pairs):
    kind, q = level["kind"], level.get("q", 0.0)
    if kind == "exact":
        rng = np.random.default_rng(seed)  # reproduce la lateral anterior
        _ = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(_)
        rng.permutation(N_SYM * N_SYM)
        v2 = values.copy(); poly = np.zeros(N_SYM, bool)
        life = []
        for _ in range(LIFE):
            x, y = train_pairs[rng.integers(len(train_pairs))]
            c = int((values[x] + values[y]) % N_VAL)
            if rng.random() < NOISE:
                c = int(rng.integers(N_VAL))
            life.append((int(x), int(y), 0, c))
    else:
        rng = np.random.default_rng(seed * 100 + level_idx)
        v2 = np.array([(values[s] + 1 + rng.integers(N_VAL - 1)) % N_VAL
                       for s in range(N_SYM)])
        if kind == "context":
            n_poly = int(level["poly_frac"] * N_SYM)
            poly = np.zeros(N_SYM, bool)
            poly[rng.permutation(N_SYM)[:n_poly]] = True
        else:
            poly = np.ones(N_SYM, bool)
        life = []
        for _ in range(LIFE):
            x, y = train_pairs[rng.integers(len(train_pairs))]
            x, y = int(x), int(y)
            z = int(rng.integers(2)) if kind == "context" else 0
            if kind == "partial":
                vx = v2[x] if rng.random() < q else values[x]
                vy = v2[y] if rng.random() < q else values[y]
            else:
                vx = v2[x] if (z == 1 and poly[x]) else values[x]
                vy = v2[y] if (z == 1 and poly[y]) else values[y]
            c = int((vx + vy) % N_VAL)
            if rng.random() < NOISE:
                c = int(rng.integers(N_VAL))
            life.append((x, y, z, c))

    def true_value(s, z):
        return int(v2[s]) if (kind == "context" and z == 1 and poly[s]) else int(values[s])

    # tabla / filas ignorando contexto (A, B2, B3 anteriores sin cambios)
    table = defaultdict(Counter); row_counts = defaultdict(lambda: defaultdict(Counter))
    row_counts_z0 = defaultdict(lambda: defaultdict(Counter)); global_c = Counter()
    for x, y, z, c in life:
        table[(x, y)][c] += 1; row_counts[x][y][c] += 1; global_c[c] += 1
        if z == 0:
            row_counts_z0[x][y][c] += 1
    def rows_of(rc):
        return {x: {y: majority(rc[x][y]) for y in rc[x]} for x in rc}
    rows = rows_of(row_counts)
    rows_z0 = rows_of(row_counts_z0) if kind == "context" else rows
    g = majority(global_c)
    table_pred = {p: majority(cnt) for p, cnt in table.items()}

    def agree(x, xp):
        shared = set(rows.get(x, {})) & set(rows.get(xp, {}))
        if len(shared) < 3:
            return None
        return sum(rows[x][y] == rows[xp][y] for y in shared) / len(shared)

    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x + 1, N_SYM):
            a = agree(x, xp)
            if a is not None and a >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM):
        groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members:
            code_of[s] = i
    n_codes = len(groups)
    ct_counts = defaultdict(Counter)
    for x, y, z, c in life:
        ct_counts[(code_of[x], code_of[y])][c] += 1
    code_table = {p: majority(cnt) for p, cnt in ct_counts.items()}

    # estructura dada / techo
    if kind == "partial":
        def oracle_dist(x, y):
            d = np.zeros(N_VAL)
            for vx, px in [(values[x], 1 - q), (v2[x], q)]:
                for vy, py in [(values[y], 1 - q), (v2[y], q)]:
                    d[int((vx + vy) % N_VAL)] += px * py
            return d
        ceiling = float(np.mean([oracle_dist(x, y).max() for x, y in held]))
        pred_given = lambda x, y, z: int(np.argmax(oracle_dist(x, y)))
        bytes_given = HEADER + 48 + 1
    else:
        given_counts = defaultdict(Counter)
        for x, y, z, c in life:
            given_counts[(true_value(x, z), true_value(y, z))][c] += 1
        given_table = {p: majority(cnt) for p, cnt in given_counts.items()}
        pred_given = lambda x, y, z: given_table.get(
            (true_value(x, z), true_value(y, z)), g)
        ceiling = None
        nctx_g = 2 if kind == "context" else 1
        bytes_given = HEADER + int(np.ceil(N_SYM * nctx_g * 4 / 8)) + int(np.ceil(N_VAL * N_VAL * 4 / 8))

    def pred_A(x, y, z):
        return table_pred.get((x, y), g)
    def pred_B2(x, y, z):
        if (x, y) in table_pred:
            return table_pred[(x, y)]
        best, best_a = None, 0.70
        for xp in range(N_SYM):
            if xp == x or (xp, y) not in table_pred:
                continue
            a = agree(x, xp)
            if a is not None and a >= best_a:
                best, best_a = xp, a
        return table_pred[(best, y)] if best is not None else g
    def pred_B3(x, y, z):
        return code_table.get((code_of[x], code_of[y]), g)

    pred_B4, bytes_B4, _ = b4_predictor(life, rows_z0, kind == "context", seed, level_idx)
    arms = {"A_tabla": pred_A, "B2_relacion": pred_B2, "B3_simbolo_duro": pred_B3,
            "B4_simbolo_suave": pred_B4, "constante": lambda x, y, z: g,
            "estructura_dada": pred_given, "pieza_apagada": pred_A}
    extra = {}
    if kind == "context":
        pred_B4nc, bytes_B4nc, _ = b4_predictor(life, rows, False, seed, level_idx)
        arms["B4_sin_contexto"] = pred_B4nc
        extra["bytes_B4_sin_contexto"] = bytes_B4nc
    if level["name"] in ("L0_exacto", "C2_contexto_fuerte"):
        rng_s = np.random.default_rng(seed * 77 + level_idx)
        cs = [c for _, _, _, c in life]; rng_s.shuffle(cs)
        life_sh = [(x, y, z, cs[i]) for i, (x, y, z, _) in enumerate(life)]
        rc_sh = defaultdict(lambda: defaultdict(Counter))
        for x, y, z, c in life_sh:
            if z == 0:
                rc_sh[x][y][c] += 1
        rows_sh = rows_of(rc_sh) if kind == "context" else rows_of(
            {x: rc_sh[x] for x in rc_sh})
        if kind != "context":
            rc_all = defaultdict(lambda: defaultdict(Counter))
            for x, y, z, c in life_sh:
                rc_all[x][y][c] += 1
            rows_sh = rows_of(rc_all)
        pred_rev, _, _ = b4_predictor(life_sh, rows_sh, kind == "context", seed, level_idx)
        arms["revuelto_B4"] = pred_rev

    # evaluacion held-out
    out = {}
    contexts = [0, 1] if kind == "context" else [0]
    for name, fn in arms.items():
        if kind == "partial":
            acc = float(np.mean([oracle_dist(x, y)[fn(x, y, 0)] for x, y in held]))
        else:
            correct = sum(fn(x, y, z) == (true_value(x, z) + true_value(y, z)) % N_VAL
                          for x, y in held for z in contexts)
            acc = correct / (len(held) * len(contexts))
        out[name] = {"accuracy": acc, "pains_per100": 100 * (1 - acc)}
    bits_code = max(1, int(np.ceil(np.log2(max(n_codes, 2)))))
    out["_meta"] = {
        "bytes_A": HEADER + 2 * len(table_pred),
        "bytes_B2": HEADER + 2 * len(table_pred),
        "bytes_B3": HEADER + int(np.ceil(N_SYM * bits_code / 8)) + int(np.ceil(n_codes * n_codes * 4 / 8)),
        "bytes_B4": bytes_B4, "bytes_estructura_dada": bytes_given,
        "n_codes_B3": n_codes, "ceiling_oracle": ceiling,
        "experiences": LIFE, "held_out_pairs": len(held),
        **extra}
    return out

def main():
    t0 = time.time()
    per_level = {lv["name"]: [] for lv in LEVELS}
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
        rng.shuffle(values)
        pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
        idx = rng.permutation(len(pairs))
        held = [pairs[i] for i in idx[:len(pairs) // 4]]
        train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
        for li, lv in enumerate(LEVELS):
            per_level[lv["name"]].append(
                run_level(seed, li, lv, values, held, train_pairs))
    agg = {}
    for name, runs in per_level.items():
        arm_names = [k for k in runs[0] if not k.startswith("_")]
        agg[name] = {"arms": {}, "meta_mean": {}}
        for a in arm_names:
            acc = [r[a]["accuracy"] for r in runs]
            agg[name]["arms"][a] = {
                "accuracy_mean": float(np.mean(acc)),
                "accuracy_min": float(np.min(acc)),
                "pains_per100": float(np.mean([r[a]["pains_per100"] for r in runs]))}
        for k in runs[0]["_meta"]:
            vals = [r["_meta"][k] for r in runs if r["_meta"][k] is not None]
            agg[name]["meta_mean"][k] = float(np.mean(vals)) if vals else None
    def acc(lv, arm):
        return agg[lv]["arms"][arm]["accuracy_mean"]
    ceil = {lv: agg[lv]["meta_mean"]["ceiling_oracle"] for lv in agg}
    gate = {
        "1_ancla_L0_B4>=0.90_y_B3>=0.90":
            acc("L0_exacto", "B4_simbolo_suave") >= 0.90 and acc("L0_exacto", "B3_simbolo_duro") >= 0.90,
        "2_L1_B4>=techo-0.05":
            acc("L1_q010", "B4_simbolo_suave") >= ceil["L1_q010"] - 0.05,
        "3_L2_B4>=techo-0.07_y_B3+0.20":
            acc("L2_q025", "B4_simbolo_suave") >= ceil["L2_q025"] - 0.07 and
            acc("L2_q025", "B4_simbolo_suave") >= acc("L2_q025", "B3_simbolo_duro") + 0.20,
        "4_C1_C2_B4>=0.90_C2_B3+0.20_sinctx+0.15":
            acc("C1_contexto_mitad", "B4_simbolo_suave") >= 0.90 and
            acc("C2_contexto_fuerte", "B4_simbolo_suave") >= 0.90 and
            acc("C2_contexto_fuerte", "B4_simbolo_suave") >= acc("C2_contexto_fuerte", "B3_simbolo_duro") + 0.20 and
            acc("C2_contexto_fuerte", "B4_simbolo_suave") >= acc("C2_contexto_fuerte", "B4_sin_contexto") + 0.15,
        "5_bytes_B4<=4096_y<=A/2_y_dolores":
            all(agg[lv]["meta_mean"]["bytes_B4"] <= 4096 and
                agg[lv]["meta_mean"]["bytes_B4"] <= agg[lv]["meta_mean"]["bytes_A"] / 2
                for lv in agg) and
            all(agg[lv]["arms"]["B4_simbolo_suave"]["pains_per100"] <= 10
                for lv in ["L0_exacto", "C1_contexto_mitad", "C2_contexto_fuerte"]) and
            all(agg[lv]["arms"]["B4_simbolo_suave"]["pains_per100"] <=
                100 * (1 - ceil[lv]) + 7 for lv in ["L1_q010", "L2_q025"]),
        "6_controles":
            all(acc(lv, "constante") <= 0.25 for lv in agg) and
            acc("L0_exacto", "revuelto_B4") <= 0.25 and
            acc("C2_contexto_fuerte", "revuelto_B4") <= 0.25 and
            all(r["pieza_apagada"]["accuracy"] == r["A_tabla"]["accuracy"]
                for runs in per_level.values() for r in runs) and
            all(acc(lv, "estructura_dada") >= 0.90
                for lv in ["L0_exacto", "C1_contexto_mitad", "C2_contexto_fuerte"]),
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif (acc("L0_exacto", "B4_simbolo_suave") >= 0.90 and
          (acc("L2_q025", "B4_simbolo_suave") >= ceil["L2_q025"] - 0.15 or
           acc("C2_contexto_fuerte", "B4_simbolo_suave") >= 0.80)):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "levels": agg, "gate": gate, "verdict": verdict,
               "cpu_seconds": time.time() - t0}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
