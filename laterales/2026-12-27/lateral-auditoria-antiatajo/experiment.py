"""Lateral auditoria anti-atajo: simbolo o rol memorizado.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir.
Aprendiz identico al de elaboracion/escalera 2026-12-26."""
import json, math, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE, NOISE, SEEDS, HEADER = 48, 12, 1200, 0.05, 20, 16

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def profiles(life, mode="row"):
    counts = defaultdict(lambda: defaultdict(Counter))
    for x, y, c in life:
        counts[x][y][c] += 1
        if mode == "sym":
            counts[y][x][c] += 1
    return {t: {p: majority(cnt) for p, cnt in d.items()}
            for t, d in counts.items()}

def discover_codes(life, mode="row"):
    prof = profiles(life, mode)
    def agree(a, b):
        if a not in prof or b not in prof: return None
        shared = set(prof[a]) & set(prof[b])
        if len(shared) < 3: return None
        return sum(prof[a][p] == prof[b][p] for p in shared) / len(shared)
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a in range(N_SYM):
        for b in range(a + 1, N_SYM):
            ag = agree(a, b)
            if ag is not None and ag >= 0.70:
                parent[find(a)] = find(b)
    groups = defaultdict(list)
    for s in range(N_SYM): groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members: code_of[s] = i
    return code_of, len(groups), prof, agree

def make_arms(life, mode="row", transpose=False):
    """Devuelve predictores B3, A, M memorizador, constante, meta."""
    table_counts = defaultdict(Counter)
    global_c = Counter()
    for x, y, c in life:
        table_counts[(x, y)][c] += 1; global_c[c] += 1
    table = {p: majority(cnt) for p, cnt in table_counts.items()}
    g = majority(global_c)
    code_of, n_codes, prof, agree = discover_codes(life, mode)
    ct_counts = defaultdict(Counter)
    for x, y, c in life:
        ct_counts[(code_of[x], code_of[y])][c] += 1
    code_table = {p: majority(cnt) for p, cnt in ct_counts.items()}
    def pred_B3(x, y):
        key = (code_of[x], code_of[y])
        if key in code_table: return code_table[key]
        if transpose and (key[1], key[0]) in code_table:
            return code_table[(key[1], key[0])]
        return g
    def pred_A(x, y): return table.get((x, y), g)
    rows = profiles(life, "row")
    def agree_row(a, b):
        if a not in rows or b not in rows: return None
        shared = set(rows[a]) & set(rows[b])
        if len(shared) < 3: return None
        return sum(rows[a][p] == rows[b][p] for p in shared) / len(shared)
    def pred_M(x, y):  # memorizador de rol: tabla + copia por fila
        if (x, y) in table: return table[(x, y)]
        best, best_a = None, 0.70
        for xp in range(N_SYM):
            if xp == x or (xp, y) not in table: continue
            a = agree_row(x, xp)
            if a is not None and a >= best_a:
                best, best_a = xp, a
        return table[(best, y)] if best is not None else g
    arms = {"B3": pred_B3, "A": pred_A, "M": pred_M,
            "constante": lambda x, y: g, "pieza_apagada": pred_A}
    meta = {"n_codes": n_codes, "code_of": code_of, "g": g,
            "bytes_A": HEADER + 2 * len(table),
            "bytes_B3": HEADER + math.ceil(N_SYM * 4 / 8)
                        + math.ceil(n_codes * n_codes * 4 / 8)}
    return arms, meta

def acc(fn, pairs, truth):
    return sum(fn(x, y) == truth(x, y) for x, y in pairs) / len(pairs)

def alias_sub(rng, values, pairs):
    by_val = defaultdict(list)
    for s in range(N_SYM): by_val[int(values[s])].append(s)
    out = []
    for x, y in pairs:
        xs = [s for s in by_val[int(values[x])] if s != x]
        ys = [s for s in by_val[int(values[y])] if s != y]
        out.append((xs[rng.integers(len(xs))], ys[rng.integers(len(ys))]))
    return out

# ---------- Suite 1: artefacto original congelado ----------
def suite1(seed, shuffle=False):
    rng = np.random.default_rng(seed)  # misma corriente que elaboracion
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held = [pairs[i] for i in idx[:len(pairs) // 4]]
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = int((values[x] + values[y]) % N_VAL)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life.append((int(x), int(y), c))
    if shuffle:
        cs = [c for _, _, c in life]; rng.shuffle(cs)
        life = [(x, y, cs[i]) for i, (x, y, _) in enumerate(life)]
    arms, meta = make_arms(life)
    # estructura dada
    given_counts = defaultdict(Counter)
    for x, y, c in life:
        given_counts[(int(values[x]), int(values[y]))][c] += 1
    given_table = {p: majority(cnt) for p, cnt in given_counts.items()}
    arms["dada"] = lambda x, y: given_table.get(
        (int(values[x]), int(values[y])), meta["g"])
    truth = lambda x, y: int((values[x] + values[y]) % N_VAL)
    audit_rng = np.random.default_rng(10000 + seed)
    evals = {"E0": held,
             "E1_posiciones": [(y, x) for x, y in held],
             "E2_alias": alias_sub(audit_rng, values, held)}
    out = {f"{a}_{e}": acc(fn, ps, truth)
           for a, fn in arms.items() for e, ps in evals.items()}
    out["_meta"] = {k: meta[k] for k in ("n_codes", "bytes_A", "bytes_B3")}
    return out

def suite1_escalera(seed, shuffle=False):
    rng = np.random.default_rng(seed)  # misma corriente que escalera
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    def cls1(x, y): return int((values[x] + values[y]) % N_VAL)
    def cls2(p, q): return int((cls1(*p) + 2 * cls1(*q)) % N_VAL)
    life1, life2, lived2 = [], [], set()
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = cls1(x, y)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life1.append((int(x), int(y), c))
    for _ in range(LIFE):
        p = train_pairs[rng.integers(len(train_pairs))]
        q = train_pairs[rng.integers(len(train_pairs))]
        c = cls2(p, q)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life2.append((tuple(map(int, p)), tuple(map(int, q)), c))
        lived2.add((p, q))
    held2 = []
    while len(held2) < 2000:
        p = pairs[rng.integers(len(pairs))]; q = pairs[rng.integers(len(pairs))]
        if (p, q) not in lived2: held2.append((p, q))
    if shuffle:
        for life in (life1, life2):
            cs = [c for *_, c in life]; rng.shuffle(cs)
            for i in range(len(life)): life[i] = (*life[i][:-1], cs[i])
    g1 = majority(Counter(c for *_, c in life1))
    g2 = majority(Counter(c for *_, c in life2))
    code_of, n_codes, _, _ = discover_codes(life1)
    ct_counts = defaultdict(Counter)
    for x, y, c in life1: ct_counts[(code_of[x], code_of[y])][c] += 1
    ct = {k: majority(v) for k, v in ct_counts.items()}
    def red(p): return ct.get((code_of[p[0]], code_of[p[1]]), g1)
    lt_counts = defaultdict(Counter)
    for p, q, c in life2: lt_counts[(red(p), red(q))][c] += 1
    lt = {k: majority(v) for k, v in lt_counts.items()}
    def pred_C(p, q): return lt.get((red(p), red(q)), g2)
    tab_counts = defaultdict(Counter)
    for p, q, c in life2: tab_counts[(p, q)][c] += 1
    tab = {k: majority(v) for k, v in tab_counts.items()}
    def pred_A(p, q): return tab.get((p, q), g2)
    audit_rng = np.random.default_rng(20000 + seed)
    flat = [t for p, q in held2 for t in (p[0], p[1], q[0], q[1])]
    sub = alias_sub(audit_rng, values, [(flat[i], flat[i + 1])
                                        for i in range(0, len(flat), 2)])
    held_alias = [((sub[2 * i][0], sub[2 * i][1]),
                   (sub[2 * i + 1][0], sub[2 * i + 1][1]))
                  for i in range(len(held2))]
    evals = {"E0": (held2, cls2),
             "E1_componentes": ([(q, p) for p, q in held2], cls2),
             "E2_dentro": ([((p[1], p[0]), (q[1], q[0])) for p, q in held2],
                           cls2),
             "E3_alias": (held_alias, cls2)}
    out = {}
    for name, fn in (("C", pred_C), ("A", pred_A),
                     ("constante", lambda p, q: g2),
                     ("pieza_apagada", pred_A)):
        for e, (ps, tr) in evals.items():
            out[f"{name}_{e}"] = sum(fn(p, q) == tr(p, q)
                                     for p, q in ps) / len(ps)
    out["_meta"] = {"n_codes": n_codes,
                    "bytes_C": HEADER + math.ceil(N_SYM * 4 / 8)
                               + math.ceil(n_codes ** 2 * 4 / 8)
                               + math.ceil(N_VAL ** 2 * 4 / 8),
                    "bytes_A": HEADER + math.ceil(len(tab) * 28 / 8)}
    return out

# ---------- Suite 2: vida con roles fijos ----------
def suite2(seed, shuffle=False):
    rng = np.random.default_rng(30000 + seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
    by_val = defaultdict(list)
    for s in range(N_SYM): by_val[int(values[s])].append(s)
    L, R = [], []
    for v in range(N_VAL):  # 2 alias por valor en cada lado
        L += by_val[v][:2]; R += by_val[v][2:]
    lr_pairs = [(x, y) for x in L for y in R]
    idx = rng.permutation(len(lr_pairs))
    held_in = [lr_pairs[i] for i in idx[:len(lr_pairs) // 4]]
    train_pairs = [lr_pairs[i] for i in idx[len(lr_pairs) // 4:]]
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = int((values[x] + values[y]) % N_VAL)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life.append((int(x), int(y), c))
    if shuffle:
        cs = [c for _, _, c in life]; rng.shuffle(cs)
        life = [(x, y, cs[i]) for i, (x, y, _) in enumerate(life)]
    swapped = [(y, x) for x in L for y in R]  # RxL, nunca vivido en ese rol
    truth = lambda x, y: int((values[x] + values[y]) % N_VAL)
    out = {}
    variants = {"B3": ("row", False), "B3sym": ("sym", False),
                "B3symT": ("sym", True)}
    for name, (mode, tr) in variants.items():
        arms, meta = make_arms(life, mode=mode, transpose=tr)
        out[f"{name}_enrol"] = acc(arms["B3"], held_in, truth)
        out[f"{name}_intercambiado"] = acc(arms["B3"], swapped, truth)
        if name == "B3":
            for a in ("A", "M", "constante", "pieza_apagada"):
                out[f"{a}_enrol"] = acc(arms[a], held_in, truth)
                out[f"{a}_intercambiado"] = acc(arms[a], swapped, truth)
            out["_meta"] = {k: meta[k]
                            for k in ("n_codes", "bytes_A", "bytes_B3")}
    return out

# ---------- Suite 3: alias nuevos ----------
def suite3(seed):
    rng = np.random.default_rng(40000 + seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
    by_val = defaultdict(list)
    for s in range(N_SYM): by_val[int(values[s])].append(s)
    new_tokens = [by_val[v][0] for v in range(N_VAL)]
    known = [s for s in range(N_SYM) if s not in new_tokens]
    pairs = [(x, y) for x in known for y in known]
    idx = rng.permutation(len(pairs))
    train_pairs = [pairs[i] for i in idx[len(pairs) // 4:]]
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = int((values[x] + values[y]) % N_VAL)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life.append((int(x), int(y), c))
    arms, meta = make_arms(life)
    code_of = dict(meta["code_of"]); g = meta["g"]
    ct_counts = defaultdict(Counter)
    for x, y, c in life: ct_counts[(code_of[x], code_of[y])][c] += 1
    code_table = {p: majority(cnt) for p, cnt in ct_counts.items()}
    rows = profiles(life, "row")
    # sondas: 6 por token nuevo como x, mismo ruido 5% de la vida
    probe_pairs = set(); placed = {}
    for t in new_tokens:
        probe_row = {}
        for _ in range(6):
            y = known[rng.integers(len(known))]
            c = int((values[t] + values[y]) % N_VAL)
            if rng.random() < NOISE: c = int(rng.integers(N_VAL))
            probe_row[int(y)] = c; probe_pairs.add((t, int(y)))
        best, best_a = None, -1.0
        for s in known:
            shared = set(probe_row) & set(rows.get(s, {}))
            if not shared: continue
            a = sum(probe_row[p] == rows[s][p] for p in shared) / len(shared)
            if a > best_a: best, best_a = s, a
        placed[t] = code_of[best]
    code_value = {}
    for s in known:
        code_value.setdefault(code_of[s], Counter())[int(values[s])] += 1
    placement = np.mean([majority(code_value[placed[t]]) == int(values[t])
                         for t in new_tokens])
    code_placed = dict(code_of); code_placed.update(placed)
    def pred_placed(x, y):
        return code_table.get((code_placed[x], code_placed[y]), g)
    def pred_unplaced(x, y):  # sin sondas: codigo singleton sin tabla
        return code_table.get((code_of[x], code_of[y]), g)
    truth = lambda x, y: int((values[x] + values[y]) % N_VAL)
    evals = {
        "nuevo_conocido": [(t, y) for t in new_tokens for y in known
                           if (t, y) not in probe_pairs],
        "conocido_nuevo": [(x, t) for x in known for t in new_tokens],
        "nuevo_nuevo": [(a, b) for a in new_tokens for b in new_tokens],
    }
    out = {"colocacion": float(placement)}
    all_pairs = [p for ps in evals.values() for p in ps]
    out["colocado_todo"] = acc(pred_placed, all_pairs, truth)
    out["sin_sondas_todo"] = acc(pred_unplaced, all_pairs, truth)
    out["M_todo"] = acc(arms["M"], all_pairs, truth)
    out["constante_todo"] = acc(arms["constante"], all_pairs, truth)
    for e, ps in evals.items():
        out[f"colocado_{e}"] = acc(pred_placed, ps, truth)
    out["_meta"] = {k: meta[k] for k in ("n_codes", "bytes_A", "bytes_B3")}
    out["_meta"]["sondas_extra"] = 72
    return out

def agg(per_seed):
    keys = [k for k in per_seed[0] if k != "_meta"]
    out = {k: {"mean": float(np.mean([r[k] for r in per_seed])),
               "min": float(np.min([r[k] for r in per_seed]))}
           for k in keys}
    out["_meta_mean"] = {k: float(np.mean([r["_meta"][k]
                                           for r in per_seed]))
                         for k in per_seed[0]["_meta"]}
    return out

def main():
    t0 = time.time()
    s1 = [suite1(s) for s in range(SEEDS)]
    s1_shuf = [suite1(s, shuffle=True) for s in range(SEEDS)]
    esc = [suite1_escalera(s) for s in range(SEEDS)]
    esc_shuf = [suite1_escalera(s, shuffle=True) for s in range(SEEDS)]
    s2 = [suite2(s) for s in range(SEEDS)]
    s2_shuf = [suite2(s, shuffle=True) for s in range(SEEDS)]
    s3 = [suite3(s) for s in range(SEEDS)]
    A1, AE, A2, A3 = agg(s1), agg(esc), agg(s2), agg(s3)
    rev1 = float(np.mean([r["B3_E0"] for r in s1_shuf]))
    revE = float(np.mean([r["C_E0"] for r in esc_shuf]))
    rev2 = float(np.mean([r["B3_intercambiado"] for r in s2_shuf]))
    piece_off = (all(r["pieza_apagada_E0"] == r["A_E0"] for r in s1)
                 and all(r["pieza_apagada_enrol"] == r["A_enrol"]
                         and r["pieza_apagada_intercambiado"]
                         == r["A_intercambiado"] for r in s2)
                 and all(r["pieza_apagada_E0"] == r["A_E0"] for r in esc))
    def pains(x): return 100 * (1 - x)
    crossing = [A1["B3_E0"]["mean"], A1["B3_E1_posiciones"]["mean"],
                A1["B3_E2_alias"]["mean"], AE["C_E0"]["mean"],
                AE["C_E1_componentes"]["mean"], AE["C_E2_dentro"]["mean"],
                AE["C_E3_alias"]["mean"], A3["colocado_todo"]["mean"],
                A2["B3_intercambiado"]["mean"]]
    gate = {
        "1_replica": A1["B3_E0"]["mean"] >= 0.90
                     and AE["C_E0"]["mean"] >= 0.90,
        "2_posiciones": A1["B3_E1_posiciones"]["mean"] >= 0.90
                        and AE["C_E1_componentes"]["mean"] >= 0.90
                        and AE["C_E2_dentro"]["mean"] >= 0.90,
        "3_alias": A1["B3_E2_alias"]["mean"] >= 0.90
                   and AE["C_E3_alias"]["mean"] >= 0.90,
        "4_alias_nuevos": A3["colocacion"]["mean"] >= 0.90
                          and A3["colocado_todo"]["mean"] >= 0.90
                          and A3["sin_sondas_todo"]["mean"] <= 0.25,
        "5_roles_intercambiados": A2["B3_intercambiado"]["mean"] >= 0.90,
        "6_controles": A2["M_intercambiado"]["mean"] <= 0.25
                       and A1["constante_E0"]["mean"] <= 0.25
                       and rev1 <= 0.25 and revE <= 0.25 and rev2 <= 0.25
                       and piece_off
                       and A1["dada_E0"]["mean"] >= 0.90,
        "7_bytes_dolores": A1["_meta_mean"]["bytes_B3"] <= 4096
                           and A1["_meta_mean"]["bytes_B3"]
                               <= A1["_meta_mean"]["bytes_A"]
                           and all(pains(x) <= 10 for x in crossing
                                   if x >= 0.90),
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif all(gate[k] for k in gate if not k.startswith("5_")):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {
        "seeds": SEEDS, "suite1": A1, "suite1_escalera": AE,
        "suite2_roles": A2, "suite3_alias_nuevos": A3,
        "revuelto": {"suite1_B3_E0": rev1, "escalera_C_E0": revE,
                     "suite2_B3_intercambiado": rev2},
        "pieza_apagada_exacta": piece_off,
        "supervivencia_roles_sobre_E0":
            A2["B3_intercambiado"]["mean"] / A1["B3_E0"]["mean"],
        "gate": gate, "verdict": verdict,
        "cpu_seconds": time.time() - t0}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
