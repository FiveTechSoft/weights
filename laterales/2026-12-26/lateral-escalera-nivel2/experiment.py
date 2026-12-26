"""Lateral escalera nivel 2: codigos de codigos.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, math, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE1, LIFE2, NOISE, SEEDS, HELD2 = 48, 12, 1200, 1200, 0.05, 20, 2000
HEADER = 16

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def discover_codes(life1):
    """Nivel 1 de la lateral anterior: agrupar intercambiables."""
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

def run_seed(seed, shuffle=False):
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
    life2 = []
    lived2 = set()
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
    if shuffle:
        for life in (life1, life2):
            cs = [c for *_, c in life]; rng.shuffle(cs)
            for i in range(len(life)):
                life[i] = (*life[i][:-1], cs[i])

    g1 = majority(Counter(c for *_, c in life1))
    g2 = majority(Counter(c for *_, c in life2))

    # A: tabla concreta nivel 2
    tabA_counts = defaultdict(Counter)
    for p, q, c in life2: tabA_counts[(p, q)][c] += 1
    tabA = {k: majority(v) for k, v in tabA_counts.items()}
    def pred_A(p, q): return tabA.get((p, q), g2)

    # nivel 1 elaborado (B y C) y dado (D)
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

    # E: reductor concreto memorizado, sin nivel 1
    tab1_counts = defaultdict(Counter)
    for x, y, c in life1: tab1_counts[(x, y)][c] += 1
    tab1 = {k: majority(v) for k, v in tab1_counts.items()}
    def red_E(p): return tab1.get(p, g1)

    def level2_table(reduce_fn):
        counts = defaultdict(Counter)
        for p, q, c in life2: counts[(reduce_fn(p), reduce_fn(q))][c] += 1
        return {k: majority(v) for k, v in counts.items()}
    lt_C, lt_D, lt_E = level2_table(red_C), level2_table(red_D), level2_table(red_E)
    def mk_pred(reduce_fn, lt):
        return lambda p, q: lt.get((reduce_fn(p), reduce_fn(q)), g2)

    # B: un nivel plano, tabla codigo^4
    flat_counts = defaultdict(Counter)
    for p, q, c in life2:
        key = (code_of[p[0]], code_of[p[1]], code_of[q[0]], code_of[q[1]])
        flat_counts[key][c] += 1
    flat = {k: majority(v) for k, v in flat_counts.items()}
    def pred_B(p, q):
        key = (code_of[p[0]], code_of[p[1]], code_of[q[0]], code_of[q[1]])
        return flat.get(key, g2)

    arms = {"A_tabla": pred_A, "B_plano": pred_B,
            "C_escalera": mk_pred(red_C, lt_C), "D_dada": mk_pred(red_D, lt_D),
            "E_sin_nivel1": mk_pred(red_E, lt_E),
            "constante": lambda p, q: g2, "pieza_apagada": pred_A}
    out = {}
    for name, fn in arms.items():
        correct = sum(fn(p, q) == cls2(p, q) for p, q in held2)
        out[name] = {"accuracy": correct / len(held2),
                     "meals_per100": 100 * correct / len(held2),
                     "pains_per100": 100 * (1 - correct / len(held2))}
    # no-regresion nivel 1 (C y D)
    for name, red in (("C_nivel1", red_C), ("D_nivel1", red_D)):
        correct = sum(red(p) == cls1(*p) for p in held1)
        out[name] = {"accuracy": correct / len(held1)}

    bytes_A = HEADER + math.ceil(len(tabA) * (4 * 6 + 4) / 8)
    bytes_B = HEADER + math.ceil(N_SYM * 4 / 8) + math.ceil(len(flat) * (4 * 4 + 4) / 8)
    bytes_C = (HEADER + math.ceil(N_SYM * 4 / 8)
               + math.ceil(n_codes * n_codes * 4 / 8)
               + math.ceil(N_VAL * N_VAL * 4 / 8))
    bytes_D = (HEADER + math.ceil(N_SYM * 4 / 8)
               + math.ceil(N_VAL * N_VAL * 4 / 8)
               + math.ceil(N_VAL * N_VAL * 4 / 8))
    bytes_E = (HEADER + math.ceil(len(tab1) * (2 * 6 + 4) / 8)
               + math.ceil(N_VAL * N_VAL * 4 / 8))
    out["_meta"] = {"n_codes_discovered": n_codes, "bytes_A": bytes_A,
                    "bytes_B": bytes_B, "bytes_C": bytes_C, "bytes_D": bytes_D,
                    "bytes_E": bytes_E, "entries_A": len(tabA),
                    "entries_B_flat": len(flat), "entries_tab1": len(tab1),
                    "held2": len(held2), "held1": len(held1),
                    "experiences": LIFE1 + LIFE2}
    return out

def main():
    t0 = time.time()
    per_seed = [run_seed(s) for s in range(SEEDS)]
    shuffled = [run_seed(s, shuffle=True) for s in range(SEEDS)]
    names = ["A_tabla", "B_plano", "C_escalera", "D_dada", "E_sin_nivel1",
             "constante", "pieza_apagada", "C_nivel1", "D_nivel1"]
    agg = {}
    for n in names:
        acc = [r[n]["accuracy"] for r in per_seed]
        agg[n] = {"accuracy_mean": float(np.mean(acc)),
                  "accuracy_min": float(np.min(acc))}
        if "pains_per100" in per_seed[0][n]:
            agg[n]["meals_per100"] = float(np.mean([r[n]["meals_per100"] for r in per_seed]))
            agg[n]["pains_per100"] = float(np.mean([r[n]["pains_per100"] for r in per_seed]))
    agg["revuelto_C"] = {"accuracy_mean":
        float(np.mean([r["C_escalera"]["accuracy"] for r in shuffled]))}
    meta = {k: float(np.mean([r["_meta"][k] for r in per_seed]))
            for k in per_seed[0]["_meta"]}
    piece_off_exact = all(r["pieza_apagada"]["accuracy"] == r["A_tabla"]["accuracy"]
                          for r in per_seed)
    C, B, A = (agg["C_escalera"]["accuracy_mean"], agg["B_plano"]["accuracy_mean"],
               agg["A_tabla"]["accuracy_mean"])
    gate = {
        "1_C>=0.90": C >= 0.90,
        "2_C-B>=0.30_y_C-A>=0.30": C - B >= 0.30 and C - A >= 0.30,
        "3_bytes_C<=4096_y<=A/4_y<=B/4": (meta["bytes_C"] <= 4096
            and meta["bytes_C"] <= meta["bytes_A"] / 4
            and meta["bytes_C"] <= meta["bytes_B"] / 4),
        "4_pains_C<=10": agg["C_escalera"]["pains_per100"] <= 10,
        "5_C_nivel1>=0.90": agg["C_nivel1"]["accuracy_mean"] >= 0.90,
        "6_controles": (agg["constante"]["accuracy_mean"] <= 0.25
            and agg["revuelto_C"]["accuracy_mean"] <= 0.25
            and piece_off_exact and agg["D_dada"]["accuracy_mean"] >= 0.90),
    }
    if all(gate.values()): verdict = "POSITIVO"
    elif C >= 0.70 and C - B >= 0.20: verdict = "PARCIAL"
    else: verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "arms": agg, "meta_mean": meta, "gate": gate,
               "verdict": verdict, "cpu_seconds": time.time() - t0,
               "per_seed_C_accuracy": [r["C_escalera"]["accuracy"] for r in per_seed],
               "per_seed_n_codes": [r["_meta"]["n_codes_discovered"] for r in per_seed]}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
