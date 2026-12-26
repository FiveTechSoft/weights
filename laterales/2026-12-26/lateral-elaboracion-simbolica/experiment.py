"""Lateral elaboracion simbolica: tabla vs relacion vs simbolo aprendido.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE, NOISE, SEEDS = 48, 12, 1200, 0.05, 20
HEADER = 16

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def run_seed(seed, shuffle=False):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
    rng.shuffle(values)  # alias ocultos
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held = [pairs[i] for i in idx[:len(pairs)//4]]
    train_pairs = [pairs[i] for i in idx[len(pairs)//4:]]
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = int((values[x] + values[y]) % N_VAL)
        if rng.random() < NOISE:
            c = int(rng.integers(N_VAL))
        life.append((int(x), int(y), c))
    if shuffle:  # control revuelto: clases barajadas entre experiencias
        cs = [c for _, _, c in life]; rng.shuffle(cs)
        life = [(x, y, cs[i]) for i, (x, y, _) in enumerate(life)]

    table = defaultdict(Counter)          # pareja -> clases vividas
    rows = defaultdict(dict)              # x -> {y: clase mayoria}
    row_counts = defaultdict(lambda: defaultdict(Counter))
    global_c = Counter()
    for x, y, c in life:
        table[(x, y)][c] += 1; row_counts[x][y][c] += 1; global_c[c] += 1
    for x in row_counts:
        for y in row_counts[x]:
            rows[x][y] = majority(row_counts[x][y])
    g = majority(global_c)
    table_pred = {p: majority(cnt) for p, cnt in table.items()}

    def agree(x, xp):
        shared = set(rows[x]) & set(rows[xp])
        if len(shared) < 3: return None
        return sum(rows[x][y] == rows[xp][y] for y in shared) / len(shared)

    # B3: agrupar por intercambiabilidad (cierre transitivo, union-find)
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x+1, N_SYM):
            a = agree(x, xp)
            if a is not None and a >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM): groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members: code_of[s] = i
    n_codes = len(groups)
    code_table_counts = defaultdict(Counter)
    for x, y, c in life:
        code_table_counts[(code_of[x], code_of[y])][c] += 1
    code_table = {p: majority(cnt) for p, cnt in code_table_counts.items()}

    # estructura dada: codigos = valores verdaderos
    given_counts = defaultdict(Counter)
    for x, y, c in life:
        given_counts[(int(values[x]), int(values[y]))][c] += 1
    given_table = {p: majority(cnt) for p, cnt in given_counts.items()}

    def pred_A(x, y): return table_pred.get((x, y), g)
    def pred_B2(x, y):
        if (x, y) in table_pred: return table_pred[(x, y)]
        best, best_a = None, 0.70
        for xp in range(N_SYM):
            if xp == x or (xp, y) not in table_pred: continue
            a = agree(x, xp)
            if a is not None and a >= best_a:
                best, best_a = xp, a
        return table_pred[(best, y)] if best is not None else g
    def pred_B3(x, y): return code_table.get((code_of[x], code_of[y]), g)
    def pred_given(x, y):
        return given_table.get((int(values[x]), int(values[y])), g)

    arms = {"A_tabla": pred_A, "B2_relacion": pred_B2, "B3_simbolo": pred_B3,
            "constante": lambda x, y: g, "estructura_dada": pred_given,
            "pieza_apagada": pred_A}  # elaboracion apagada = A por construccion
    out = {}
    for name, fn in arms.items():
        correct = sum(fn(x, y) == int((values[x]+values[y]) % N_VAL)
                      for x, y in held)
        out[name] = {"accuracy": correct/len(held),
                     "meals_per100": 100*correct/len(held),
                     "pains_per100": 100*(1-correct/len(held))}
    bytes_A = HEADER + 2*len(table_pred)
    bytes_B3 = HEADER + int(np.ceil(N_SYM*4/8)) + int(np.ceil(n_codes*n_codes*4/8))
    out["_meta"] = {"n_codes_discovered": n_codes, "bytes_A": bytes_A,
                    "bytes_B2": bytes_A, "bytes_B3": bytes_B3,
                    "bytes_estructura_dada": HEADER + int(np.ceil(N_SYM*4/8))
                        + int(np.ceil(N_VAL*N_VAL*4/8)),
                    "unique_lived_pairs": len(table_pred),
                    "held_out_pairs": len(held), "experiences": LIFE}
    return out

def main():
    t0 = time.time()
    per_seed = [run_seed(s) for s in range(SEEDS)]
    shuffled = [run_seed(s, shuffle=True) for s in range(SEEDS)]
    names = ["A_tabla", "B2_relacion", "B3_simbolo", "constante",
             "estructura_dada", "pieza_apagada"]
    agg = {}
    for n in names:
        acc = [r[n]["accuracy"] for r in per_seed]
        agg[n] = {"accuracy_mean": float(np.mean(acc)),
                  "accuracy_min": float(np.min(acc)),
                  "meals_per100": float(np.mean([r[n]["meals_per100"] for r in per_seed])),
                  "pains_per100": float(np.mean([r[n]["pains_per100"] for r in per_seed]))}
    agg["revuelto_B3"] = {"accuracy_mean":
        float(np.mean([r["B3_simbolo"]["accuracy"] for r in shuffled]))}
    meta = {k: float(np.mean([r["_meta"][k] for r in per_seed]))
            for k in per_seed[0]["_meta"]}
    piece_off_exact = all(r["pieza_apagada"]["accuracy"] == r["A_tabla"]["accuracy"]
                          for r in per_seed)
    gate = {
        "B3>=0.90": agg["B3_simbolo"]["accuracy_mean"] >= 0.90,
        "B3-A>=0.30": agg["B3_simbolo"]["accuracy_mean"]-agg["A_tabla"]["accuracy_mean"] >= 0.30,
        "bytes_B3<=4096_y<=A": meta["bytes_B3"] <= 4096 and meta["bytes_B3"] <= meta["bytes_A"],
        "bytes_B3<=B2/4": meta["bytes_B3"] <= meta["bytes_B2"]/4,
        "pains_B3<=10": agg["B3_simbolo"]["pains_per100"] <= 10,
        "constante<=0.25": agg["constante"]["accuracy_mean"] <= 0.25,
        "revuelto<=0.25": agg["revuelto_B3"]["accuracy_mean"] <= 0.25,
        "pieza_apagada=A": piece_off_exact,
        "estructura_dada>=0.90": agg["estructura_dada"]["accuracy_mean"] >= 0.90,
    }
    if all(gate.values()): verdict = "POSITIVO"
    elif (agg["B3_simbolo"]["accuracy_mean"] >= 0.70 and
          agg["B3_simbolo"]["accuracy_mean"]-agg["A_tabla"]["accuracy_mean"] >= 0.20):
        verdict = "PARCIAL"
    else: verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "arms": agg, "meta_mean": meta, "gate": gate,
               "verdict": verdict, "cpu_seconds": time.time()-t0,
               "per_seed_B3_accuracy": [r["B3_simbolo"]["accuracy"] for r in per_seed],
               "per_seed_n_codes": [r["_meta"]["n_codes_discovered"] for r in per_seed]}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/",1)[0]+"/results.json","w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
