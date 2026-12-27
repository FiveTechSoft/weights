"""Lateral solucion mundo nuevo: alias+contexto observable vs sin estructura.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, time, math
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE, NOISE, SEEDS, HEADER = 48, 12, 1200, 0.05, 20, 16

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def run_seed(seed, world, shuffle=False):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
    rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held_pairs = [pairs[i] for i in idx[:len(pairs)//4]]
    train_pairs = [pairs[i] for i in idx[len(pairs)//4:]]
    # W2: tabla aleatoria por (pareja,z), sin ley de alias
    rand_table = {}
    if world == "W2":
        r2 = np.random.default_rng(10_000 + seed)
        for p in pairs:
            for z in (0, 1):
                rand_table[(p[0], p[1], z)] = int(r2.integers(N_VAL))
    def truth(x, y, z):
        if world == "W1":
            return int((values[x] + (1 + z) * values[y]) % N_VAL)
        return rand_table[(x, y, z)]
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        z = int(rng.integers(2))
        c = truth(int(x), int(y), z)
        if rng.random() < NOISE:
            c = int(rng.integers(N_VAL))
        life.append((int(x), int(y), z, c))
    if shuffle:
        cs = [c for *_, c in life]; rng.shuffle(cs)
        life = [(x, y, z, cs[i]) for i, (x, y, z, _) in enumerate(life)]

    table = defaultdict(Counter)
    row_counts = defaultdict(lambda: defaultdict(Counter))
    global_c = Counter()
    for x, y, z, c in life:
        table[(x, y, z)][c] += 1
        row_counts[x][(y, z)][c] += 1
        global_c[c] += 1
    rows = {x: {k: majority(v) for k, v in d.items()} for x, d in row_counts.items()}
    g = majority(global_c)
    table_pred = {p: majority(cnt) for p, cnt in table.items()}

    def agree(x, xp):
        shared = set(rows.get(x, {})) & set(rows.get(xp, {}))
        if len(shared) < 3:
            return None
        return sum(rows[x][k] == rows[xp][k] for k in shared) / len(shared)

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

    code_counts = defaultdict(Counter)
    code_counts_noz = defaultdict(Counter)
    given_counts = defaultdict(Counter)
    for x, y, z, c in life:
        code_counts[(code_of[x], code_of[y], z)][c] += 1
        code_counts_noz[(code_of[x], code_of[y])][c] += 1
        given_counts[(int(values[x]), int(values[y]), z)][c] += 1
    code_table = {p: majority(cnt) for p, cnt in code_counts.items()}
    code_table_noz = {p: majority(cnt) for p, cnt in code_counts_noz.items()}
    given_table = {p: majority(cnt) for p, cnt in given_counts.items()}

    arms = {
        "base": lambda x, y, z: table_pred.get((x, y, z), g),
        "candidato": lambda x, y, z: code_table.get((code_of[x], code_of[y], z), g),
        "sin_contexto": lambda x, y, z: code_table_noz.get((code_of[x], code_of[y]), g),
        "constante": lambda x, y, z: g,
        "estructura_dada": lambda x, y, z: given_table.get((int(values[x]), int(values[y]), z), g),
        "pieza_apagada": lambda x, y, z: table_pred.get((x, y, z), g),
    }
    held = [(x, y, z) for (x, y) in held_pairs for z in (0, 1)]
    order = np.random.default_rng(20_000 + seed).permutation(len(held))
    held_stream = [held[i] for i in order]
    out = {}
    for name, fn in arms.items():
        correct = [fn(x, y, z) == truth(x, y, z) for x, y, z in held_stream]
        energy, alive = 20, True
        for ok in correct:
            energy += 1 if ok else -3
            if energy <= 0:
                alive = False
                break
        acc = sum(correct) / len(correct)
        out[name] = {"accuracy": acc, "meals_per100": 100 * acc,
                     "pains_per100": 100 * (1 - acc), "alive": alive}
    out["_meta"] = {
        "n_codes": n_codes,
        "bytes_base": HEADER + math.ceil(len(table_pred) * 17 / 8),
        "bytes_candidato": HEADER + math.ceil(N_SYM * 4 / 8)
                           + math.ceil(n_codes * n_codes * 2 * 4 / 8),
        "unique_lived": len(table_pred), "held": len(held),
    }
    return out

def agg(runs, names):
    a = {}
    for n in names:
        acc = [r[n]["accuracy"] for r in runs]
        a[n] = {"accuracy_mean": float(np.mean(acc)),
                "accuracy_min": float(np.min(acc)),
                "pains_per100": float(np.mean([r[n]["pains_per100"] for r in runs])),
                "survival_pct": 100.0 * float(np.mean([r[n]["alive"] for r in runs]))}
    return a

def main():
    t0 = time.time()
    names = ["base", "candidato", "sin_contexto", "constante",
             "estructura_dada", "pieza_apagada"]
    w1 = [run_seed(s, "W1") for s in range(SEEDS)]
    w2 = [run_seed(s, "W2") for s in range(SEEDS)]
    rev = [run_seed(s, "W1", shuffle=True) for s in range(SEEDS)]
    A1, A2 = agg(w1, names), agg(w2, names)
    rev_acc = float(np.mean([r["candidato"]["accuracy"] for r in rev]))
    meta1 = {k: float(np.mean([r["_meta"][k] for r in w1])) for k in w1[0]["_meta"]}
    meta2 = {k: float(np.mean([r["_meta"][k] for r in w2])) for k in w2[0]["_meta"]}
    piece_off = all(r["pieza_apagada"]["accuracy"] == r["base"]["accuracy"]
                    for r in w1 + w2)
    gate = {
        "1_cand>=90_min>=80": A1["candidato"]["accuracy_mean"] >= 0.90
            and A1["candidato"]["accuracy_min"] >= 0.80,
        "2_cand>=base+50_base<=25": A1["candidato"]["accuracy_mean"]
            >= A1["base"]["accuracy_mean"] + 0.50
            and A1["base"]["accuracy_mean"] <= 0.25,
        "3_supervivencia": A1["candidato"]["survival_pct"] >= 90
            and A1["base"]["survival_pct"] <= 10,
        "4_bytes_dolores": meta1["bytes_candidato"] <= 4096
            and meta1["bytes_candidato"] <= meta1["bytes_base"] / 2
            and A1["candidato"]["pains_per100"] <= 10,
        "5_sin_contexto<=-15": A1["sin_contexto"]["accuracy_mean"]
            <= A1["candidato"]["accuracy_mean"] - 0.15,
        "6_W2_no_inventa": A2["candidato"]["accuracy_mean"] <= 0.25
            and A2["base"]["accuracy_mean"] <= 0.25,
        "7_controles": A1["constante"]["accuracy_mean"] <= 0.25
            and rev_acc <= 0.25 and piece_off
            and A1["estructura_dada"]["accuracy_mean"] >= 0.90,
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif (A1["candidato"]["accuracy_mean"] >= 0.70
          and A1["candidato"]["accuracy_mean"] >= A1["base"]["accuracy_mean"] + 0.30
          and gate["7_controles"]):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "W1_alias_contexto": A1, "W2_sin_estructura": A2,
               "revuelto_W1_candidato": rev_acc, "meta_W1": meta1, "meta_W2": meta2,
               "pieza_apagada_exacta": piece_off, "gate": gate, "verdict": verdict,
               "cpu_seconds": time.time() - t0}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
