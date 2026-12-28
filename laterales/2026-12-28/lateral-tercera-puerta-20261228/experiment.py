"""Lateral tercera puerta: composicion de niveles que viaja en pocos bytes
sobre mundo alias+contexto y herencia congelada validada con rollback.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, time, math
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE1, LIFE2, PROBE, NOISE, SEEDS, HEADER = 48, 12, 1200, 1200, 600, 0.05, 20, 16
ASSIGN, DRIFT_N, SWEEPS, HELD2 = 450, 16, 5, 2000

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def elaborate(life):
    """Codigos por intercambiabilidad + tabla codigo x codigo x z (nivel 1)."""
    row_counts = defaultdict(lambda: defaultdict(Counter))
    global_c = Counter()
    for x, y, z, c in life:
        row_counts[x][(y, z)][c] += 1
        global_c[c] += 1
    rows = {x: {k: majority(v) for k, v in d.items()} for x, d in row_counts.items()}
    g = majority(global_c)
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x + 1, N_SYM):
            shared = set(rows.get(x, {})) & set(rows.get(xp, {}))
            if len(shared) >= 3 and \
               sum(rows[x][k] == rows[xp][k] for k in shared) / len(shared) >= 0.70:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM):
        groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members:
            code_of[s] = i
    code_counts = defaultdict(Counter)
    for x, y, z, c in life:
        code_counts[(code_of[x], code_of[y], z)][c] += 1
    code_table = {p: majority(cnt) for p, cnt in code_counts.items()}
    return code_of, len(groups), code_table, g

def concrete(life):
    table = defaultdict(Counter)
    global_c = Counter()
    for x, y, z, c in life:
        table[(x, y, z)][c] += 1
        global_c[c] += 1
    return {p: majority(cnt) for p, cnt in table.items()}, majority(global_c)

def remap(assign_life, init_code, n_codes, frozen_table, g):
    """Reasigna solo el mapa simbolo->codigo; las tablas no se tocan."""
    code = dict(init_code)
    by_sym = defaultdict(list)
    for (x, y, z, c) in assign_life:
        by_sym[x].append((y, z, c, True))
        by_sym[y].append((x, z, c, False))
    for _ in range(SWEEPS):
        changed = False
        for s in range(N_SYM):
            scores = [0] * n_codes
            for (other, z, c, is_x) in by_sym[s]:
                oc = code[other]
                for cand in range(n_codes):
                    pred = frozen_table.get((cand, oc, z) if is_x else (oc, cand, z), g)
                    if pred == c:
                        scores[cand] += 1
            best = max(scores)
            if scores[init_code[s]] == best:
                chosen = init_code[s]
            else:
                chosen = min(cand for cand in range(n_codes) if scores[cand] == best)
            if chosen != code[s]:
                code[s] = chosen
                changed = True
        if not changed:
            break
    return code

def acc_on(life, predict):
    return sum(predict(x, y, z) == c for x, y, z, c in life) / len(life)

def run_seed(seed, drift, shuffle_probe=False):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL)
    rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held_pairs = [pairs[i] for i in idx[:len(pairs)//4]]
    train_pairs = [pairs[i] for i in idx[len(pairs)//4:]]

    def cls1(vals, x, y, z):
        return int((vals[x] + (1 + z) * vals[y]) % N_VAL)

    def make_life1(vals, n):
        life = []
        for _ in range(n):
            x, y = train_pairs[rng.integers(len(train_pairs))]
            z = int(rng.integers(2))
            c = cls1(vals, x, y, z)
            if rng.random() < NOISE:
                c = int(rng.integers(N_VAL))
            life.append((int(x), int(y), z, c))
        return life

    def make_life2(vals, n):
        life = []
        for _ in range(n):
            x, y = train_pairs[rng.integers(len(train_pairs))]
            u, w = train_pairs[rng.integers(len(train_pairs))]
            z1, z2 = int(rng.integers(2)), int(rng.integers(2))
            a, b = cls1(vals, x, y, z1), cls1(vals, u, w, z2)
            c = int((a + 2 * b) % N_VAL)
            if rng.random() < NOISE:
                c = int(rng.integers(N_VAL))
            life.append((int(x), int(y), z1, int(u), int(w), z2, c))
        return life

    parent_life1 = make_life1(values, LIFE1)
    parent_life2 = make_life2(values, LIFE2)
    heir_values = values.copy()
    if drift:
        drift_syms = rng.choice(N_SYM, size=DRIFT_N, replace=False)
        perm = rng.permutation(DRIFT_N)
        heir_values[drift_syms] = values[drift_syms[perm]]
    probe = make_life1(heir_values, PROBE)
    if shuffle_probe:
        cs = [c for *_, c in probe]; rng.shuffle(cs)
        probe = [(x, y, z, cs[i]) for i, (x, y, z, _) in enumerate(probe)]
    assign_life, val_life = probe[:ASSIGN], probe[ASSIGN:]

    # Padre: nivel 1 elaborado + nivel 2 clase x clase sobre lo elaborado
    code_of, n_codes, code_table, g = elaborate(parent_life1)
    def pred1_parent(x, y, z):
        return code_table.get((code_of[x], code_of[y], z), g)
    l2_counts = defaultdict(Counter)
    flat_counts = defaultdict(Counter)
    base_counts = defaultdict(Counter)
    g2_counter = Counter()
    for (x, y, z1, u, w, z2, c) in parent_life2:
        a, b = pred1_parent(x, y, z1), pred1_parent(u, w, z2)
        l2_counts[(a, b)][c] += 1
        flat_counts[(code_of[x], code_of[y], code_of[u], code_of[w], z1, z2)][c] += 1
        base_counts[(x, y, z1, u, w, z2)][c] += 1
        g2_counter[c] += 1
    l2_table = {p: majority(cnt) for p, cnt in l2_counts.items()}
    flat_table = {p: majority(cnt) for p, cnt in flat_counts.items()}
    base_table = {p: majority(cnt) for p, cnt in base_counts.items()}
    g2 = majority(g2_counter)
    n_classes = len(set(a for a, _ in l2_table) | set(b for _, b in l2_table))

    # Validacion antes de viajar (CAD) en nivel 1, como segunda puerta
    c1000, _, t1000, g1000 = elaborate(parent_life1[:1000])
    conc1000, conc1000_g = concrete(parent_life1[:1000])
    val_parent = parent_life1[1000:]
    prim_val_acc = acc_on(val_parent,
                          lambda x, y, z: t1000.get((c1000[x], c1000[y], z), g1000))
    conc_val_acc = acc_on(val_parent,
                          lambda x, y, z: conc1000.get((x, y, z), conc1000_g))
    travel_ok = prim_val_acc > conc_val_acc

    # Heredero: re-etiquetar solo el mapa, ambas tablas congeladas
    remapped = remap(assign_life, code_of, n_codes, code_table, g)
    pred1_remapped = lambda x, y, z: code_table.get((remapped[x], remapped[y], z), g)
    pred1_inherited = lambda x, y, z: code_table.get((code_of[x], code_of[y], z), g)
    val_remapped = acc_on(val_life, pred1_remapped)
    val_inherited = acc_on(val_life, pred1_inherited)
    rollback = val_remapped <= val_inherited
    cand_code = code_of if rollback else remapped

    # Destructivo: mismo mapa, reescribe tabla nivel 1 con la sonda
    dest_counts = defaultdict(Counter)
    for x, y, z, c in assign_life:
        dest_counts[(remapped[x], remapped[y], z)][c] += 1
    dest_table = {p: majority(cnt) for p, cnt in dest_counts.items()}

    # Estructura dada: valores verdaderos del heredero, tablas de vida padre
    given1_counts = defaultdict(Counter)
    for x, y, z, c in parent_life1:
        given1_counts[(int(values[x]), int(values[y]), z)][c] += 1
    given1 = {p: majority(cnt) for p, cnt in given1_counts.items()}
    given2_counts = defaultdict(Counter)
    for (x, y, z1, u, w, z2, c) in parent_life2:
        a = given1.get((int(values[x]), int(values[y]), z1), g)
        b = given1.get((int(values[u]), int(values[w]), z2), g)
        given2_counts[(a, b)][c] += 1
    given2 = {p: majority(cnt) for p, cnt in given2_counts.items()}

    def ladder(code, table1):
        def predict(x, y, z1, u, w, z2):
            a = table1.get((code[x], code[y], z1), g)
            b = table1.get((code[u], code[w], z2), g)
            return l2_table.get((a, b), g2)
        return predict

    def cand_predict(x, y, z1, u, w, z2):
        if not travel_ok:  # rollback de viaje: viaja la tabla concreta
            return base_table.get((x, y, z1, u, w, z2), g2)
        return ladder(cand_code, code_table)(x, y, z1, u, w, z2)

    def swapped_predict(x, y, z1, u, w, z2):
        a = code_table.get((cand_code[x], cand_code[y], z1), g)
        b = code_table.get((cand_code[u], cand_code[w], z2), g)
        return l2_table.get((b, a), g2)

    def given_predict(x, y, z1, u, w, z2):
        a = given1.get((int(heir_values[x]), int(heir_values[y]), z1), g)
        b = given1.get((int(heir_values[u]), int(heir_values[w]), z2), g)
        return given2.get((a, b), g2)

    arms = {
        "base": lambda x, y, z1, u, w, z2: base_table.get((x, y, z1, u, w, z2), g2),
        "plano": lambda x, y, z1, u, w, z2: flat_table.get(
            (remapped[x], remapped[y], remapped[u], remapped[w], z1, z2), g2),
        "herencia_ciega": ladder(code_of, code_table),
        "destructivo": ladder(remapped, dest_table),
        "candidato": cand_predict,
        "constante": lambda x, y, z1, u, w, z2: g2,
        "orden_barajado": swapped_predict,
        "estructura_dada": given_predict,
        "pieza_apagada": lambda x, y, z1, u, w, z2: base_table.get((x, y, z1, u, w, z2), g2),
    }
    # Retenido nivel 2: cuadruplas nunca vividas, componentes de todas las parejas
    rng_held = np.random.default_rng(30_000 + seed)
    held2 = []
    seen = set()
    while len(held2) < HELD2:
        x, y = pairs[rng_held.integers(len(pairs))]
        u, w = pairs[rng_held.integers(len(pairs))]
        z1, z2 = int(rng_held.integers(2)), int(rng_held.integers(2))
        key = (x, y, z1, u, w, z2)
        if key in seen or key in base_counts:
            continue
        seen.add(key)
        held2.append(key)
    out = {}
    for name, fn in arms.items():
        correct = [fn(x, y, z1, u, w, z2)
                   == int((cls1(heir_values, x, y, z1)
                           + 2 * cls1(heir_values, u, w, z2)) % N_VAL)
                   for (x, y, z1, u, w, z2) in held2]
        energy, alive = 20, True
        for ok in correct:
            energy += 1 if ok else -3
            if energy <= 0:
                alive = False
                break
        acc = sum(correct) / len(correct)
        out[name] = {"accuracy": acc, "pains_per100": 100 * (1 - acc), "alive": alive}
    # No-regresion nivel 1 del candidato
    held1 = [(x, y, z) for (x, y) in held_pairs for z in (0, 1)]
    pred1_cand = (lambda x, y, z: code_table.get((cand_code[x], cand_code[y], z), g)) \
        if travel_ok else (lambda x, y, z: g)
    acc1 = sum(pred1_cand(x, y, z) == cls1(heir_values, x, y, z)
               for x, y, z in held1) / len(held1)
    out["_meta"] = {
        "n_codes": n_codes,
        "bytes_base": HEADER + math.ceil(len(base_table) * 30 / 8),
        "bytes_plano": HEADER + math.ceil(N_SYM * 4 / 8)
                       + math.ceil(len(flat_table) * 22 / 8),
        "bytes_candidato": HEADER + math.ceil(N_SYM * 4 / 8)
                           + math.ceil(n_codes * n_codes * 2 * 4 / 8)
                           + math.ceil(n_classes * n_classes * 4 / 8),
        "travel_ok": travel_ok, "rollback": rollback,
        "acc_nivel1_candidato": acc1,
        "remapped_syms": sum(1 for s in range(N_SYM) if remapped[s] != code_of[s]),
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
    names = ["base", "plano", "herencia_ciega", "destructivo", "candidato",
             "constante", "orden_barajado", "estructura_dada", "pieza_apagada"]
    drift_runs = [run_seed(s, drift=True) for s in range(SEEDS)]
    nodrift_runs = [run_seed(s, drift=False) for s in range(SEEDS)]
    rev_runs = [run_seed(s, drift=True, shuffle_probe=True) for s in range(SEEDS)]
    D, ND = agg(drift_runs, names), agg(nodrift_runs, names)
    rev_acc = float(np.mean([r["candidato"]["accuracy"] for r in rev_runs]))
    meta_d = {k: float(np.mean([r["_meta"][k] for r in drift_runs]))
              for k in drift_runs[0]["_meta"]}
    meta_nd = {k: float(np.mean([r["_meta"][k] for r in nodrift_runs]))
               for k in nodrift_runs[0]["_meta"]}
    piece_off = all(r["pieza_apagada"]["accuracy"] == r["base"]["accuracy"]
                    for r in drift_runs + nodrift_runs)
    gate = {
        "1_deriva_nivel2>=90_min>=80": D["candidato"]["accuracy_mean"] >= 0.90
            and D["candidato"]["accuracy_min"] >= 0.80,
        "2_dolores<=10_supervivencia>=90": D["candidato"]["pains_per100"] <= 10
            and D["candidato"]["survival_pct"] >= 90,
        "3_componer_y_reetiquetar_pagan": D["candidato"]["accuracy_mean"]
            >= D["herencia_ciega"]["accuracy_mean"] + 0.20
            and D["candidato"]["accuracy_mean"] >= D["plano"]["accuracy_mean"] + 0.30
            and D["candidato"]["accuracy_mean"] >= D["base"]["accuracy_mean"] + 0.30,
        "4_no_destruye_lo_ganado": ND["candidato"]["accuracy_mean"] >= 0.90
            and ND["candidato"]["accuracy_mean"]
            >= ND["herencia_ciega"]["accuracy_mean"] - 0.02
            and meta_d["acc_nivel1_candidato"] >= 0.90,
        "5_bytes": meta_d["bytes_candidato"] <= 4096
            and meta_d["bytes_candidato"] <= meta_d["bytes_base"] / 4
            and meta_d["bytes_candidato"] <= meta_d["bytes_plano"] / 2,
        "6_controles": D["constante"]["accuracy_mean"] <= 0.25
            and rev_acc <= D["herencia_ciega"]["accuracy_mean"] + 0.02
            and D["orden_barajado"]["accuracy_mean"] <= 0.25
            and piece_off and D["estructura_dada"]["accuracy_mean"] >= 0.90,
    }
    if all(gate.values()):
        verdict = "POSITIVO"
    elif (D["candidato"]["accuracy_mean"] >= 0.70
          and D["candidato"]["accuracy_mean"]
          >= D["herencia_ciega"]["accuracy_mean"] + 0.10
          and D["candidato"]["accuracy_mean"] >= D["plano"]["accuracy_mean"] + 0.10
          and gate["6_controles"]):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "deriva": D, "sin_deriva": ND,
               "revuelto_deriva_candidato": rev_acc,
               "meta_deriva": meta_d, "meta_sin_deriva": meta_nd,
               "pieza_apagada_exacta": piece_off, "gate": gate,
               "verdict": verdict, "cpu_seconds": time.time() - t0}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
