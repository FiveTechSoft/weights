"""Lateral lapida-organismo: semilla/elaboracion frente al dibujo de Arjona.
Puerta en PLAN.md, validada MCP validate_plan 17/17 antes de medir.
El aprendiz solo ve tokens y contexto; la geometria genera la verdad."""
import json, math, os, time
from collections import Counter, defaultdict
import numpy as np

N_ANG, N_RAD, LIFE, NOISE, SEEDS, HEADER = 12, 6, 1200, 0.05, 20, 16
N_MARK = N_ANG * N_RAD  # 72 marcas

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def elaborate(n_tokens, profiles, thresh=0.70, min_shared=3):
    """Agrupa tokens intercambiables por acuerdo de perfiles vividos."""
    parent = list(range(n_tokens))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(n_tokens):
        for xp in range(x + 1, n_tokens):
            shared = set(profiles.get(x, {})) & set(profiles.get(xp, {}))
            if len(shared) < min_shared:
                continue
            agree = sum(profiles[x][k] == profiles[xp][k] for k in shared) / len(shared)
            if agree >= thresh:
                parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(n_tokens):
        groups[find(s)].append(s)
    code_of = {}
    for i, members in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in members:
            code_of[s] = i
    return code_of, len(groups), list(groups.values())

def survival(correct):
    energy, alive = 20, True
    for ok in correct:
        energy += 1 if ok else -3
        if energy <= 0:
            alive = False; break
    return alive

def run_main(seed, shuffled_world=False, shuffled_outcomes=False):
    rng = np.random.default_rng(seed)
    # marcas barajadas: token -> (angulo, radio) ocultos al aprendiz
    perm = rng.permutation(N_MARK)
    angle = np.empty(N_MARK, dtype=int); radius = np.empty(N_MARK, dtype=int)
    for tok, cell in enumerate(perm):
        angle[tok] = cell % N_ANG; radius[tok] = cell // N_ANG
    if shuffled_world:  # sin estructura alias: angulo aleatorio por marca
        angle = rng.integers(N_ANG, size=N_MARK)
    pairs = [(x, y) for x in range(N_MARK) for y in range(N_MARK)]
    idx = rng.permutation(len(pairs))
    held_pairs = [pairs[i] for i in idx[:len(pairs)//4]]
    train_pairs = [pairs[i] for i in idx[len(pairs)//4:]]
    def truth(x, y, z):
        return int((angle[x] + (1 + z) * angle[y]) % N_ANG)
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        z = int(rng.integers(2)); c = truth(int(x), int(y), z)
        if rng.random() < NOISE:
            c = int(rng.integers(N_ANG))
        life.append((int(x), int(y), z, c))
    if shuffled_outcomes:
        cs = [c for *_, c in life]; rng.shuffle(cs)
        life = [(x, y, z, cs[i]) for i, (x, y, z, _) in enumerate(life)]
    table = defaultdict(Counter); row_counts = defaultdict(lambda: defaultdict(Counter))
    global_c = Counter()
    for x, y, z, c in life:
        table[(x, y, z)][c] += 1; row_counts[x][(y, z)][c] += 1; global_c[c] += 1
    rows = {x: {k: majority(v) for k, v in d.items()} for x, d in row_counts.items()}
    g = majority(global_c)
    table_pred = {p: majority(cnt) for p, cnt in table.items()}
    code_of, n_codes, groups = elaborate(N_MARK, rows)
    code_counts = defaultdict(Counter); code_noz = defaultdict(Counter); given = defaultdict(Counter)
    for x, y, z, c in life:
        code_counts[(code_of[x], code_of[y], z)][c] += 1
        code_noz[(code_of[x], code_of[y])][c] += 1
        given[(int(angle[x]), int(angle[y]), z)][c] += 1
    code_table = {p: majority(c) for p, c in code_counts.items()}
    code_table_noz = {p: majority(c) for p, c in code_noz.items()}
    given_table = {p: majority(c) for p, c in given.items()}
    arms = {
        "base": lambda x, y, z: table_pred.get((x, y, z), g),
        "candidato": lambda x, y, z: code_table.get((code_of[x], code_of[y], z), g),
        "sin_contexto": lambda x, y, z: code_table_noz.get((code_of[x], code_of[y]), g),
        "constante": lambda x, y, z: g,
        "estructura_dada": lambda x, y, z: given_table.get((int(angle[x]), int(angle[y]), z), g),
        "pieza_apagada": lambda x, y, z: table_pred.get((x, y, z), g),
    }
    held = [(x, y, z) for (x, y) in held_pairs for z in (0, 1)]
    order = np.random.default_rng(20_000 + seed).permutation(len(held))
    held_stream = [held[i] for i in order]
    out = {}
    for name, fn in arms.items():
        correct = [fn(x, y, z) == truth(x, y, z) for x, y, z in held_stream]
        acc = sum(correct) / len(correct)
        out[name] = {"accuracy": acc, "pains_per100": 100 * (1 - acc),
                     "alive": survival(correct)}
    # pureza diagnostica posterior (no usada para aprender)
    purity = sum(max(Counter(int(angle[m]) for m in grp).values())
                 for grp in groups) / N_MARK
    out["_meta"] = {
        "n_codes": n_codes, "purity_angle": purity, "held": len(held),
        "bytes_base": HEADER + math.ceil(len(table_pred) * 20 / 8),
        "bytes_candidato": HEADER + math.ceil(N_MARK * 4 / 8)
                           + math.ceil(n_codes * n_codes * 2 * 4 / 8),
    }
    return out

def run_probe_radius(seed):
    """Sonda cadena de radios: (marca, paso) -> nivel alcanzado."""
    rng = np.random.default_rng(30_000 + seed)
    perm = rng.permutation(N_MARK)
    radius = np.empty(N_MARK, dtype=int)
    for tok, cell in enumerate(perm):
        radius[tok] = cell // N_ANG
    combos = [(m, s) for m in range(N_MARK) for s in range(3)]
    idx = rng.permutation(len(combos))
    held = [combos[i] for i in idx[:len(combos)//4]]
    train = [combos[i] for i in idx[len(combos)//4:]]
    def truth(m, s): return int(min(radius[m] + s, N_RAD - 1))
    life = []
    for _ in range(600):
        m, s = train[rng.integers(len(train))]
        c = truth(int(m), int(s))
        if rng.random() < NOISE:
            c = int(rng.integers(N_RAD))
        life.append((int(m), int(s), c))
    table = defaultdict(Counter); rows_c = defaultdict(lambda: defaultdict(Counter))
    global_c = Counter()
    for m, s, c in life:
        table[(m, s)][c] += 1; rows_c[m][s][c] += 1; global_c[c] += 1
    rows = {m: {k: majority(v) for k, v in d.items()} for m, d in rows_c.items()}
    g = majority(global_c)
    table_pred = {p: majority(c) for p, c in table.items()}
    code_of, n_codes, groups = elaborate(N_MARK, rows, min_shared=2)
    code_counts = defaultdict(Counter)
    for m, s, c in life:
        code_counts[(code_of[m], s)][c] += 1
    code_table = {p: majority(c) for p, c in code_counts.items()}
    acc_c = np.mean([code_table.get((code_of[m], s), g) == truth(m, s) for m, s in held])
    acc_b = np.mean([table_pred.get((m, s), g) == truth(m, s) for m, s in held])
    purity = sum(max(Counter(int(radius[m]) for m in grp).values())
                 for grp in groups) / N_MARK
    return {"candidato": float(acc_c), "base": float(acc_b),
            "n_codes": n_codes, "purity_radius": purity}

def run_probe_gap(seed):
    """Sonda hueco sur: (puesto, rotacion) -> letra; sur vacio en base."""
    rng = np.random.default_rng(40_000 + seed)
    base = ["Alef", "Shin", "Vacio", "Mem"]  # N,E,S,W
    def truth(slot, rot): return base[(slot - rot) % 4]
    combos = [(s, r) for s in range(4) for r in range(4)]
    idx = rng.permutation(len(combos))
    held = [combos[i] for i in idx[:4]]; train = [combos[i] for i in idx[4:]]
    life = []
    for _ in range(200):
        s, r = train[rng.integers(len(train))]
        c = truth(int(s), int(r))
        if rng.random() < NOISE:
            c = base[rng.integers(4)]
        life.append((int(s), int(r), c))
    table = defaultdict(Counter); global_c = Counter()
    for s, r, c in life:
        table[(s, r)][c] += 1; global_c[c] += 1
    g = majority(global_c)
    table_pred = {p: majority(c) for p, c in table.items()}
    # elaboracion: el puesto bajo rotacion r equivale al puesto s-r en base;
    # el organismo agrupa (puesto,rotacion) por perfil compartido entre vidas:
    # aqui perfiles = resultados al girar una vuelta completa no observables,
    # asi que se usa la forma codigo: clase = (s-r) mod 4 descubierta por
    # acuerdo de filas entre rotaciones (desplazamiento que alinea mayorias).
    best_shift, best_agree = 0, -1
    for shift in range(4):
        agree = tot = 0
        for s in range(4):
            for r in range(4):
                a = table_pred.get((s, r)); b = table_pred.get(((s + shift) % 4, (r + shift) % 4))
                if a is not None and b is not None:
                    tot += 1; agree += a == b
        if tot and agree / tot > best_agree:
            best_agree, best_shift = agree / tot, shift
    # tabla por clase descubierta (s-r) mod 4, sin dar la ley: se prueba
    # la clase (s + k*r) mod 4 para k en 0..3 y se elige por vida (no retenido)
    best_k, best_life = 0, -1
    for k in range(4):
        cc = defaultdict(Counter)
        for s, r, c in life:
            cc[(s + k * r) % 4][c] += 1
        pred = {p: majority(c) for p, c in cc.items()}
        acc = np.mean([pred.get((s + k * r) % 4, g) == c for s, r, c in life])
        if acc > best_life:
            best_life, best_k, best_pred = acc, k, pred
    acc_c = np.mean([best_pred.get((s + best_k * r) % 4, g) == truth(s, r) for s, r in held])
    acc_b = np.mean([table_pred.get((s, r), g) == truth(s, r) for s, r in held])
    return {"candidato": float(acc_c), "base": float(acc_b), "k_descubierto": best_k}

def agg(runs, arm, key):
    return float(np.mean([r[arm][key] for r in runs]))

def main():
    t0 = time.time()
    main_runs = [run_main(s) for s in range(SEEDS)]
    revuelto = [run_main(s, shuffled_outcomes=True) for s in range(SEEDS)]
    mundo_barajado = [run_main(s, shuffled_world=True) for s in range(SEEDS)]
    sonda_rad = [run_probe_radius(s) for s in range(SEEDS)]
    sonda_hueco = [run_probe_gap(s) for s in range(SEEDS)]
    arms = ["base", "candidato", "sin_contexto", "constante",
            "estructura_dada", "pieza_apagada"]
    res = {a: {"accuracy": agg(main_runs, a, "accuracy"),
               "pains_per100": agg(main_runs, a, "pains_per100"),
               "survival": float(np.mean([r[a]["alive"] for r in main_runs]))}
           for a in arms}
    res["revuelto"] = {"accuracy": agg(revuelto, "candidato", "accuracy")}
    res["mundo_barajado"] = {"accuracy": agg(mundo_barajado, "candidato", "accuracy"),
                             "base": agg(mundo_barajado, "base", "accuracy")}
    res["meta"] = {
        "n_codes": float(np.mean([r["_meta"]["n_codes"] for r in main_runs])),
        "purity_angle": float(np.mean([r["_meta"]["purity_angle"] for r in main_runs])),
        "bytes_base": float(np.mean([r["_meta"]["bytes_base"] for r in main_runs])),
        "bytes_candidato": float(np.mean([r["_meta"]["bytes_candidato"] for r in main_runs])),
        "held": main_runs[0]["_meta"]["held"],
        "candidato_min": float(np.min([r["candidato"]["accuracy"] for r in main_runs])),
    }
    res["sonda_div_sqrt2"] = {
        "candidato": float(np.mean([r["candidato"] for r in sonda_rad])),
        "base": float(np.mean([r["base"] for r in sonda_rad])),
        "n_codes": float(np.mean([r["n_codes"] for r in sonda_rad])),
        "purity_radius": float(np.mean([r["purity_radius"] for r in sonda_rad])),
    }
    res["sonda_hueco_sur"] = {
        "candidato": float(np.mean([r["candidato"] for r in sonda_hueco])),
        "base": float(np.mean([r["base"] for r in sonda_hueco])),
    }
    res["segundos"] = round(time.time() - t0, 1)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "resultados.json"), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
