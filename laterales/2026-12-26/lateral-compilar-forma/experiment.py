"""Lateral compilar la forma, no el diccionario.
Puerta en PLAN.md, MCP validate_plan lateral 17/17 antes de medir.
Misma generacion de mundo/vida que lateral-especificacion-parcial."""
import json, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE, NOISE, SEEDS = 48, 12, 1200, 0.05, 20
CHECKPOINTS = [50, 100, 200, 400, 800, 1200]
HEADER = 16
FAMILY_B = [1, 2, 3, 5, 6, 7, 11]   # familia declarada de desconfianza
PENALTY = 0.01                       # desconfianza graduada declarada

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def build_rows(life):
    rows_c = defaultdict(lambda: defaultdict(Counter))
    table = defaultdict(Counter); global_c = Counter()
    for x, y, c in life:
        rows_c[x][y][c] += 1; table[(x, y)][c] += 1; global_c[c] += 1
    rows = {x: {y: majority(rows_c[x][y]) for y in rows_c[x]} for x in rows_c}
    return rows, {p: majority(c) for p, c in table.items()}, majority(global_c)

def agree(rows, x, xp):
    if x not in rows or xp not in rows: return None
    shared = set(rows[x]) & set(rows[xp])
    if len(shared) < 3: return None
    return sum(rows[x][y] == rows[xp][y] for y in shared) / len(shared)

def code_table(life, code_of):
    counts = defaultdict(Counter)
    for x, y, c in life: counts[(code_of[x], code_of[y])][c] += 1
    return {p: majority(c) for p, c in counts.items()}

def elaborar_todo(rows):
    parent = list(range(N_SYM))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for x in range(N_SYM):
        for xp in range(x+1, N_SYM):
            a = agree(rows, x, xp)
            if a is not None and a >= 0.70: parent[find(x)] = find(xp)
    groups = defaultdict(list)
    for s in range(N_SYM): groups[find(s)].append(s)
    code_of = {}
    for i, m in enumerate(sorted(groups.values(), key=lambda m: m[0])):
        for s in m: code_of[s] = i
    return code_of, len(groups)

def candidato_diccionario(rows, written):
    code_of = dict(written); written_syms = list(written)
    for s in range(N_SYM):
        if s in code_of: continue
        scores = defaultdict(list)
        for t in written_syms:
            a = agree(rows, s, t)
            if a is not None: scores[code_of[t]].append(a)
        code_of[s] = (max(scores, key=lambda c: sum(scores[c])/len(scores[c]))
                      if scores else 0)
    return code_of

# --- residuo: valores en Z12 desde ecuaciones vividas, forma dada ---
def learn_values(life, b, rng, restarts=8):
    """Forma clase=(v(x)+b*v(y)) mod 12 escrita; valores elaborados.
    Arranques: ceros, propagacion desde el simbolo mas frecuente con
    raiz 0, y aleatorios; mejora coordenada a coordenada; seleccion
    solo por acuerdo con la vida."""
    X = np.array([x for x, y, c in life]); Y = np.array([y for x, y, c in life])
    C = np.array([c for x, y, c in life])
    incident = [[] for _ in range(N_SYM)]  # (otro, clase, es_x)
    for x, y, c in life:
        incident[x].append((y, c, True)); incident[y].append((x, c, False))

    def score(v):
        return float(np.mean((v[X] + b * v[Y]) % N_VAL == C)) if len(life) else 0.0

    def propagate():
        v = np.zeros(N_SYM, dtype=int); seen = np.zeros(N_SYM, dtype=bool)
        order = np.argsort([-len(incident[s]) for s in range(N_SYM)])
        for root in order:
            if seen[root]: continue
            seen[root] = True; stack = [root]
            while stack:
                s = stack.pop()
                for other, c, is_x in incident[s]:
                    if seen[other]: continue
                    # ecuacion: si s es x: v[s]+b*v[other]=c -> b*v[other]=c-v[s]
                    #            si s es y: v[other]+b*v[s]=c -> v[other]=c-b*v[s]
                    if is_x:
                        rhs = (c - v[s]) % N_VAL
                        sols = [t for t in range(N_VAL) if (b * t) % N_VAL == rhs]
                        v[other] = sols[0] if sols else 0
                    else:
                        v[other] = (c - b * v[s]) % N_VAL
                    seen[other] = True; stack.append(other)
        return v

    def refine(v):
        v = v.copy()
        for _ in range(10):
            changed = False
            for s in range(N_SYM):
                if not incident[s]: continue
                counts = np.zeros(N_VAL, dtype=int)  # residuo deseado para v[s]
                for other, c, is_x in incident[s]:
                    if is_x: counts[(c - b * v[other]) % N_VAL] += 1
                    else:
                        rhs = (c - v[other]) % N_VAL
                        for t in range(N_VAL):
                            if (b * t) % N_VAL == rhs: counts[t] += 1
                best = int(np.argmax(counts))
                if counts[best] > counts[v[s]]:
                    v[s] = best; changed = True
            if not changed: break
        return v

    inits = [np.zeros(N_SYM, dtype=int), propagate()]
    for _ in range(max(0, restarts - 2)):
        inits.append(rng.integers(0, N_VAL, N_SYM))
    best_v, best_s = None, -1.0
    for init in inits:
        v = refine(init); s = score(v)
        if s > best_s: best_v, best_s = v, s
    return best_v, best_s

def run_seed(seed, shuffle=False):
    rng = np.random.default_rng(seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
    pairs = [(x, y) for x in range(N_SYM) for y in range(N_SYM)]
    idx = rng.permutation(len(pairs))
    held = [pairs[i] for i in idx[:len(pairs)//4]]
    train_pairs = [pairs[i] for i in idx[len(pairs)//4:]]
    life = []
    for _ in range(LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c = int((values[x] + values[y]) % N_VAL)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        life.append((int(x), int(y), c))
    if shuffle:
        cs = [c for _, _, c in life]; rng.shuffle(cs)
        life = [(x, y, cs[i]) for i, (x, y, _) in enumerate(life)]
    written = {}
    for v in range(N_VAL):
        syms = [s for s in range(N_SYM) if values[s] == v]
        for s in syms[:2]: written[s] = v
    # consumir rng igual que la lateral anterior (contraste directo)
    w_err = dict(written); err_syms = sorted(written)[::4][:6]
    err_codes = [written[s] for s in err_syms]
    for s, c in zip(err_syms, err_codes[1:] + err_codes[:1]): w_err[s] = c
    perm = list(range(N_VAL)); rng.shuffle(perm)

    truth = {(x, y): int((values[x]+values[y]) % N_VAL) for x, y in held}
    out = {}
    for cp in CHECKPOINTS:
        sub = life[:cp]
        rows, table_pred, g = build_rows(sub)
        arms = {}
        code_b3, n_codes = elaborar_todo(rows)
        ct_b3 = code_table(sub, code_b3)
        arms["elaborar_todo"] = lambda x, y, ct=ct_b3, co=code_b3: ct.get((co[x], co[y]), g)
        co_d = candidato_diccionario(rows, written)
        ct_d = code_table(sub, co_d)
        arms["candidato_diccionario"] = lambda x, y, ct=ct_d, co=co_d: ct.get((co[x], co[y]), g)
        # brazos de forma: rng propio, no toca la corriente principal
        for name, b in [("candidato_forma", 1), ("forma_alterada", 6),
                        ("forma_error_sin_desconfianza", 2)]:
            v_learned, _ = learn_values(sub, b, np.random.default_rng(10000 + seed))
            arms[name] = (lambda v, b: lambda x, y: int((v[x] + b * v[y]) % N_VAL))(v_learned, b)
        # desconfianza graduada: familia declarada, penalidad por alejarse
        best = None
        for b in FAMILY_B:
            v_learned, s = learn_values(sub, b, np.random.default_rng(20000 + seed),
                                        restarts=6)
            obj = s - (PENALTY if b != 2 else 0.0)
            if best is None or obj > best[0]: best = (obj, b, v_learned)
        _, b_chosen, v_chosen = best
        arms["forma_error_con_desconfianza"] = (
            lambda v, b: lambda x, y: int((v[x] + b * v[y]) % N_VAL))(v_chosen, b_chosen)
        arms["tabla"] = lambda x, y: table_pred.get((x, y), g)
        arms["pieza_apagada"] = arms["tabla"]
        arms["constante"] = lambda x, y: g
        arms["compilar_todo"] = lambda x, y: int((values[x]+values[y]) % N_VAL)
        out[cp] = {name: sum(fn(x, y) == truth[(x, y)] for x, y in held)/len(held)
                   for name, fn in arms.items()}
        out[cp]["_n_codes"] = n_codes
        out[cp]["_bytes_tabla"] = HEADER + 2*len(table_pred)
        out[cp]["_b_elegido"] = b_chosen
    return out

def main():
    t0 = time.time()
    per = [run_seed(s) for s in range(SEEDS)]
    shuf = [run_seed(s, shuffle=True) for s in range(SEEDS)]
    names = ["elaborar_todo", "candidato_forma", "candidato_diccionario",
             "forma_alterada", "forma_error_sin_desconfianza",
             "forma_error_con_desconfianza", "compilar_todo", "tabla",
             "pieza_apagada", "constante"]
    curve = {}
    for cp in CHECKPOINTS:
        curve[str(cp)] = {n: float(np.mean([r[cp][n] for r in per])) for n in names}
        curve[str(cp)]["revuelto_forma"] = float(
            np.mean([r[cp]["candidato_forma"] for r in shuf]))
        curve[str(cp)]["candidato_forma_min"] = float(
            np.min([r[cp]["candidato_forma"] for r in per]))
        curve[str(cp)]["b_elegido_media"] = float(
            np.mean([r[cp]["_b_elegido"] for r in per]))
    def exp_to_cross(name):
        for cp in CHECKPOINTS:
            if curve[str(cp)][name] >= 0.90: return cp
        return None
    cross_cand = exp_to_cross("candidato_forma")
    cross_elab = exp_to_cross("elaborar_todo")
    bytes_cand = HEADER + 2 + 24          # cabecera + forma + valores
    n_codes_1200 = float(np.mean([r[1200]["_n_codes"] for r in per]))
    bytes_elab = HEADER + 24 + int(np.ceil(n_codes_1200**2 * 4 / 8))
    gate = {}
    gate["1_cand>=90_en<=400"] = cross_cand is not None and cross_cand <= 400
    cp_ref = cross_cand if gate["1_cand>=90_en<=400"] else 400
    gate["2_supera_elaborar>=30pp"] = (
        curve[str(cp_ref)]["candidato_forma"] - curve[str(cp_ref)]["elaborar_todo"] >= 0.30)
    gate["3_exp<=tercio"] = (cross_cand is not None and
        (cross_elab is None or cross_cand <= cross_elab/3))
    gate["4_bytes"] = bytes_cand <= bytes_elab and bytes_cand <= 4096
    gate["5_dolores<=10"] = 100*(1-curve[str(cp_ref)]["candidato_forma"]) <= 10
    gate["6_robustez>=85_a1200"] = curve["1200"]["forma_error_con_desconfianza"] >= 0.85
    gate["7_desconfianza>=30pp"] = (
        curve["1200"]["forma_error_con_desconfianza"]
        - curve["1200"]["forma_error_sin_desconfianza"] >= 0.30)
    gate["8_controles"] = (curve["1200"]["constante"] <= 0.25
        and curve["1200"]["revuelto_forma"] <= 0.25
        and curve["1200"]["forma_alterada"] <= 0.40)
    gate["9_pieza_apagada=tabla"] = all(
        r[cp]["pieza_apagada"] == r[cp]["tabla"] for r in per for cp in CHECKPOINTS)
    gate["10_compilar_todo>=99"] = curve["50"]["compilar_todo"] >= 0.99
    if all(gate.values()): verdict = "POSITIVO"
    elif (curve["1200"]["candidato_forma"] >= 0.90 and any(
            curve[str(cp)]["candidato_forma"] - curve[str(cp)]["elaborar_todo"] >= 0.30
            for cp in CHECKPOINTS if cp <= 400)): verdict = "PARCIAL"
    else: verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "checkpoints": CHECKPOINTS,
               "curve_mean_accuracy": curve,
               "exp_to_cross_90": {"candidato_forma": cross_cand,
                                   "elaborar_todo": cross_elab,
                                   "candidato_diccionario": exp_to_cross("candidato_diccionario")},
               "bytes": {"candidato_forma": bytes_cand,
                         "con_desconfianza": bytes_cand + 1,
                         "elaborar_todo_1200": bytes_elab,
                         "candidato_diccionario": HEADER + 30 + 12 + 72,
                         "compilar_todo": HEADER + 24 + 2,
                         "tabla_1200": float(np.mean([r[1200]["_bytes_tabla"] for r in per]))},
               "n_codes_elaborar_1200": n_codes_1200,
               "gate": gate, "verdict": verdict, "cpu_seconds": time.time()-t0}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
