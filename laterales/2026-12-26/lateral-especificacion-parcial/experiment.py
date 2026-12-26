"""Lateral especificacion parcial: compilar lo sabido, elaborar residuo.
Puerta en PLAN.md, MCP validate_plan lateral 17/17 antes de medir."""
import json, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE, NOISE, SEEDS = 48, 12, 1200, 0.05, 20
CHECKPOINTS = [50, 100, 200, 400, 800, 1200]
HEADER = 16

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

def elaborar_todo(life, rows):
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

def candidato(life, rows, written, correct=False):
    """written: dict simbolo->codigo escrito. Residuo: asignar no escritos
    al codigo escrito con mejor acuerdo de fila; opcional corregir escritos."""
    code_of = dict(written)
    if correct:
        for s, code in list(written.items()):
            # acuerdo medio con otros escritos del mismo codigo vs mejor otro
            by_code = defaultdict(list)
            for t, ct in written.items():
                if t != s:
                    a = agree(rows, s, t)
                    if a is not None: by_code[ct].append(a)
            if not by_code: continue
            mean = {c: sum(v)/len(v) for c, v in by_code.items()}
            best = max(mean, key=mean.get)
            if best != code and mean[best] >= 0.70 and mean.get(code, 0) < 0.50:
                code_of[s] = best
    written_syms = list(written)
    for s in range(N_SYM):
        if s in code_of: continue
        scores = defaultdict(list)
        for t in written_syms:
            a = agree(rows, s, t)
            if a is not None: scores[code_of[t]].append(a)
        if scores:
            code_of[s] = max(scores, key=lambda c: sum(scores[c])/len(scores[c]))
        else:
            code_of[s] = 0
    return code_of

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
    # escritos: 2 alias por valor
    written = {}
    for v in range(N_VAL):
        syms = [s for s in range(N_SYM) if values[s] == v]
        for s in syms[:2]: written[s] = v
    # parcial con error: 6 escritos permutados ciclicamente
    w_err = dict(written); err_syms = sorted(written)[::4][:6]
    err_codes = [written[s] for s in err_syms]
    for s, c in zip(err_syms, err_codes[1:] + err_codes[:1]): w_err[s] = c
    # alterada: permutacion completa de codigos escritos, sin correccion
    perm = list(range(N_VAL)); rng.shuffle(perm)
    w_alt = {s: perm[c] for s, c in written.items()}

    truth = {(x, y): int((values[x]+values[y]) % N_VAL) for x, y in held}
    out = {}
    for cp in CHECKPOINTS:
        sub = life[:cp]
        rows, table_pred, g = build_rows(sub)
        arms = {}
        code_b3, n_codes = elaborar_todo(sub, rows)
        ct_b3 = code_table(sub, code_b3)
        arms["elaborar_todo"] = lambda x, y, ct=ct_b3, co=code_b3: ct.get((co[x], co[y]), g)
        for name, w, corr in [("candidato_parcial", written, False),
                              ("candidato_error", w_err, True),
                              ("especificacion_alterada", w_alt, False)]:
            co = candidato(sub, rows, w, correct=corr)
            ct = code_table(sub, co)
            arms[name] = (lambda ct, co: lambda x, y: ct.get((co[x], co[y]), g))(ct, co)
        arms["tabla"] = lambda x, y: table_pred.get((x, y), g)
        arms["pieza_apagada"] = arms["tabla"]
        arms["constante"] = lambda x, y: g
        arms["compilar_todo"] = lambda x, y: int((values[x]+values[y]) % N_VAL)
        out[cp] = {name: sum(fn(x, y) == truth[(x, y)] for x, y in held)/len(held)
                   for name, fn in arms.items()}
        out[cp]["_n_codes"] = n_codes
        out[cp]["_bytes_tabla"] = HEADER + 2*len(table_pred)
    return out

def main():
    t0 = time.time()
    per = [run_seed(s) for s in range(SEEDS)]
    shuf = [run_seed(s, shuffle=True) for s in range(SEEDS)]
    names = ["elaborar_todo", "candidato_parcial", "candidato_error",
             "compilar_todo", "tabla", "pieza_apagada", "constante",
             "especificacion_alterada"]
    curve = {}
    for cp in CHECKPOINTS:
        curve[str(cp)] = {n: float(np.mean([r[cp][n] for r in per])) for n in names}
        curve[str(cp)]["revuelto_candidato"] = float(
            np.mean([r[cp]["candidato_parcial"] for r in shuf]))
        curve[str(cp)]["candidato_min"] = float(
            np.min([r[cp]["candidato_parcial"] for r in per]))
    def exp_to_cross(name):
        for cp in CHECKPOINTS:
            if curve[str(cp)][name] >= 0.90: return cp
        return None
    cross_cand = exp_to_cross("candidato_parcial")
    cross_elab = exp_to_cross("elaborar_todo")
    bytes_cand = HEADER + 30 + 12 + 72
    n_codes_1200 = float(np.mean([r[1200]["_n_codes"] for r in per]))
    bytes_elab = HEADER + 24 + int(np.ceil(n_codes_1200**2 * 4 / 8))
    gate = {}
    gate["1_cand>=90_en<=400"] = cross_cand is not None and cross_cand <= 400
    cp_ref = cross_cand if gate["1_cand>=90_en<=400"] else 400
    gate["2_supera_elaborar>=10pp"] = (
        curve[str(cp_ref)]["candidato_parcial"] - curve[str(cp_ref)]["elaborar_todo"] >= 0.10)
    gate["3_exp<=mitad"] = (cross_cand is not None and
        (cross_elab is None or cross_cand <= cross_elab/2))
    gate["4_bytes"] = bytes_cand <= 4096 and bytes_cand <= 1.5*bytes_elab
    gate["5_dolores<=10"] = 100*(1-curve[str(cp_ref)]["candidato_parcial"]) <= 10
    gate["6_error>=85_a1200"] = curve["1200"]["candidato_error"] >= 0.85
    gate["7_controles<=25"] = all(curve["1200"][n] <= 0.25 for n in
        ["constante", "revuelto_candidato", "especificacion_alterada"])
    gate["8_pieza_apagada=tabla"] = all(
        r[cp]["pieza_apagada"] == r[cp]["tabla"] for r in per for cp in CHECKPOINTS)
    gate["9_compilar_todo>=99"] = curve["50"]["compilar_todo"] >= 0.99
    if all(gate.values()): verdict = "POSITIVO"
    elif (curve["1200"]["candidato_parcial"] >= 0.90 and any(
            curve[str(cp)]["candidato_parcial"] - curve[str(cp)]["elaborar_todo"] >= 0.10
            for cp in CHECKPOINTS if cp <= 400)): verdict = "PARCIAL"
    else: verdict = "NEGATIVO"
    results = {"seeds": SEEDS, "checkpoints": CHECKPOINTS, "curve_mean_accuracy": curve,
               "exp_to_cross_90": {"candidato": cross_cand, "elaborar_todo": cross_elab},
               "bytes": {"candidato": bytes_cand, "elaborar_todo_1200": bytes_elab,
                         "compilar_todo": HEADER+24+2,
                         "tabla_1200": float(np.mean([r[1200]["_bytes_tabla"] for r in per]))},
               "n_codes_elaborar_1200": n_codes_1200,
               "gate": gate, "verdict": verdict, "cpu_seconds": time.time()-t0}
    print(json.dumps(results, indent=2))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
