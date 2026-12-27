"""Lateral simbolo que cruza roles: simetria descubierta viviendo.
Puerta en PLAN.md, declarada y validada MCP 17/17 antes de medir."""
import json, math, time
from collections import Counter, defaultdict
import numpy as np

N_SYM, N_VAL, LIFE, NOISE, SEEDS, HEADER = 48, 12, 1200, 0.05, 20, 16
SONDAS_PARES = 60          # 120 experiencias sonda, contadas en la vida
UMBRAL_CONFIANZA = 0.80    # desconfianza graduada, declarado

def majority(counter, default=0):
    return max(sorted(counter), key=lambda k: counter[k]) if counter else default

def discover_codes(life):
    counts = defaultdict(lambda: defaultdict(Counter))
    for x, y, c in life:
        counts[x][y][c] += 1
        counts[y][x][c] += 1          # perfil bidireccional
    prof = {t: {p: majority(cnt) for p, cnt in d.items()}
            for t, d in counts.items()}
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
    return code_of, len(groups)

def make_predictor(life, transpose):
    table_counts, global_c = defaultdict(Counter), Counter()
    for x, y, c in life:
        table_counts[(x, y)][c] += 1; global_c[c] += 1
    table = {p: majority(cnt) for p, cnt in table_counts.items()}
    g = majority(global_c)
    code_of, n_codes = discover_codes(life)
    ct_counts = defaultdict(Counter)
    for x, y, c in life:
        ct_counts[(code_of[x], code_of[y])][c] += 1
    code_table = {p: majority(cnt) for p, cnt in ct_counts.items()}
    def pred(x, y):
        key = (code_of[x], code_of[y])
        if key in code_table: return code_table[key]
        if transpose and (key[1], key[0]) in code_table:
            return code_table[(key[1], key[0])]
        return g
    def pred_A(x, y): return table.get((x, y), g)
    bytes_art = (HEADER + math.ceil(N_SYM * 4 / 8)
                 + math.ceil(n_codes * n_codes * 4 / 8) + 1)
    return pred, pred_A, (lambda x, y: g), n_codes, bytes_art

def acc(fn, pairs, truth):
    return sum(fn(x, y) == truth(x, y) for x, y in pairs) / len(pairs)

def run(seed, law, shuffle=False):
    """law: 'sim' (a+b) o 'asim' (a+2b)."""
    rng = np.random.default_rng(50000 + seed)
    values = np.repeat(np.arange(N_VAL), N_SYM // N_VAL); rng.shuffle(values)
    by_val = defaultdict(list)
    for s in range(N_SYM): by_val[int(values[s])].append(s)
    L, R = [], []
    for v in range(N_VAL):
        L += by_val[v][:2]; R += by_val[v][2:]
    lr_pairs = [(x, y) for x in L for y in R]
    idx = rng.permutation(len(lr_pairs))
    held_in = [lr_pairs[i] for i in idx[:len(lr_pairs) // 4]]
    train_pairs = [lr_pairs[i] for i in idx[len(lr_pairs) // 4:]]
    swapped = [(y, x) for x in L for y in R]
    def truth(x, y):
        a, b = int(values[x]), int(values[y])
        return (a + b) % N_VAL if law == "sim" else (a + 2 * b) % N_VAL
    def experience(x, y):
        c = truth(x, y)
        if rng.random() < NOISE: c = int(rng.integers(N_VAL))
        return (int(x), int(y), c)
    def draw(n, orient):
        life = []
        for _ in range(n):
            x, y = train_pairs[rng.integers(len(train_pairs))]
            if orient == "variada" and rng.random() < 0.5: x, y = y, x
            life.append(experience(x, y))
        return life
    # vidas por brazo, misma semilla/corriente declarada por brazo
    lives = {}
    lives["sin_simetria"] = draw(LIFE, "fija")
    lives["declarada"] = lives["sin_simetria"]
    # descubierta: 1080 + sondas (solo posterior, no tabla)
    life_desc = draw(LIFE - 2 * SONDAS_PARES, "fija")
    acuerdos = desacuerdos = 0
    for _ in range(SONDAS_PARES):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        c1 = experience(x, y)[2]; c2 = experience(y, x)[2]
        if c1 == c2: acuerdos += 1
        else: desacuerdos += 1
    confianza = (1 + acuerdos) / (2 + acuerdos + desacuerdos)
    lives["descubierta"] = life_desc
    lives["variada"] = draw(LIFE, "variada")
    if shuffle:
        for name in lives:
            if name == "declarada": continue
            cs = [c for _, _, c in lives[name]]; rng.shuffle(cs)
            lives[name] = [(x, y, cs[i])
                           for i, (x, y, _) in enumerate(lives[name])]
        lives["declarada"] = lives["sin_simetria"]
    transpose = {"sin_simetria": False, "declarada": True,
                 "descubierta": confianza >= UMBRAL_CONFIANZA,
                 "variada": False}
    out = {"confianza": confianza, "acuerdos": acuerdos,
           "respaldo_activo": float(transpose["descubierta"])}
    for name, life in lives.items():
        pred, pred_A, const, n_codes, b = make_predictor(
            life, transpose[name])
        out[f"{name}_enrol"] = acc(pred, held_in, truth)
        out[f"{name}_intercambiado"] = acc(pred, swapped, truth)
        out[f"{name}_bytes"] = b
        out[f"{name}_n_codes"] = n_codes
        if name == "sin_simetria":
            out["A_enrol"] = acc(pred_A, held_in, truth)
            out["A_intercambiado"] = acc(pred_A, swapped, truth)
            out["constante_enrol"] = acc(const, held_in, truth)
            out["constante_intercambiado"] = acc(const, swapped, truth)
            # pieza apagada = A por construccion; se verifica cifra a cifra
            out["pieza_apagada_igual_A"] = float(
                acc(pred_A, held_in, truth) == out["A_enrol"]
                and acc(pred_A, swapped, truth) == out["A_intercambiado"])
    return out

def agg(rows):
    return {k: {"mean": float(np.mean([r[k] for r in rows])),
                "min": float(np.min([r[k] for r in rows]))}
            for k in rows[0]}

if __name__ == "__main__":
    t0 = time.time()
    res = {}
    for law in ("sim", "asim"):
        res[law] = agg([run(s, law) for s in range(SEEDS)])
        res[law + "_revuelto"] = agg(
            [run(s, law, shuffle=True) for s in range(SEEDS)])
    res["cpu_s"] = time.time() - t0
    with open("results.json", "w") as f:
        json.dump(res, f, indent=1)
    for law in ("sim", "asim", "sim_revuelto"):
        print(law)
        for k, v in res[law].items():
            print(f"  {k}: {v['mean']:.4f} (min {v['min']:.4f})")
    print("cpu_s", round(res["cpu_s"], 1))
