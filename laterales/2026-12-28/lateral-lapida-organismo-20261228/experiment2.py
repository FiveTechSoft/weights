"""Diagnostico posterior (no cambia la puerta): escala de vida y control
sin estructura tipo W2 (tabla aleatoria por pareja, sin ley de alias).
El control 'mundo barajado' del experimento principal resulto defectuoso:
angulo aleatorio por marca conserva clases de equivalencia (~6 por valor),
asi que la elaboracion extrae igual; se declara y se sustituye el control,
no el umbral."""
import json, os
import numpy as np
import experiment as E
from collections import Counter, defaultdict

def run_w2(seed):
    rng = np.random.default_rng(seed)
    pairs = [(x, y) for x in range(E.N_MARK) for y in range(E.N_MARK)]
    idx = rng.permutation(len(pairs))
    held_pairs = [pairs[i] for i in idx[:len(pairs)//4]]
    train_pairs = [pairs[i] for i in idx[len(pairs)//4:]]
    rand = {(x, y, z): int(rng.integers(E.N_ANG)) for x, y in pairs for z in (0, 1)}
    life = []
    for _ in range(E.LIFE):
        x, y = train_pairs[rng.integers(len(train_pairs))]
        z = int(rng.integers(2)); c = rand[(int(x), int(y), z)]
        if rng.random() < E.NOISE:
            c = int(rng.integers(E.N_ANG))
        life.append((int(x), int(y), z, c))
    rows_c = defaultdict(lambda: defaultdict(Counter)); global_c = Counter()
    for x, y, z, c in life:
        rows_c[x][(y, z)][c] += 1; global_c[c] += 1
    rows = {x: {k: E.majority(v) for k, v in d.items()} for x, d in rows_c.items()}
    g = E.majority(global_c)
    code_of, n_codes, _ = E.elaborate(E.N_MARK, rows)
    cc = defaultdict(Counter)
    for x, y, z, c in life:
        cc[(code_of[x], code_of[y], z)][c] += 1
    code_table = {p: E.majority(c) for p, c in cc.items()}
    held = [(x, y, z) for x, y in held_pairs for z in (0, 1)]
    acc = np.mean([code_table.get((code_of[x], code_of[y], z), g) == rand[(x, y, z)]
                   for x, y, z in held])
    return {"accuracy": float(acc), "n_codes": n_codes}

res = {}
for life_n in (1200, 4800, 12000):
    E.LIFE = life_n
    runs = [E.run_main(s) for s in range(E.SEEDS)]
    res[f"vida_{life_n}"] = {
        "candidato": float(np.mean([r["candidato"]["accuracy"] for r in runs])),
        "base": float(np.mean([r["base"]["accuracy"] for r in runs])),
        "n_codes": float(np.mean([r["_meta"]["n_codes"] for r in runs])),
        "purity": float(np.mean([r["_meta"]["purity_angle"] for r in runs])),
        "survival": float(np.mean([r["candidato"]["alive"] for r in runs])),
        "bytes_candidato": float(np.mean([r["_meta"]["bytes_candidato"] for r in runs])),
    }
E.LIFE = 1200
w2 = [run_w2(s) for s in range(E.SEEDS)]
res["control_w2_sin_estructura"] = {
    "candidato": float(np.mean([r["accuracy"] for r in w2])),
    "n_codes": float(np.mean([r["n_codes"] for r in w2])),
}
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "resultados2.json"), "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print(json.dumps(res, indent=2, ensure_ascii=False))
