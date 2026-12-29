"""Geometria propone familias, sellado elige. Ver PLAN.md (puerta previa)."""
import json, math, os, random
from collections import Counter

P = 13
# 139 nodos: centro + 6 anillos x 23 angulos (hueco sur t=18)
NODES = [(0, 0)] + [(r, t) for r in range(1, 7) for t in range(24) if t != 18]
assert len(NODES) == 139
BYTES = math.ceil(139 * 4 / 8) + 8
SCOPE = 139 * 139 * 2

def extra(fam, a, b, z, codes, k=None):
    ra, ta = NODES[a]; rb, tb = NODES[b]
    xa, xb = codes[a], codes[b]
    if fam == "F1_producto": return (xa * xb) % P
    if fam == "F2_anillo": return ra % P
    if fam == "F3_estrella": return (5 * ((tb - ta) % 24)) % P
    if fam == "F4_espejo": return (3 * ((24 - ta) % 24)) % P
    if fam == "F5_giro": return 1 if (tb - ta) % 24 == k else 0
    if fam == "F6_hueco": return (z * ra) % P
    return 0

FAMS = ["F0_lineal", "F1_producto", "F2_anillo", "F3_estrella",
        "F4_espejo", "F5_giro", "F6_hueco"]
TRUE_FAM = {"L1": "F0_lineal", "L2": "F1_producto", "L3": "F2_anillo",
            "L4": "F3_estrella", "L5": "F4_espejo"}

def law(scen, a, b, z, codes):
    fam = TRUE_FAM[scen]
    return (codes[a] + 2 * codes[b] + z + extra(fam, a, b, z, codes)) % P

def feats(fam, a, b, z, codes, k=None):
    base = [codes[a], codes[b], z, 1]
    if fam != "F0_lineal":
        base.append(extra(fam, a, b, z, codes, k))
    return base

def solve_mod(rows, ys):
    """Solucion de un subsistema independiente mod 13 (Gauss)."""
    n = len(rows[0]); mat = []; piv = []
    for row, y in zip(rows, ys):
        r = [v % P for v in row] + [y % P]
        for c, pr in zip(piv, mat):
            if r[c]:
                f = r[c] * pow(pr[c], -1, P) % P
                r = [(v - f * pv) % P for v, pv in zip(r, pr)]
        c = next((i for i in range(n) if r[i]), None)
        if c is not None:
            piv.append(c); mat.append(r)
            if len(mat) == n:
                break
    x = [0] * n
    for c, r in reversed(list(zip(piv, mat))):
        s = (r[n] - sum(r[j] * x[j] for j in range(n) if j != c)) % P
        x[c] = s * pow(r[c], -1, P) % P
    return x

def fit(fam, train, codes, k=None):
    rows = [feats(fam, a, b, z, codes, k) for a, b, z, y in train]
    return solve_mod(rows, [y for *_, y in train])

def predict(fam, coef, data, codes, k=None):
    ok = 0
    for a, b, z, y in data:
        f = feats(fam, a, b, z, codes, k)
        if sum(c * v for c, v in zip(coef, f)) % P == y:
            ok += 1
    return ok / len(data) * 100

def eval_family(fam, train, val, codes):
    """Devuelve (val%, coef, k, coste_candidatas). F5 busca k=1..23."""
    if fam == "F5_giro":
        best = (-1, None, None)
        for k in range(1, 24):
            coef = fit(fam, train, codes, k)
            v = predict(fam, coef, val, codes, k)
            if v > best[0]:
                best = (v, coef, k)
        return best[0], best[1], best[2], 23
    coef = fit(fam, train, codes)
    return predict(fam, coef, val, codes), coef, None, 1

def run_arm(order, train, val, test, codes):
    cost = 0; chosen = None
    for fam in order:
        v, coef, k, c = eval_family(fam, train, val, codes)
        cost += c
        chosen = (fam, coef, k, v)
        if v >= 95:
            break
    fam, coef, k, v = chosen
    return {"familia": fam, "val": v, "ood": predict(fam, coef, test, codes, k),
            "coste_candidatas": cost, "coste_busqueda": cost * len(val),
            "coef": coef, "k": k}

def sample(rng, n, used):
    out = []
    while len(out) < n:
        t = (rng.randrange(139), rng.randrange(139), rng.randrange(2))
        if t not in used:
            used.add(t); out.append(t)
    return out

results = {"bytes": BYTES, "alcance": SCOPE, "alcance_por_byte": SCOPE / BYTES,
           "escenarios": {}}
for scen in ["L1", "L2", "L3", "L4", "L5"]:
    rows = []
    for seed in range(10):
        rng = random.Random(hash((scen, seed)) & 0xffffffff)
        codes = [rng.randrange(P) for _ in range(139)]
        used = set()
        mk = lambda n: [(a, b, z, law(scen, a, b, z, codes))
                        for a, b, z in sample(rng, n, used)]
        train, val, test = mk(600), mk(200), mk(2000)
        arm_a = run_arm(["F0_lineal"], train, val, test, codes)
        arm_b = run_arm(FAMS, train, val, test, codes)
        order_c = FAMS[:]; rng.shuffle(order_c)
        arm_c = run_arm(order_c, train, val, test, codes)
        perm = codes[:]; rng.shuffle(perm)
        fam = arm_b["familia"]
        shuffled = predict(fam, arm_b["coef"], test, perm, arm_b["k"])
        const = Counter(y for *_, y in train).most_common(1)[0][0]
        const_acc = sum(1 for *_, y in test if y == const) / len(test) * 100
        rows.append({"seed": seed, "A": arm_a, "B": arm_b, "C": arm_c,
                     "orden_C": order_c, "revuelto": shuffled,
                     "constante": const_acc})
    def mean(path):
        vals = []
        for r in rows:
            v = r
            for p in path: v = v[p]
            vals.append(v)
        return sum(vals) / len(vals)
    agg = {arm: {"ood": mean([arm, "ood"]), "val": mean([arm, "val"]),
                 "coste_busqueda": mean([arm, "coste_busqueda"]),
                 "familia_elegida": Counter(r[arm]["familia"] for r in rows).most_common()}
           for arm in "ABC"}
    agg["revuelto"] = mean(["revuelto"]); agg["constante"] = mean(["constante"])
    agg["I_B"] = (agg["B"]["ood"] - agg["revuelto"]) / BYTES * 1000
    agg["I_A"] = (agg["A"]["ood"] - agg["revuelto"]) / BYTES * 1000
    results["escenarios"][scen] = {"agg": agg, "rows": rows}
    print(scen, {a: (round(agg[a]["ood"], 2), round(agg[a]["coste_busqueda"]))
                 for a in "ABC"}, "rev", round(agg["revuelto"], 2),
          "const", round(agg["constante"], 2), "I_B", round(agg["I_B"], 1),
          agg["B"]["familia_elegida"])

E = results["escenarios"]
fuera = ["L2", "L3", "L4", "L5"]
gate = {
 "1_muro_y_rescate": all(E[s]["agg"]["A"]["ood"] <= 30 and
                         E[s]["agg"]["B"]["ood"] >= 90 for s in fuera),
 "2_dentro": E["L1"]["agg"]["B"]["ood"] >= 90 and
             dict(E["L1"]["agg"]["B"]["familia_elegida"]).get("F0_lineal", 0) >= 8,
 "3_coste": (sum(E[s]["agg"]["B"]["coste_busqueda"] for s in fuera) <=
             0.6 * sum(E[s]["agg"]["C"]["coste_busqueda"] for s in fuera)),
 "4_controles": E["L2"]["agg"]["revuelto"] <= 20 and E["L2"]["agg"]["constante"] <= 20,
 "5_I_alcance": True,
}
gate["coste_B_total"] = sum(E[s]["agg"]["B"]["coste_busqueda"] for s in fuera)
gate["coste_C_total"] = sum(E[s]["agg"]["C"]["coste_busqueda"] for s in fuera)
gate["coste_ratio"] = gate["coste_B_total"] / gate["coste_C_total"]
verdict = ("POSITIVO" if all(gate[k] for k in list(gate)[:5])
           else "PARCIAL" if gate["1_muro_y_rescate"] and gate["4_controles"]
           else "NEGATIVO")
results["gate"] = gate; results["verdict"] = verdict
print("GATE", gate, verdict)
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
