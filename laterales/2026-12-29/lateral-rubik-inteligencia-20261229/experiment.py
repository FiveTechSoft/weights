"""Rubik 2x2: aprendiz deduce permutaciones de giros desde transiciones
vividas (colores), sin geometria. Sellado: mezclas nunca vividas."""
import json, os, random
from collections import Counter

# --- Oraculo del mundo (el aprendiz no ve esto) ---
# Posiciones: (cubito, normal). Color inicial = normal.
cubies = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
positions = []
for c in cubies:
    for axis in range(3):
        n = [0, 0, 0]; n[axis] = c[axis]
        positions.append((c, tuple(n)))
assert len(positions) == 24
COLOR = {(1,0,0):0, (-1,0,0):1, (0,1,0):2, (0,-1,0):3, (0,0,1):4, (0,0,-1):5}
solved = tuple(COLOR[n] for _, n in positions)
pos_index = {p: i for i, p in enumerate(positions)}

def rot(v, axis):  # -90 grados alrededor de +axis (horario mirando desde +axis)
    x, y, z = v
    if axis == 0: return (x, z, -y)
    if axis == 1: return (-z, y, x)
    return (y, -x, z)

def true_perm(axis):  # perm[destino] = origen
    perm = list(range(24))
    for i, (c, n) in enumerate(positions):
        if c[axis] == 1:
            j = pos_index[(rot(c, axis), rot(n, axis))]
            perm[j] = i
    return perm

TRUE = {m: true_perm(a) for m, a in zip("URF", range(3))}
def invert(p):
    inv = [0]*24
    for d, s in enumerate(p): inv[s] = d
    return inv
MOVES = {}
for m in "URF":
    MOVES[m] = TRUE[m]; MOVES[m + "'"] = invert(TRUE[m])

def apply(state, perm):
    return tuple(state[perm[d]] for d in range(24))

# --- Aprendiz: solo transiciones de colores vividas ---
def learn(transitions):
    """transitions: lista (estado, giro, estado2). Devuelve permutaciones
    aprendidas U/R/F y cuantas posiciones quedaron unicas."""
    learned, unique = {}, 0
    for m in "URF":
        tr = [(s, s2) for s, g, s2 in transitions if g == m]
        perm = []
        for d in range(24):
            cand = [s for s in range(24)
                    if all(s2[d] == s1[s] for s1, s2 in tr)]
            if len(cand) == 1: unique += 1
            perm.append(cand[0] if cand else d)
        learned[m] = perm
    return learned, unique

def predict(perms, seq):
    state = solved
    for g in seq:
        p = perms[g[0]] if len(g) == 1 else invert(perms[g[0]])
        state = apply(state, p)
    return state

results = {"seeds": []}
LIFE = 900  # transiciones vividas por semilla (300 por generador aprox)
for seed in range(10):
    rng = random.Random(1000 + seed)
    # Vida: paseos aleatorios, giros generadores e inversos vividos,
    # aprendizaje solo de generadores (inverso deducido).
    transitions, state = [], solved
    for _ in range(LIFE):
        g = rng.choice(list(MOVES))
        nxt = apply(state, MOVES[g])
        transitions.append((state, g, nxt))
        state = nxt
        if rng.random() < 0.05: state = solved
    learned, unique = learn(transitions)
    # Controles
    shuffled = {}
    for m in "URF":
        p = learned[m][:]
        rng.shuffle(p); shuffled[m] = p
    majority = [Counter(s[d] for s, _, _ in transitions).most_common(1)[0][0]
                for d in range(24)]
    table_states = {s for s, _, _ in transitions}
    table_bytes = len(table_states) * 24
    # Sellado: 200 mezclas de 10 giros, semilla distinta
    srng = random.Random(5000 + seed)
    arms = {"ood": [0, 0], "exact": 0, "revuelto": [0, 0],
            "constante": [0, 0], "tabla": [0, 0]}
    for _ in range(200):
        seq = [srng.choice(list(MOVES)) for _ in range(10)]
        truth = predict(TRUE, seq)
        for name, perms in (("ood", learned), ("revuelto", shuffled)):
            pred = predict(perms, seq)
            arms[name][0] += sum(a == b for a, b in zip(pred, truth))
            arms[name][1] += 24
            if name == "ood" and pred == truth: arms["exact"] += 1
        for name, pred in (("constante", tuple(majority)),
                           ("tabla", truth if truth in table_states
                            else tuple(majority))):
            arms[name][0] += sum(a == b for a, b in zip(pred, truth))
            arms[name][1] += 24
    r = {"seed": seed, "unique_positions": unique,
         "ood_pct": 100*arms["ood"][0]/arms["ood"][1],
         "exact_pct": 100*arms["exact"]/200,
         "revuelto_pct": 100*arms["revuelto"][0]/arms["revuelto"][1],
         "constante_pct": 100*arms["constante"][0]/arms["constante"][1],
         "tabla_pct": 100*arms["tabla"][0]/arms["tabla"][1],
         "table_bytes": table_bytes, "life_transitions": LIFE}
    results["seeds"].append(r)
    print(r)

def mean(k): return sum(r[k] for r in results["seeds"])/10
BYTES = 72
summary = {k: mean(k) for k in
           ("ood_pct", "exact_pct", "revuelto_pct", "constante_pct",
            "tabla_pct", "unique_positions", "table_bytes")}
summary["bytes"] = BYTES
summary["I"] = (summary["ood_pct"] - summary["revuelto_pct"]) / BYTES * 1000
summary["alcance"] = 3674160
summary["alcance_por_byte"] = 3674160 / BYTES
summary["tabla_x_bytes"] = summary["table_bytes"] / BYTES
gate = [summary["ood_pct"] >= 95, summary["exact_pct"] >= 90,
        summary["revuelto_pct"] <= 65 and summary["constante_pct"] <= 65,
        summary["tabla_pct"] <= 65 and summary["tabla_x_bytes"] >= 100,
        summary["I"] > 0 and summary["alcance_por_byte"] > 0]
summary["gate"] = gate
summary["verdict"] = ("POSITIVO" if all(gate) else
                      "PARCIAL" if gate[0] and gate[2] else "NEGATIVO")
results["summary"] = summary
print(json.dumps(summary, indent=2))
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
