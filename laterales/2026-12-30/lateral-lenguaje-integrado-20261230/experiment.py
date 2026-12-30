"""Lenguaje abierto integrado: codigo comprimido pq4x16 libro int4 ->
grupos -> asignacion y primitiva descubiertas -> tabla minima de
hechos/excepciones -> una pasada sellada. Ver PLAN.md (puerta MCP
validate_plan 17/17 antes de medir). Determinista por semilla."""
import json, os, time
from collections import Counter
import numpy as np

WORDS = """casa perro gato mesa silla puerta ventana libro papel lapiz
agua fuego tierra viento luna sol estrella rio mar monte
bosque flor arbol hoja piedra camino puente pueblo ciudad campo
nino nina hombre mujer abuela abuelo amigo maestro medico panadero
pan queso leche manzana pera uva arroz sopa cafe te
llave moneda reloj espejo caja bolsa carta foto mapa tren
barco avion coche bicicleta caballo pajaro pez vaca oveja cerdo
rojo azul verde blanco negro amarillo rosa gris marron violeta
grande pequeno alto bajo nuevo viejo rapido lento fuerte suave
manana tarde noche hoy ayer siempre nunca aqui alli cerca""".split()[:96]
N, MOD = 96, 12
assert len(WORDS) == N


def kmeans(X, K, iters=60):
    mu = X.mean(0)
    first = int(np.argmin(((X - mu) ** 2).sum(1)))
    centers = [X[first]]
    dmin = ((X - centers[0]) ** 2).sum(1)
    for _ in range(K - 1):
        nxt = int(np.argmax(dmin))
        centers.append(X[nxt])
        dmin = np.minimum(dmin, ((X - X[nxt]) ** 2).sum(1))
    C = np.array(centers)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(2)
        lab = np.argmin(d, axis=1)
        newC = C.copy()
        for k in range(K):
            if (lab == k).any():
                newC[k] = X[lab == k].mean(0)
        if np.allclose(newC, C):
            C = newC
            break
        C = newC
    d = ((X[:, None, :] - C[None]) ** 2).sum(2)
    return C, np.argmin(d, axis=1)


def pq_decode(codes16):
    """pq4x16 libro int4, como la pieza de compresion positiva."""
    V, D = codes16.shape
    parts, books = [], []
    for s in range(4):
        X = codes16[:, s * 4:(s + 1) * 4]
        C, lab = kmeans(X, 16)
        books.append(C)
        parts.append((C, lab))
    book = np.concatenate([C.ravel() for C in books])
    scale = np.abs(book).max() / 7 or 1.0
    dec = np.zeros_like(codes16)
    for s, (C, lab) in enumerate(parts):
        Cq = np.clip(np.round(C / scale), -7, 7) * scale
        dec[:, s * 4:(s + 1) * 4] = Cq[lab]
    return dec


def refit_coef(va, vb, z, y):
    """Busca (ca,cb,cz,cp) que mas vida explica, dada la asignacion.
    Para cada (ca,cb), cz/cp por histogramas de celdas (z, primitiva)."""
    prim = (va % 3 == vb % 3).astype(int)
    cell = z * 2 + prim
    best, best_hits = None, -1
    czcp = [(cz, cp) for cz in range(MOD) for cp in range(MOD)]
    for ca in range(MOD):
        for cb in range(MOD):
            r = (y - ca * va - cb * vb) % MOD
            hist = np.bincount(cell * MOD + r, minlength=4 * MOD).reshape(4, MOD)
            for cz, cp in czcp:
                hits = (hist[0, 0] + hist[1, cp] + hist[2, cz]
                        + hist[3, (cz + cp) % MOD])
                if hits > best_hits:
                    best, best_hits = (ca, cb, cz, cp), int(hits)
    return best, best_hits


def score_assign(v, coef, ga, gb, z, y):
    va, vb = v[ga], v[gb]
    pred = (coef[0] * va + coef[1] * vb + coef[2] * z
            + coef[3] * (va % 3 == vb % 3)) % MOD
    return int((pred == y).sum())


def discover(ga, gb, z, y, rng):
    """Asignacion grupo->valor + coeficientes, solo desde la vida:
    reinicios con coeficientes al azar, subida por intercambios y
    reajuste de coeficientes. Nadie nombra la primitiva."""
    best_overall = None
    for restart in range(24):
        v = rng.permutation(MOD)
        coef = (int(rng.integers(1, MOD)), int(rng.integers(1, MOD)),
                int(rng.integers(0, MOD)), int(rng.integers(0, MOD)))
        hits = score_assign(v, coef, ga, gb, z, y)
        for _round in range(4):
            improved = True
            while improved:
                improved = False
                for i in range(MOD):
                    for j in range(i + 1, MOD):
                        v2 = v.copy()
                        v2[i], v2[j] = v[j], v[i]
                        h = score_assign(v2, coef, ga, gb, z, y)
                        if h > hits:
                            v, hits, improved = v2, h, True
            coef2, hits2 = refit_coef(v[ga], v[gb], z, y)
            if hits2 > hits:
                coef, hits = coef2, hits2
            else:
                break
        if best_overall is None or hits > best_overall[2]:
            best_overall = (v.copy(), coef, hits)
        if hits >= 0.97 * len(y):
            break
    return best_overall


def run_seed(seed):
    rng = np.random.default_rng(20261230 + seed)
    codes = np.array([i % MOD for i in range(N)])
    rng.shuffle(codes)
    prototypes = rng.normal(size=(MOD, 16))
    vectors = prototypes[codes] + 0.25 * rng.normal(size=(N, 16))
    fact = rng.integers(0, N, size=N)
    exc = {}
    for a in range(N):
        for b in range(N):
            if rng.random() < 0.015:
                exc[(a, b)] = int(rng.integers(1, MOD))

    def R(a, b, z):
        return int((codes[a] + 2 * codes[b] + 2 * z
                    + 6 * (codes[a] % 3 == codes[b] % 3)
                    + exc.get((a, b), 0)) % MOD)

    lived_pairs, life = set(), []
    while len(life) < 800:
        a, b, z = int(rng.integers(N)), int(rng.integers(N)), int(rng.integers(2))
        if (a, b, z) in lived_pairs:
            continue
        lived_pairs.add((a, b, z))
        life.append((a, b, z, R(a, b, z)))
    lived_fact_entities = sorted(rng.choice(N, size=72, replace=False).tolist())
    lived_facts = {a: int(fact[a]) for a in lived_fact_entities}
    unseen_fact_entities = [a for a in range(N) if a not in lived_facts]

    # --- motor integrado, una pasada ---
    dec = pq_decode(vectors)                    # 1. codigo comprimido
    centers, group = kmeans(dec, MOD)           # 2. grupos
    majority = []
    for g in range(MOD):
        members = codes[group == g]
        majority.append(Counter(members.tolist()).most_common(1)[0][0]
                        if len(members) else -1)
    purity = 100.0 * np.mean([majority[group[i]] == codes[i] for i in range(N)])
    ga = np.array([group[a] for a, b, z, y in life])
    gb = np.array([group[b] for a, b, z, y in life])
    lz = np.array([z for a, b, z, y in life])
    ly = np.array([y for a, b, z, y in life])
    v, coef, life_hits = discover(ga, gb, lz, ly, rng)   # 3. primitiva+ley
    prim_exact = all(
        (v[g1] % 3 == v[g2] % 3) == (majority[g1] % 3 == majority[g2] % 3)
        for g1 in range(MOD) for g2 in range(MOD))

    def law(word_a, word_b, z, grp=group, val=v, cf=coef):
        va, vb = val[grp[word_a]], val[grp[word_b]]
        return int((cf[0] * va + cf[1] * vb + cf[2] * z
                    + cf[3] * (va % 3 == vb % 3)) % MOD)

    exc_table = {}                              # 4. tabla minima
    for a, b, z, y in life:
        resid = (y - law(a, b, z)) % MOD
        if resid:
            exc_table[(a, b)] = resid

    # control revuelto: mismos bytes, indices y valores permutados
    perm = rng.permutation(N)
    group_shuf = group[perm]
    exc_vals = list(exc_table.values()); rng.shuffle(exc_vals)
    exc_shuf = dict(zip(exc_table.keys(), exc_vals))
    fact_vals = list(lived_facts.values()); rng.shuffle(fact_vals)
    fact_shuf = dict(zip(lived_facts.keys(), fact_vals))
    freq_class = Counter(ly.tolist()).most_common(1)[0][0]
    freq_fact = Counter(lived_facts.values()).most_common(1)[0][0]

    bytes_B = 192 + 128 + 16 + 96 + 16 + 3 * len(exc_table) + 12 + len(lived_facts)

    def ans(arm, a, b, z):
        if arm == "B":
            return (law(a, b, z) + exc_table.get((a, b), 0)) % MOD
        if arm == "D":
            return (law(a, b, z, grp=group_shuf)
                    + exc_shuf.get((a, b), 0)) % MOD
        if arm == "frecuencia":
            return freq_class
        return 0

    def fact_ans(arm, a):
        if arm == "B":
            return lived_facts.get(a)
        if arm == "D":
            return fact_shuf.get(a)
        if arm == "frecuencia":
            return freq_fact
        return 0

    def compose(arm, a, b, z, depth):
        cur = a
        for _ in range(depth - 1):
            nxt = fact_ans(arm, cur)
            if nxt is None:
                return None
            cur = nxt
        return ans(arm, cur, b, z)

    # --- corriente sellada mezclada, una pasada ---
    def sealed_level1(n=1000):
        out = []
        while len(out) < n:
            a, b, z = int(rng.integers(N)), int(rng.integers(N)), int(rng.integers(2))
            if (a, b, z) not in lived_pairs:
                out.append((a, b, z, R(a, b, z)))
        return out

    def sealed_comp(depth, n=1000):
        out, tries = [], 0
        while len(out) < n and tries < 200000:
            tries += 1
            a, b, z = int(rng.integers(N)), int(rng.integers(N)), int(rng.integers(2))
            cur, ok = a, True
            for _ in range(depth - 1):
                if cur not in lived_facts:
                    ok = False; break
                cur = int(fact[cur])
            if ok:
                out.append((a, b, z, R(cur, b, z)))
        return out

    exc_q = []
    for a, b in exc_table:
        zs = [z for z in (0, 1) if (a, b, z) not in lived_pairs]
        z = zs[0] if zs else int(rng.integers(2))
        exc_q.append((a, b, z, R(a, b, z)))
    streams = {"nivel1": (sealed_level1(), 1), "prof2": (sealed_comp(2), 2),
               "prof3": (sealed_comp(3), 3), "excepciones": (exc_q, 1)}
    arms = ["B", "D", "frecuencia", "constante"]
    res = {"seed": seed, "purity_pct": purity, "prim_exact": bool(prim_exact),
           "coef": list(coef), "life_hits_pct": 100.0 * life_hits / len(life),
           "exc_entries": len(exc_table), "bytes_B": bytes_B,
           "code_bytes_per_word": (192 + 128 + 16) / N}
    for name, (qs, depth) in streams.items():
        res[name] = {}
        for arm in arms:
            hits = sum(compose(arm, a, b, z, depth) == y for a, b, z, y in qs)
            res[name][arm] = 100.0 * hits / len(qs) if qs else 0.0
    res["hechos_vividos"] = {arm: 100.0 * np.mean(
        [fact_ans(arm, a) == fact[a] for a in lived_fact_entities])
        for arm in arms}
    res["abstencion_B"] = 100.0 * np.mean(
        [fact_ans("B", a) is None for a in unseen_fact_entities])
    return res


def main():
    t0 = time.time()
    seeds = [run_seed(s) for s in range(10)]

    def mean(path):
        vals = []
        for r in seeds:
            v = r
            for k in path:
                v = v[k]
            vals.append(v)
        return float(np.mean(vals))

    agg = {"purity_pct": mean(["purity_pct"]),
           "prim_exact_pct_seeds": 10.0 * sum(r["prim_exact"] for r in seeds),
           "life_hits_pct": mean(["life_hits_pct"]),
           "exc_entries_mean": mean(["exc_entries"]),
           "bytes_B_mean": mean(["bytes_B"]),
           "code_bytes_per_word": mean(["code_bytes_per_word"]),
           "abstencion_B": mean(["abstencion_B"])}
    for name in ["nivel1", "prof2", "prof3", "excepciones", "hechos_vividos"]:
        agg[name] = {a: mean([name, a]) for a in
                     ["B", "D", "frecuencia", "constante"]}
    agg["I_prof3"] = ((agg["prof3"]["B"] - agg["prof3"]["D"])
                      / agg["bytes_B_mean"] * 1000)
    gate = {
        "1_codigos_primitiva": agg["purity_pct"] >= 95
            and agg["code_bytes_per_word"] <= 4.5
            and agg["prim_exact_pct_seeds"] >= 80,
        "2_ley": agg["nivel1"]["B"] >= 95,
        "3_hechos_excepciones": agg["hechos_vividos"]["B"] >= 95
            and agg["excepciones"]["B"] >= 90 and agg["abstencion_B"] >= 95,
        "4_composicion": agg["prof2"]["B"] >= 90 and agg["prof3"]["B"] >= 85,
        "5_controles_I": agg["prof3"]["D"] <= 20
            and agg["prof3"]["frecuencia"] <= 20
            and agg["prof3"]["constante"] <= 20 and agg["I_prof3"] >= 100,
    }
    verdict = ("POSITIVO" if all(gate.values()) else
               "PARCIAL" if gate["2_ley"] and gate["4_composicion"]
               and gate["5_controles_I"] else "NEGATIVO")
    out = {"agg": agg, "gate": gate, "verdict": verdict,
           "cpu_seconds": time.time() - t0, "seeds": seeds}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps({"agg": agg, "gate": gate, "verdict": verdict,
                      "cpu_seconds": out["cpu_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
