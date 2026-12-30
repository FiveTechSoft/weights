"""Lenguaje abierto pieza 2: primitivas descubiertas desde residuos.

La gramatica declarada de la pieza anterior no contiene la
primitiva verdadera (igualdad modulo 3 / umbrales con
conjuncion). El descubridor ajusta una base lineal entera,
mira la matriz de residuos por celda de codigos y descubre
la primitiva como particion: valores con el mismo perfil de
residuo forman un grupo nuevo. Puerta en PLAN.md, validada
por MCP validate_plan 17/17 antes de medir. Sin tocar repo.
"""
import itertools, json, os, time
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = ("perro gato caballo vaca cerdo gallina pato oveja cabra burro "
         "mesa silla puerta ventana llave libro papel lapiz reloj espejo "
         "pan queso leche manzana pera uva limon tomate patata cebolla "
         "casa calle plaza puente rio mar montana bosque jardin campo "
         "sol luna estrella nube lluvia viento nieve fuego tierra piedra "
         "nino nina abuelo abuela madre padre hermano hermana amigo vecino "
         "coche tren barco avion bicicleta rueda camino mapa ciudad pueblo "
         "ojo mano pie cabeza corazon voz palabra numero color luz sombra "
         "arbol flor hoja raiz semilla fruta trigo olivo pino roble "
         "zapato camisa sombrero guante bufanda anillo moneda carta caja bolsa "
         "cuchara plato vaso botella cocina cama lampara alfombra escalera tejado "
         "guitarra piano tambor flauta cancion baile fiesta juego pelota dado "
         "rey reina soldado pastor pescador panadero maestro medico poeta juez").split()[:120]
assert len(WORDS) == 120 and len(set(WORDS)) == 120
N, CMAX, LIFE, SEEDS = 120, 12, 800, 10
EXC_RATE = 0.015
K = CMAX + 1  # 13 valores de codigo

# Gramatica declarada anterior (brazo A): sin la primitiva nueva.
FEATURES = [
    ("1", lambda a, b, z: np.ones_like(a, dtype=float)),
    ("xa", lambda a, b, z: a), ("xb", lambda a, b, z: b),
    ("z", lambda a, b, z: z),
    ("xa*xb", lambda a, b, z: a * b),
    ("xa^2", lambda a, b, z: a * a), ("xb^2", lambda a, b, z: b * b),
    ("min", lambda a, b, z: np.minimum(a, b)),
    ("max", lambda a, b, z: np.maximum(a, b)),
    ("|xa-xb|", lambda a, b, z: np.abs(a - b)),
    ("I(xa>xb)", lambda a, b, z: (a > b).astype(float)),
    ("I(xa<xb)", lambda a, b, z: (a < b).astype(float)),
    ("xa*z", lambda a, b, z: a * z), ("xb*z", lambda a, b, z: b * z),
    ("xa*xb*z", lambda a, b, z: a * b * z),
    ("min*z", lambda a, b, z: np.minimum(a, b) * z),
    ("max*z", lambda a, b, z: np.maximum(a, b) * z),
    ("I(xa>xb)*z", lambda a, b, z: (a > b).astype(float) * z),
    ("xb^2*z", lambda a, b, z: b * b * z),
    ("xa^2*z", lambda a, b, z: a * a * z),
]


def design(xa, xb, z):
    xa, xb, z = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (xa, xb, z)))
    return np.column_stack([f(xa, xb, z) for _, f in FEATURES])


def law(name, xa, xb, z):
    xa, xb, z = (np.asarray(v, dtype=float) for v in (xa, xb, z))
    if name == "L1":
        return xa + 2 * xb + 2 * z + 6 * ((xa % 3) == (xb % 3))
    return (2 * xa + xb + 3 * z + 8 * ((xa >= 7) & (xb >= 7))
            - 4 * (xa < 3))


def true_partitions(name):
    if name == "L1":
        p = [v % 3 for v in range(K)]
        return p, list(p)
    row = [0 if v < 3 else 1 if v < 7 else 2 for v in range(K)]
    col = [0 if v < 7 else 1 for v in range(K)]
    return row, col


def grammar_arm(F, y):
    """Subconjunto disperso <=5 de la gramatica dada, parada por
    exactos en la vida >=98% (misma regla que la pieza anterior)."""
    G, bvec, yty = F.T @ F, F.T @ y, float(y @ y)
    best_overall = None
    for size in (3, 4, 5):
        best = None
        for idx in itertools.combinations(range(F.shape[1]), size):
            idx = list(idx)
            Gs = G[np.ix_(idx, idx)]
            try:
                coef = np.linalg.solve(Gs + 1e-9 * np.eye(size), bvec[idx])
            except np.linalg.LinAlgError:
                continue
            sse = yty - 2 * coef @ bvec[idx] + coef @ Gs @ coef
            if best is None or sse < best[0]:
                best = (float(sse), idx, coef)
        exact = float((np.round(F[:, best[1]] @ best[2]) == y).mean())
        if best_overall is None or exact > best_overall[3]:
            best_overall = best + (exact,)
        if exact >= 0.98:
            break
    idx = best_overall[1]
    pred = np.round(F[:, idx] @ best_overall[2])
    inl = pred == y
    coef, *_ = np.linalg.lstsq(F[inl][:, idx], y[inl], rcond=None)
    return idx, coef


def cluster_profiles(profiles, tol=0.15):
    """Agrupa valores con perfil de residuo igual (distancia =
    fraccion de celdas observadas en ambos con moda distinta).
    Union-find con umbral declarado en PLAN.md."""
    parent = list(range(K))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in itertools.combinations(range(K), 2):
        both = [(a, b) for a, b in zip(profiles[i], profiles[j])
                if a is not None and b is not None]
        if both and sum(a != b for a, b in both) / len(both) <= tol:
            parent[find(i)] = find(j)
    groups = {}
    labels = []
    for v in range(K):
        r = find(v)
        groups.setdefault(r, len(groups))
        labels.append(groups[r])
    return labels


def discover(xa, xb, z, y):
    """Descubridor: base lineal entera exacta-maxima, matriz de
    residuos, particiones por perfiles iguales, tabla de bloques."""
    best = None
    for c0 in range(-3, 4):
        for c1 in range(0, 4):
            for c2 in range(0, 4):
                for c3 in range(0, 5):
                    pred = c0 + c1 * xa + c2 * xb + c3 * z
                    exact = int((pred == y).sum())
                    if best is None or exact > best[0]:
                        best = (exact, (c0, c1, c2, c3))
    c0, c1, c2, c3 = best[1]
    resid = y - (c0 + c1 * xa + c2 * xb + c3 * z)
    # matriz de residuos: moda por celda de codigos (z ya restado)
    cells = defaultdict(list)
    for a, b, r in zip(xa, xb, resid):
        cells[(int(a), int(b))].append(int(r))
    R = [[None] * K for _ in range(K)]
    for (a, b), rs in cells.items():
        R[a][b] = Counter(rs).most_common(1)[0][0]
    row_labels = cluster_profiles(R)
    col_profiles = [[R[a][b] for a in range(K)] for b in range(K)]
    col_labels = cluster_profiles(col_profiles)
    # tabla de bloques: mediana del residuo vivido en el bloque
    blocks = defaultdict(list)
    for a, b, r in zip(xa, xb, resid):
        blocks[(row_labels[int(a)], col_labels[int(b)])].append(int(r))
    B = {k: float(np.median(v)) for k, v in blocks.items()}
    return (c0, c1, c2, c3), row_labels, col_labels, B


def partition_equal(p, q):
    """Igualdad de particiones salvo renombrar grupos."""
    return all((p[i] == p[j]) == (q[i] == q[j])
               for i, j in itertools.combinations(range(K), 2))


def run_seed(law_name, seed):
    rng = np.random.default_rng(2000 * seed + (0 if law_name == "L1" else 77))
    codes = rng.integers(0, K, size=N)
    exc = {}
    for a in range(N):
        for b in range(N):
            if rng.random() < EXC_RATE:
                exc[(a, b)] = int(rng.choice([7, -5, 11]))

    def truth(a, b, z):
        return float(law(law_name, codes[a], codes[b], z)) + exc.get((a, b), 0)

    la, lb, lz = (rng.integers(0, N, LIFE), rng.integers(0, N, LIFE),
                  rng.integers(0, 2, LIFE))
    ly = np.array([truth(a, b, z) for a, b, z in zip(la, lb, lz)])
    xa, xb = codes[la], codes[lb]

    # brazo B: descubre la primitiva desde los residuos
    base, row_lab, col_lab, B = discover(xa, xb, lz, ly)
    c0, c1, c2, c3 = base

    def formula(pxa, pxb, z):
        pxa = np.asarray(pxa, dtype=int).ravel()
        pxb = np.asarray(pxb, dtype=int).ravel()
        z = np.asarray(z, dtype=float).ravel()
        blk = np.array([B.get((row_lab[a % K], col_lab[b % K]), 0.0)
                        for a, b in zip(pxa, pxb)])
        return c0 + c1 * pxa + c2 * pxb + c3 * z + blk

    pred_life = formula(xa, xb, lz)
    exc_seen = {}
    for a, b, y, p in zip(la, lb, ly, pred_life):
        if y != p:
            exc_seen.setdefault((int(a), int(b)), float(y - p))

    def predict1(a, b, z, codebook=codes):
        return float(formula([codebook[a]], [codebook[b]], [z])[0]) \
            + exc_seen.get((a, b), 0)

    trow, tcol = true_partitions(law_name)
    prim_ok = partition_equal(row_lab, trow) and partition_equal(col_lab, tcol)

    # sellado nivel 1, triples no vividos
    lived = set(zip(la.tolist(), lb.tolist(), lz.tolist()))
    sa, sb, sz = [], [], []
    while len(sa) < 2000:
        a, b, z = rng.integers(0, N), rng.integers(0, N), rng.integers(0, 2)
        if (a, b, z) not in lived:
            sa.append(a); sb.append(b); sz.append(z)
    sa, sb, sz = map(np.array, (sa, sb, sz))
    sy = np.array([truth(a, b, z) for a, b, z in zip(sa, sb, sz)])
    acc = lambda p: float((np.asarray(p).ravel() == sy).mean() * 100)
    b_acc = acc([predict1(a, b, z) for a, b, z in zip(sa, sb, sz)])

    # brazo A: gramatica declarada anterior, sin primitiva nueva
    F = design(xa, xb, lz)
    idx_a, coef_a = grammar_arm(F, ly)
    a_acc = acc(np.round(design(codes[sa], codes[sb], sz)[:, idx_a] @ coef_a))

    # controles: revuelto mismos bytes, tabla, constante
    shuffled = codes[rng.permutation(N)]
    sh_acc = acc([predict1(a, b, z, shuffled) for a, b, z in zip(sa, sb, sz)])
    table = {(int(a), int(b), int(z)): y for a, b, z, y in zip(la, lb, lz, ly)}
    const = float(np.median(ly))
    tab_acc = acc([table.get((int(a), int(b), int(z)), const)
                   for a, b, z in zip(sa, sb, sz)])
    const_acc = acc(np.full_like(sy, const))

    # excepciones vividas re-preguntadas con z nuevo
    first_z = {}
    for a, b, z in zip(la, lb, lz):
        first_z.setdefault((int(a), int(b)), int(z))
    exc_pairs = [(a, b) for (a, b) in exc_seen if (a, b) in exc]
    if exc_pairs:
        hits = [predict1(a, b, 1 - first_z[(a, b)])
                == truth(a, b, 1 - first_z[(a, b)]) for a, b in exc_pairs]
        exc_recall = float(np.mean(hits) * 100)
    else:
        exc_recall = float("nan")

    # composicion profundidad 2/3, ley limpia, codigo intermedio y mod 13
    def comp(depth, fn):
        if depth == 1:
            a, b, z = rng.integers(0, N), rng.integers(0, N), rng.integers(0, 2)
            return fn(codes[a], codes[b], z)
        u = comp(depth - 1, fn)
        v = comp(depth - 1, fn)
        z = rng.integers(0, 2)
        return fn(int(u) % K, int(v) % K, z)

    # misma estructura aleatoria para verdad y prediccion: semilla aparte
    comp_acc = {}
    for depth in (2, 3):
        ok = 0
        for i in range(1000):
            state = rng.bit_generator.state
            y_true = comp(depth, lambda a, b, z: float(law(law_name, a, b, z)))
            rng.bit_generator.state = state
            y_pred = comp(depth, lambda a, b, z: float(formula([a], [b], [z])[0]))
            ok += y_pred == y_true
        comp_acc[depth] = ok / 10.0

    nblocks = (max(row_lab) + 1) * (max(col_lab) + 1)
    nbytes = 60 + 4 + 7 + nblocks + 3 * len(exc_seen)
    return {
        "law": law_name, "seed": seed, "base": list(base),
        "row_partition": row_lab, "col_partition": col_lab,
        "true_row": trow, "true_col": tcol, "primitive_ok": bool(prim_ok),
        "blocks": {f"{k[0]},{k[1]}": v for k, v in sorted(B.items())},
        "grammar_features": [FEATURES[i][0] for i in idx_a],
        "exc_total": len(exc), "exc_seen": len(exc_seen), "bytes": nbytes,
        "grammar_acc": a_acc, "discoverer_acc": b_acc,
        "shuffled_acc": sh_acc, "table_acc": tab_acc,
        "const_acc": const_acc, "exc_recall": exc_recall,
        "comp2": comp_acc[2], "comp3": comp_acc[3],
        "I": (b_acc - sh_acc) / nbytes * 1000,
        "alcance1_por_byte": (N * N * 2) / nbytes,
        "alcance2_por_byte": ((N * N * 2) ** 2 * 2) / nbytes,
    }


def main():
    t0 = time.time()
    rows = [run_seed(l, s) for l in ("L1", "L2") for s in range(SEEDS)]
    agg = {}
    for l in ("L1", "L2"):
        r = [x for x in rows if x["law"] == l]
        agg[l] = {k: float(np.nanmean([x[k] for x in r]))
                  for k in ("grammar_acc", "discoverer_acc", "shuffled_acc",
                            "table_acc", "const_acc", "exc_recall", "comp2",
                            "comp3", "bytes", "I", "alcance1_por_byte",
                            "alcance2_por_byte", "exc_seen")}
        agg[l]["primitive_frac"] = float(
            np.mean([x["primitive_ok"] for x in r]) * 100)
    gate = {
        "1_gramatica<=70": all(agg[l]["grammar_acc"] <= 70 for l in agg),
        "2_descubridor>=95_y_primitiva>=80": all(
            agg[l]["discoverer_acc"] >= 95
            and agg[l]["primitive_frac"] >= 80 for l in agg),
        "3_excepciones>=90": all(agg[l]["exc_recall"] >= 90 for l in agg),
        "4_composicion>=95/90": all(
            agg[l]["comp2"] >= 95 and agg[l]["comp3"] >= 90 for l in agg),
        "5_controles<=20": all(
            max(agg[l]["shuffled_acc"], agg[l]["table_acc"],
                agg[l]["const_acc"]) <= 20 for l in agg),
    }
    verdict = ("POSITIVO 5/5" if all(gate.values()) else
               "PARCIAL" if gate["2_descubridor>=95_y_primitiva>=80"]
               and gate["5_controles<=20"] else "NEGATIVO")
    out = {"verdict": verdict, "gate": gate, "agg": agg, "rows": rows,
           "cpu_seconds": round(time.time() - t0, 2), "words": len(WORDS)}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(verdict, gate)
    for l in ("L1", "L2"):
        print(l, {k: round(v, 2) for k, v in agg[l].items()})


if __name__ == "__main__":
    main()
