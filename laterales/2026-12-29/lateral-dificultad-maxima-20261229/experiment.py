"""Dificultad maxima: forma inventada desde residuos (no catalogo),
excepciones anotadas, composicion abierta profundidad 2/3,
vocabulario real de 120 palabras. Puerta en PLAN.md, validada
por MCP (17/17) antes de medir. Sin tocar el repo."""
import itertools, json, os, time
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
assert len(WORDS) == 120 and len(set(WORDS)) == 120, len(WORDS)
N, CMAX, LIFE, SEEDS = 120, 12, 800, 10
EXC_RATE = 0.015

# Gramatica de primitivas declarada: rasgos candidatos generados,
# la forma exacta no esta en ningun catalogo.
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
CATALOG = [0, 1, 2, 3, 4, 12, 13]  # 1,xa,xb,z,xa*xb,xa*z,xb*z


def design(xa, xb, z):
    xa, xb, z = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (xa, xb, z)))
    return np.column_stack([f(xa, xb, z) for _, f in FEATURES])


def law(name, xa, xb, z):
    xa, xb, z = (np.asarray(v, dtype=float) for v in (xa, xb, z))
    if name == "L1":
        return xa + 2 * xb + 3 * np.minimum(xa, xb) + z * xa * xb
    return 2 * xa + xb + 4 * (xa > xb) + z * xb * xb - np.minimum(xa, xb)


def invent(F, y):
    """Busca el subconjunto disperso (<=5) que explica la vida:
    menor SSE via Gram, tamano creciente con parada declarada."""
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
        # Correccion declarada: parar por exactos en la vida
        # (>=98%, techo 98,5% por excepciones), no por SSE relativo.
        exact = float((np.round(F[:, best[1]] @ best[2]) == y).mean())
        if best_overall is None or exact > best_overall[3]:
            best_overall = best + (exact,)
        if exact >= 0.98:
            best_overall = best + (exact,)
            break
    idx = best_overall[1]
    pred = np.round(F[:, idx] @ best_overall[2])
    inl = pred == y
    coef, *_ = np.linalg.lstsq(F[inl][:, idx], y[inl], rcond=None)
    return idx, coef


def run_seed(law_name, seed):
    rng = np.random.default_rng(1000 * seed + (0 if law_name == "L1" else 77))
    codes = rng.integers(0, CMAX + 1, size=N)
    # excepciones: 1,5% de pares con delta propio
    exc = {}
    for a in range(N):
        for b in range(N):
            if rng.random() < EXC_RATE:
                exc[(a, b)] = int(rng.choice([7, -5, 11]))
    def truth(a, b, z):
        return law(law_name, codes[a], codes[b], z) + exc.get((a, b), 0)
    # vida: profundidad 1 solo
    la, lb, lz = (rng.integers(0, N, LIFE), rng.integers(0, N, LIFE),
                  rng.integers(0, 2, LIFE))
    ly = np.array([truth(a, b, z) for a, b, z in zip(la, lb, lz)])
    F = design(codes[la], codes[lb], lz)
    # brazo B: inventa forma, anota excepciones vividas
    idx, coef = invent(F, ly)
    pred_life = np.round(F[:, idx] @ coef)
    exc_seen = {}
    for a, b, y, p in zip(la, lb, ly, pred_life):
        if y != p:
            exc_seen.setdefault((int(a), int(b)), int(y - p))
    def formula(xa, xb, z):
        return np.round(design(np.atleast_1d(xa), np.atleast_1d(xb),
                               np.atleast_1d(z))[:, idx] @ coef)
    def predict1(a, b, z, codebook=codes):
        return formula(codebook[a], codebook[b], z) + exc_seen.get((a, b), 0)
    # equivalencia funcional en toda la rejilla
    gx, gy = np.meshgrid(np.arange(CMAX + 1), np.arange(CMAX + 1))
    equiv = all(np.array_equal(formula(gx.ravel(), gy.ravel(), z),
                               law(law_name, gx.ravel(), gy.ravel(), z))
                for z in (0, 1))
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
    # brazo A: catalogo anterior
    coef_a, *_ = np.linalg.lstsq(F[:, CATALOG], ly, rcond=None)
    a_acc = acc(np.round(design(codes[sa], codes[sb], sz)[:, CATALOG] @ coef_a))
    # controles: revuelto mismos bytes, tabla, constante
    shuffled = codes[rng.permutation(N)]
    sh_acc = acc([predict1(a, b, z, shuffled) for a, b, z in zip(sa, sb, sz)])
    table = {(int(a), int(b), int(z)): y for a, b, z, y in zip(la, lb, lz, ly)}
    const = float(np.median(ly))
    tab_acc = acc([table.get((int(a), int(b), int(z)), const)
                   for a, b, z in zip(sa, sb, sz)])
    const_acc = acc(np.full_like(sy, const))
    # excepciones vividas re-preguntadas con z nuevo
    exc_pairs = [(a, b) for (a, b) in exc_seen if (a, b) in exc]
    if exc_pairs:
        hits = [predict1(a, b, 1 - int(lz[list(zip(la, lb)).index((a, b))]))
                == truth(a, b, 1 - int(lz[list(zip(la, lb)).index((a, b))]))
                for a, b in exc_pairs]
        exc_recall = float(np.mean(hits) * 100)
    else:
        exc_recall = float("nan")
    # composicion abierta profundidad 2 y 3, nunca vivida
    def comp_truth(depth):
        if depth == 1:
            a, b, z = rng.integers(0, N), rng.integers(0, N), rng.integers(0, 2)
            return truth(a, b, z), ("leaf", a, b, z)
        u, tu = comp_truth(depth - 1)
        v, tv = comp_truth(depth - 1)
        z = rng.integers(0, 2)
        return float(law(law_name, u, v, z)), ("node", tu, tv, z)
    def comp_pred(tree):
        if tree[0] == "leaf":
            _, a, b, z = tree
            return float(predict1(a, b, z)[0])
        _, tu, tv, z = tree
        return float(formula(comp_pred(tu), comp_pred(tv), z)[0])
    comp = {}
    for depth in (2, 3):
        ok = 0
        for _ in range(1000):
            y_true, tree = comp_truth(depth)
            ok += comp_pred(tree) == y_true
        comp[depth] = ok / 10.0
    nbytes = 60 + 3 * len(idx) + 3 * len(exc_seen)
    return {
        "law": law_name, "seed": seed,
        "features": [FEATURES[i][0] for i in idx],
        "coef": [round(float(c), 4) for c in coef],
        "equiv": bool(equiv), "exc_total": len(exc),
        "exc_seen": len(exc_seen), "bytes": nbytes,
        "catalog_acc": a_acc, "inventor_acc": b_acc,
        "shuffled_acc": sh_acc, "table_acc": tab_acc,
        "const_acc": const_acc, "exc_recall": exc_recall,
        "comp2": comp[2], "comp3": comp[3],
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
                  for k in ("catalog_acc", "inventor_acc", "shuffled_acc",
                            "table_acc", "const_acc", "exc_recall", "comp2",
                            "comp3", "bytes", "I", "alcance1_por_byte",
                            "alcance2_por_byte", "exc_seen")}
        agg[l]["equiv_frac"] = float(np.mean([x["equiv"] for x in r]) * 100)
    gate = {
        "1_catalogo<=70": all(agg[l]["catalog_acc"] <= 70 for l in agg),
        "2_inventor>=95_y_equiv>=80": all(
            agg[l]["inventor_acc"] >= 95 and agg[l]["equiv_frac"] >= 80
            for l in agg),
        "3_excepciones>=90": all(agg[l]["exc_recall"] >= 90 for l in agg),
        "4_composicion>=95/90": all(
            agg[l]["comp2"] >= 95 and agg[l]["comp3"] >= 90 for l in agg),
        "5_controles<=20": all(
            max(agg[l]["shuffled_acc"], agg[l]["table_acc"],
                agg[l]["const_acc"]) <= 20 for l in agg),
    }
    verdict = ("POSITIVO 5/5" if all(gate.values()) else
               "PARCIAL" if gate["2_inventor>=95_y_equiv>=80"]
               and gate["5_controles<=20"] else "NEGATIVO")
    out = {"verdict": verdict, "gate": gate, "agg": agg, "rows": rows,
           "cpu_seconds": round(time.time() - t0, 2),
           "words": len(WORDS)}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(verdict, gate)
    for l in ("L1", "L2"):
        print(l, {k: round(v, 2) for k, v in agg[l].items()})
    print("cpu", out["cpu_seconds"])


if __name__ == "__main__":
    main()
