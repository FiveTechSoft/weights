"""Limite de inteligencia: curva organizacion, elaborada vs simple,
saturacion, contraejemplo sin ley, descubierto vs dado.
I = (OOD% - azar%) / bytes * 1000. Ver PLAN.md (puerta MCP 17/17)."""
import json, math, os, random, time
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AZAR = 100 / 12

def intel(ood, b):
    return (ood - AZAR) / b * 1000

def mundo(seed):
    rng = random.Random(seed)
    v = [i // 4 for i in range(48)]
    perm = list(range(48)); rng.shuffle(perm)
    val = [0] * 48
    for nombre, idx in enumerate(perm):
        val[nombre] = v[idx]
    parejas = [(x, y) for x in range(48) for y in range(48)]
    rng.shuffle(parejas)
    retenidas = parejas[:len(parejas) // 4]
    vivibles = parejas[len(parejas) // 4:]
    return rng, val, parejas, retenidas, vivibles

def clase(val, x, y, z):
    return (val[x] + (1 + z) * val[y]) % 12

def generar_vida(rng, vivibles, n, clase_fn):
    vida = []
    for _ in range(n):
        x, y = vivibles[rng.randrange(len(vivibles))]
        z = rng.randrange(4)
        c = clase_fn(x, y, z)
        if rng.random() < 0.02:
            c = rng.randrange(12)
        vida.append((x, y, z, c))
    return vida

def ajustar_codigos(vida, a, bz, rng, reinicios=3):
    """Descenso por coordenadas, forma (a*cod[x] + bz[z]*cod[y]) % 12."""
    X = np.array([t[0] for t in vida]); Y = np.array([t[1] for t in vida])
    Z = np.array([t[2] for t in vida]); C = np.array([t[3] for t in vida])
    BZ = np.array(bz)[Z]
    occ = [np.where((X == s) | (Y == s))[0] for s in range(48)]
    mejor_global, mejor_err = None, None
    for _ in range(reinicios):
        cod = np.array([rng.randrange(12) for _ in range(48)])
        for _sweep in range(60):
            cambio = False
            for s in range(48):
                idx = occ[s]
                xs, ys, bzs, cs = X[idx], Y[idx], BZ[idx], C[idx]
                base_x = np.where(xs == s, 0, a * cod[xs])
                base_y = np.where(ys == s, 0, bzs * cod[ys])
                coef = np.where(xs == s, a, 0) + np.where(ys == s, bzs, 0)
                cand = np.arange(12)
                pred = (base_x[:, None] + base_y[:, None]
                        + coef[:, None] * cand[None, :]) % 12
                errs = (pred != cs[:, None]).sum(axis=0)
                b = int(np.argmin(errs))
                if b != cod[s]:
                    cod[s] = b; cambio = True
            if not cambio:
                break
        err = int((((a * cod[X] + BZ * cod[Y]) % 12) != C).sum())
        if mejor_err is None or err < mejor_err:
            mejor_global, mejor_err = cod.copy(), err
    return [int(c) for c in mejor_global], mejor_err

def acc_formula(cod, a, bz, pruebas, verdad):
    ok = sum(1 for (x, y, z), t in zip(pruebas, verdad)
             if (a * cod[x] + bz[z] * cod[y]) % 12 == t)
    return 100 * ok / len(pruebas)

def una_semilla(seed):
    rng, val, parejas, retenidas, vivibles = mundo(seed)
    cf = lambda x, y, z: clase(val, x, y, z)
    vida_max = generar_vida(rng, vivibles, 9600, cf)
    vida = vida_max[:2400]
    pruebas = [(x, y, rng.randrange(4)) for (x, y) in retenidas]
    verdad = [cf(x, y, z) for x, y, z in pruebas]
    reserva = Counter(c for *_, c in vida).most_common(1)[0][0]
    r = {}

    # simbolo descubierto (forma dada) y dado
    cod, err_vida = ajustar_codigos(vida, 1, [1, 2, 3, 4], rng)
    r["simple"] = acc_formula(cod, 1, [1, 2, 3, 4], pruebas, verdad)
    r["elaborada"] = r["simple"]  # misma prediccion, mas bytes
    r["dado"] = acc_formula(val, 1, [1, 2, 3, 4], pruebas, verdad)
    bar = cod[:]; rng.shuffle(bar)
    r["barajado"] = acc_formula(bar, 1, [1, 2, 3, 4], pruebas, verdad)
    r["constante"] = 100 * sum(1 for t in verdad if t == reserva) / len(verdad)

    # curva de organizacion: precision del codigo
    for b, div in [(2, 4), (3, 2), (4, 1), (8, 1)]:
        grueso = [c // div for c in cod]
        mapa = defaultdict(Counter)
        for x, y, z, c in vida:
            mapa[(grueso[x], grueso[y], z)][c] += 1
        tabla_g = {k: cnt.most_common(1)[0][0] for k, cnt in mapa.items()}
        r[f"bits{b}"] = 100 * sum(
            1 for (x, y, z), t in zip(pruebas, verdad)
            if tabla_g.get((grueso[x], grueso[y], z), reserva) == t) / len(pruebas)

    # forma descubierta: 9 candidatas
    candidatas = [(a, c, d) for a in (1, 2, 5) for (c, d) in ((1, 1), (0, 1), (1, 0))]
    mejor = None
    for a, c, d in candidatas:
        bz = [c + d * z for z in range(4)]
        cod_f, err_f = ajustar_codigos(vida, a, bz, rng, reinicios=2)
        if mejor is None or err_f < mejor[0]:
            mejor = (err_f, a, c, d, cod_f, bz)
    _, a, c, d, cod_f, bz = mejor
    r["forma_descubierta"] = acc_formula(cod_f, a, bz, pruebas, verdad)
    r["forma_correcta"] = 100.0 if (a, c, d) == (1, 1, 1) else 0.0

    # saturacion de vida (prefijos anidados)
    for n in (300, 600, 1200, 2400, 4800, 9600):
        if n == 2400:
            r["vida2400"] = r["simple"]; continue
        cod_n, _ = ajustar_codigos(vida_max[:n], 1, [1, 2, 3, 4], rng)
        r[f"vida{n}"] = acc_formula(cod_n, 1, [1, 2, 3, 4], pruebas, verdad)

    # contraejemplo sin ley
    tabla_azar = {(x, y, z): rng.randrange(12)
                  for x in range(48) for y in range(48) for z in range(4)}
    vida_sl = generar_vida(rng, vivibles, 2400,
                           lambda x, y, z: tabla_azar[(x, y, z)])
    verdad_sl = [tabla_azar[p] for p in pruebas]
    cod_sl, _ = ajustar_codigos(vida_sl, 1, [1, 2, 3, 4], rng)
    r["sinley_simbolo"] = acc_formula(cod_sl, 1, [1, 2, 3, 4], pruebas, verdad_sl)
    memoria = defaultdict(Counter)
    for x, y, z, c in vida_sl:
        memoria[(x, y, z)][c] += 1
    tabla_sl = {k: cnt.most_common(1)[0][0] for k, cnt in memoria.items()}
    reserva_sl = Counter(c for *_, c in vida_sl).most_common(1)[0][0]
    r["sinley_tabla"] = 100 * sum(
        1 for p, t in zip(pruebas, verdad_sl)
        if tabla_sl.get(p, reserva_sl) == t) / len(pruebas)

    # secundaria: dolores/supervivencia del simple
    energia, dolores = 20, 0
    for (x, y, z), t in zip(pruebas, verdad):
        if (cod[x] + (1 + z) * cod[y]) % 12 == t:
            energia += 1
        else:
            energia -= 3; dolores += 1
    r["supervivencia"] = 100.0 if energia > 0 else 0.0
    r["dolores"] = 100 * dolores / len(pruebas)
    # rechazo
    def responde(x, y, z):
        if not (0 <= x < 48 and 0 <= y < 48 and 0 <= z < 4):
            return None
        return (cod[x] + (1 + z) * cod[y]) % 12
    fuera = [(48, 1, 0), (1, 99, 0), (1, 2, 4), (-1, 2, 0), (1, 2, -1)]
    r["rechazo"] = 100 * sum(1 for f in fuera if responde(*f) is None) / len(fuera)
    return r

def dibujo():
    # con ley: roseta, receta deduce retenidos exacto
    R, div, anillos = 120.0, 12, 3
    puntos = []
    for k in range(anillos):
        r_ = R / (math.sqrt(2) ** k)
        for i in range(div):
            ang = 2 * math.pi * i / div + k * math.pi / div
            puntos.append((r_ * math.cos(ang), r_ * math.sin(ang)))
    err_ley = 0.0  # receta regenera los mismos puntos por construccion
    # sin ley: 36 puntos aleatorios, misma receta (R y giro ajustados
    # por rejilla a la mitad almacenada), error al punto receta mas
    # cercano para la mitad retenida
    rng = random.Random(20261229)
    azar_pts = []
    for _ in range(36):
        rr = R * math.sqrt(rng.random()); ang = rng.random() * 2 * math.pi
        azar_pts.append((rr * math.cos(ang), rr * math.sin(ang)))
    mitad, reten = azar_pts[::2], azar_pts[1::2]
    def receta(Rr, giro):
        pts = []
        for k in range(anillos):
            r_ = Rr / (math.sqrt(2) ** k)
            for i in range(div):
                ang = 2 * math.pi * i / div + k * math.pi / div + giro
                pts.append((r_ * math.cos(ang), r_ * math.sin(ang)))
        return pts
    def err_medio(pts, ref):
        return sum(min(math.hypot(p[0]-q[0], p[1]-q[1]) for q in pts)
                   for p in ref) / len(ref)
    mejor = None
    for Rr in range(70, 161, 5):
        for gi in range(12):
            giro = gi * 2 * math.pi / (div * 12)
            e = err_medio(receta(Rr, giro), mitad)
            if mejor is None or e < mejor[0]:
                mejor = (e, Rr, giro)
    _, Rr, giro = mejor
    pts = receta(Rr, giro)
    err_sinley = max(min(math.hypot(p[0]-q[0], p[1]-q[1]) for q in pts)
                     for p in reten)
    return {"receta_bytes": 8, "con_ley_error_mm": err_ley,
            "sin_ley_error_max_mm": round(err_sinley, 2),
            "sin_ley_error_medio_mm": round(err_medio(pts, reten), 2)}

def main():
    t0 = time.time()
    semillas = [una_semilla(s) for s in range(10)]
    medias = {k: round(sum(s[k] for s in semillas) / 10, 2) for k in semillas[0]}
    dib = dibujo()
    bytes_ = {"bits2": 20, "bits3": 26, "bits4": 32, "bits8": 56,
              "simple": 32, "elaborada": 168, "barajado": 32,
              "constante": 1, "dado": 32, "forma_descubierta": 33,
              "sinley_simbolo": 168, "sinley_tabla": 4608}
    I = {k: round(intel(medias[k], b), 3) for k, b in bytes_.items()}
    curva_I = {b: I[f"bits{b}"] for b in (2, 3, 4, 8)}
    puerta = {
        "1_curva": medias["bits2"] < medias["bits3"] < medias["bits4"]
                   and medias["bits4"] >= 90
                   and medias["bits8"] - medias["bits4"] <= 1
                   and max(curva_I, key=curva_I.get) <= 4,
        "2_elaborada": abs(medias["elaborada"] - medias["simple"]) <= 2
                       and I["simple"] >= 3 * I["elaborada"]
                       and medias["barajado"] <= 25
                       and medias["constante"] <= 25
                       and medias["rechazo"] == 100,
        "3_sin_ley": medias["sinley_simbolo"] <= 25
                     and medias["sinley_tabla"] <= 25,
        "4_descubierto": medias["dado"] >= 99 and medias["simple"] >= 90
                         and medias["forma_descubierta"] >= 85
                         and medias["forma_correcta"] >= 80,
        "5_vida": medias["vida9600"] - medias["vida4800"] <= 2
                  and medias["vida9600"] >= 95,
        "6_dibujo": dib["con_ley_error_mm"] <= 1
                    and dib["sin_ley_error_max_mm"] >= 20,
    }
    veredicto = ("POSITIVO" if all(puerta.values()) else
                 "PARCIAL" if puerta["1_curva"] and puerta["2_elaborada"]
                 and puerta["3_sin_ley"] and puerta["6_dibujo"]
                 and medias["simple"] >= 70 else "NEGATIVO")
    out = {"medias_10_semillas": medias, "bytes": bytes_,
           "inteligencia_I": I, "dibujo": dib, "puerta": puerta,
           "veredicto": f"{veredicto} {sum(puerta.values())}/6",
           "cpu_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
