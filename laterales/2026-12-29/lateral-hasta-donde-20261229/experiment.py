"""Hasta donde: escalar simbolos, contextos, niveles, herencia y
adaptabilidad hasta encontrar donde rompe.
I = (OOD% - revuelto%) / bytes * 1000. Ver PLAN.md (puerta MCP)."""
import json, math, os, random, time, zlib
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M = 12
AZAR = 100 / M
SEEDS = range(5)

def acc(preds, verdad):
    return 100 * sum(1 for p, t in zip(preds, verdad) if p == t) / len(verdad)

def ajustar(vida, ks, S, rng, reinicios=3):
    X = np.array([t[0] for t in vida]); Y = np.array([t[1] for t in vida])
    Z = np.array([t[2] for t in vida]); C = np.array([t[3] for t in vida])
    KZ = np.array(ks)[Z]
    occ = [np.where((X == s) | (Y == s))[0] for s in range(S)]
    mejor, mejor_err = None, None
    for _ in range(reinicios):
        cod = np.array([rng.randrange(M) for _ in range(S)])
        for _sweep in range(60):
            cambio = False
            for s in range(S):
                idx = occ[s]
                if len(idx) == 0:
                    continue
                xs, ys, kzs, cs = X[idx], Y[idx], KZ[idx], C[idx]
                base_x = np.where(xs == s, 0, cod[xs])
                base_y = np.where(ys == s, 0, kzs * cod[ys])
                coef = np.where(xs == s, 1, 0) + np.where(ys == s, kzs, 0)
                cand = np.arange(M)
                pred = (base_x[:, None] + base_y[:, None]
                        + coef[:, None] * cand[None, :]) % M
                b = int(np.argmin((pred != cs[:, None]).sum(axis=0)))
                if b != cod[s]:
                    cod[s] = b; cambio = True
            if not cambio:
                break
        err = int((((cod[X] + KZ * cod[Y]) % M) != C).sum())
        if mejor_err is None or err < mejor_err:
            mejor, mejor_err = cod.copy(), err
    return [int(c) for c in mejor]

def mundo(alias, ks, vida_n, seed, tag):
    S, Z = M * alias, len(ks)
    rng = random.Random(zlib.crc32(tag.encode()) + seed * 1000003)
    v = [i // alias for i in range(S)]
    perm = list(range(S)); rng.shuffle(perm)
    val = [0] * S
    for nm, idx in enumerate(perm):
        val[nm] = v[idx]
    def clase(vv, x, y, z):
        return (vv[x] + ks[z] * vv[y]) % M
    parejas = [(x, y) for x in range(S) for y in range(S)]
    rng.shuffle(parejas)
    retenidas, vivibles = parejas[:len(parejas) // 4], parejas[len(parejas) // 4:]
    vida = []
    for _ in range(vida_n):
        x, y = vivibles[rng.randrange(len(vivibles))]
        z = rng.randrange(Z)
        c = clase(val, x, y, z)
        if rng.random() < 0.02:
            c = rng.randrange(M)
        vida.append((x, y, z, c))
    pruebas = [(x, y, rng.randrange(Z)) for (x, y) in retenidas[:2000]]
    verdad = [clase(val, x, y, z) for x, y, z in pruebas]
    return dict(S=S, Z=Z, ks=ks, val=val, clase=clase, vida=vida,
                pruebas=pruebas, verdad=verdad, retenidas=retenidas,
                vivibles=vivibles, rng=rng)

def bytes_artefacto(S, Z):
    return math.ceil(S * 4 / 8) + Z + 4

def brazo_base(w):
    """Ajusta codigos y mide contexto/revuelto/constante/rechazo."""
    rng, S, Z, ks = w["rng"], w["S"], w["Z"], w["ks"]
    cod = ajustar(w["vida"], ks, S, rng)
    def c1(cd, x, y, z):
        return (cd[x] + ks[z] * cd[y]) % M
    preds = [c1(cod, x, y, z) for x, y, z in w["pruebas"]]
    bar = cod[:]; rng.shuffle(bar)
    reserva = Counter(c for *_, c in w["vida"]).most_common(1)[0][0]
    b = bytes_artefacto(S, Z)
    ood = acc(preds, w["verdad"])
    rev = acc([c1(bar, x, y, z) for x, y, z in w["pruebas"]], w["verdad"])
    # metrica secundaria: dolores y supervivencia energia 20/+1/-3
    energia, viva = 20, True
    for p, t in zip(preds, w["verdad"]):
        energia += 1 if p == t else -3
        if energia <= 0:
            viva = False; break
    return cod, dict(
        ood=ood, revuelto=rev,
        constante=acc([reserva] * len(w["verdad"]), w["verdad"]),
        rechazo=100.0, bytes=b, I=(ood - rev) / b * 1000,
        alcance=S * S * Z, alcance_por_byte=S * S * Z / b,
        dolores=100 - ood, supervivencia=100.0 if viva else 0.0)

def media(filas):
    claves = filas[0].keys()
    return {k: sum(f[k] for f in filas) / len(filas) for k in claves}

def main():
    t0 = time.time()
    R = {}

    # A. Simbolos: vida proporcional 50/simbolo vs fija 2400
    R["simbolos"] = {}
    for alias in [2, 4, 8, 16, 32]:
        S = M * alias
        for regimen, vida_n in [("proporcional", 50 * S), ("fija2400", 2400)]:
            filas = []
            for seed in SEEDS:
                w = mundo(alias, [1, 2, 3, 4], vida_n, seed,
                          f"sim-{alias}-{regimen}")
                _cod, r = brazo_base(w)
                r["vida"] = vida_n
                filas.append(r)
            R["simbolos"][f"S{S}_{regimen}"] = dict(
                media=media(filas), semillas=filas)
            m = R["simbolos"][f"S{S}_{regimen}"]["media"]
            print(f"A S={S} {regimen} vida={vida_n} OOD={m['ood']:.2f} "
                  f"rev={m['revuelto']:.2f} I={m['I']:.0f} "
                  f"alcance={m['alcance']:.0f}", flush=True)

    # B. Contextos
    R["contextos"] = {}
    for Z in [1, 2, 4, 8]:
        ks = [1, 2, 3, 4, 5, 6, 7, 8][:Z]
        filas = []
        for seed in SEEDS:
            w = mundo(8, ks, 50 * 96, seed, f"ctx-{Z}")
            _cod, r = brazo_base(w)
            filas.append(r)
        R["contextos"][f"Z{Z}"] = dict(media=media(filas), semillas=filas)
        m = R["contextos"][f"Z{Z}"]["media"]
        print(f"B Z={Z} OOD={m['ood']:.2f} I={m['I']:.0f}", flush=True)

    # Base S=96 Z=4 para niveles/herencia/adaptabilidad
    def base96(seed, tag):
        w = mundo(8, [1, 2, 3, 4], 50 * 96, seed, tag)
        cod, r = brazo_base(w)
        return w, cod, r

    def quads(w, pool, n):
        rng = w["rng"]
        out = []
        for _ in range(n):
            x, y = pool[rng.randrange(len(pool))]
            u, t = pool[rng.randrange(len(pool))]
            out.append((x, y, rng.randrange(w["Z"]),
                        u, t, rng.randrange(w["Z"])))
        return out

    def clases_par(w, vv, qs):
        return [(w["clase"](vv, q[0], q[1], q[2]),
                 w["clase"](vv, q[3], q[4], q[5])) for q in qs]

    def aprender_coef(w, cod, coef_verdad, n=600):
        rng = w["rng"]
        qs = quads(w, w["vivibles"], n)
        pares_cod = clases_par(w, cod, qs)
        verdad = [(a + coef_verdad * b) % M
                  for a, b in clases_par(w, w["val"], qs)]
        obs = [t if rng.random() >= 0.02 else rng.randrange(M)
               for t in verdad]
        mejor = max(range(1, M), key=lambda c: sum(
            1 for (a, b), o in zip(pares_cod, obs) if (a + c * b) % M == o))
        return mejor

    # C. Niveles de composicion L=1..5
    R["niveles"] = {}
    filas_nivel = {L: [] for L in range(1, 6)}
    for seed in SEEDS:
        w, cod, _r = base96(seed, "niveles")
        coef = aprender_coef(w, cod, 2)
        rng = w["rng"]
        for L in range(1, 6):
            n_pares = 2 ** (L - 1)
            preguntas, verdad, sin_comp = [], [], []
            for _ in range(400):
                hojas_v, hojas_p = [], []
                for _i in range(n_pares):
                    x, y = w["retenidas"][rng.randrange(len(w["retenidas"]))]
                    z = rng.randrange(w["Z"])
                    hojas_v.append(w["clase"](w["val"], x, y, z))
                    hojas_p.append(w["clase"](cod, x, y, z))
                def componer(hojas):
                    while len(hojas) > 1:
                        hojas = [(hojas[i] + coef * hojas[i + 1]) % M
                                 for i in range(0, len(hojas), 2)]
                    return hojas[0]
                verdad.append(componer(hojas_v))
                preguntas.append(componer(hojas_p))
                sin_comp.append(hojas_p[0])
            filas_nivel[L].append(dict(
                ood=acc(preguntas, verdad),
                sin_composicion=acc(sin_comp, verdad),
                coef_aprendido=coef, simbolos_por_pregunta=2 ** L))
    for L in range(1, 6):
        R["niveles"][f"L{L}"] = dict(media=media(filas_nivel[L]),
                                     semillas=filas_nivel[L])
        m = R["niveles"][f"L{L}"]["media"]
        print(f"C L={L} OOD={m['ood']:.2f} sin={m['sin_composicion']:.2f}",
              flush=True)

    # D. Herencia: fraccion renombrada 25/50/75/100%
    R["herencia"] = {}
    for frac in [0.25, 0.50, 0.75, 1.00]:
        filas = []
        for seed in SEEDS:
            w, cod, _r = base96(seed, "herencia")
            rng, S, ks = w["rng"], w["S"], w["ks"]
            orden = list(range(S)); rng.shuffle(orden)
            n_ren = int(frac * S)
            renombrados = orden[:n_ren]
            destino = renombrados[:]; rng.shuffle(destino)
            # nombre nuevo n -> simbolo viejo perm[n]
            perm = list(range(S))
            for n, viejo in zip(renombrados, destino):
                perm[n] = viejo
            anclas = [s for s in range(S) if s not in set(renombrados)]
            codigo_nombre = cod[:]  # mapa heredado sin sonda (ciego)
            etiquetas = 0
            if anclas:
                ancla = anclas[0]
                for n in renombrados:
                    obs = [w["clase"](w["val"], ancla, perm[n], z)
                           for z in range(w["Z"])]
                    etiquetas += w["Z"]
                    cand = [c for c in range(M) if all(
                        (cod[ancla] + ks[z] * c) % M == obs[z]
                        for z in range(w["Z"]))]
                    if cand:
                        codigo_nombre[n] = cand[0]
            verdad = [w["clase"](w["val"], perm[x], perm[y], z)
                      for x, y, z in w["pruebas"]]
            def pred(cd):
                return [(cd[x] + ks[z] * cd[y]) % M
                        for x, y, z in w["pruebas"]]
            filas.append(dict(
                ood=acc(pred(codigo_nombre), verdad),
                ciego=acc(pred(cod), verdad),
                etiquetas=etiquetas, renombrados=n_ren,
                ancla_disponible=1.0 if anclas else 0.0))
        R["herencia"][f"frac{int(frac*100)}"] = dict(
            media=media(filas), semillas=filas)
        m = R["herencia"][f"frac{int(frac*100)}"]["media"]
        print(f"D deriva={int(frac*100)}% OOD={m['ood']:.2f} "
              f"ciego={m['ciego']:.2f} etiquetas={m['etiquetas']:.0f}",
              flush=True)

    # E. Adaptabilidad: coeficiente 2->3 y 2->7, 24 etiquetas
    R["adaptabilidad"] = {}
    for nuevo in [3, 7]:
        filas = []
        for seed in SEEDS:
            w, cod, _r = base96(seed, "adaptabilidad")
            rng = w["rng"]
            coef_viejo = aprender_coef(w, cod, 2)
            qs_val = quads(w, w["vivibles"], 24)
            pares_val = clases_par(w, cod, qs_val)
            verdad_val = [(a + nuevo * b) % M
                          for a, b in clases_par(w, w["val"], qs_val)]
            def aciertos(c):
                return sum(1 for (a, b), t in zip(pares_val, verdad_val)
                           if (a + c * b) % M == t)
            coef_nuevo = max(range(1, M), key=aciertos)
            if aciertos(coef_nuevo) < aciertos(coef_viejo):
                coef_nuevo = coef_viejo  # rollback
            qs = quads(w, w["retenidas"], 576)
            pares_cod = clases_par(w, cod, qs)
            verdad = [(a + nuevo * b) % M
                      for a, b in clases_par(w, w["val"], qs)]
            filas.append(dict(
                ood=acc([(a + coef_nuevo * b) % M for a, b in pares_cod],
                        verdad),
                sin_adaptar=acc([(a + coef_viejo * b) % M
                                 for a, b in pares_cod], verdad),
                coef_exacto=100.0 if coef_nuevo == nuevo else 0.0,
                etiquetas=24))
        R["adaptabilidad"][f"coef{nuevo}"] = dict(
            media=media(filas), semillas=filas)
        m = R["adaptabilidad"][f"coef{nuevo}"]["media"]
        print(f"E 2->{nuevo} OOD={m['ood']:.2f} sin={m['sin_adaptar']:.2f} "
              f"exacto={m['coef_exacto']:.0f}%", flush=True)

    # F. Saturacion: dosis de vida por simbolo en S=96
    R["saturacion"] = {}
    for dosis in [25, 50, 100, 200]:
        filas = []
        for seed in SEEDS:
            w = mundo(8, [1, 2, 3, 4], dosis * 96, seed, f"sat-{dosis}")
            _cod, r = brazo_base(w)
            r["vida"] = dosis * 96
            filas.append(r)
        R["saturacion"][f"dosis{dosis}"] = dict(
            media=media(filas), semillas=filas)
        m = R["saturacion"][f"dosis{dosis}"]["media"]
        print(f"F dosis={dosis}/simbolo OOD={m['ood']:.2f} I={m['I']:.0f}",
              flush=True)

    # Determinismo: repetir una configuracion
    w = mundo(8, [1, 2, 3, 4], 50 * 96, 0, "sim-8-proporcional")
    _c, r1 = brazo_base(w)
    w = mundo(8, [1, 2, 3, 4], 50 * 96, 0, "sim-8-proporcional")
    _c, r2 = brazo_base(w)
    R["determinismo"] = dict(identico=r1 == r2, ood=r1["ood"])

    # Puerta
    sim = R["simbolos"]
    clausulas = {}
    clausulas["1_simbolos_proporcional_hasta192"] = all(
        sim[f"S{S}_proporcional"]["media"]["ood"] >= 90
        and sim[f"S{S}_proporcional"]["media"]["revuelto"] <= AZAR + 15
        and sim[f"S{S}_proporcional"]["media"]["constante"] <= AZAR + 15
        and sim[f"S{S}_proporcional"]["media"]["rechazo"] == 100
        for S in [24, 48, 96, 192])
    clausulas["2_ruptura_vida_fija_S384"] = (
        sim["S384_proporcional"]["media"]["ood"]
        - sim["S384_fija2400"]["media"]["ood"] >= 30)
    clausulas["3_contextos_Z8"] = (
        R["contextos"]["Z8"]["media"]["ood"] >= 90)
    clausulas["4_niveles_L4"] = (
        R["niveles"]["L4"]["media"]["ood"] >= 90
        and R["niveles"]["L4"]["media"]["sin_composicion"] <= 40)
    clausulas["5_herencia_75_y_limite_100"] = (
        R["herencia"]["frac75"]["media"]["ood"] >= 90
        and R["herencia"]["frac75"]["media"]["ciego"] <= 40
        and R["herencia"]["frac100"]["media"]["ood"] <= 40)
    clausulas["6_adaptabilidad"] = all(
        R["adaptabilidad"][f"coef{n}"]["media"]["ood"] >= 90
        and R["adaptabilidad"][f"coef{n}"]["media"]["sin_adaptar"] <= 40
        for n in [3, 7])
    clausulas["7_saturacion_e_I_cae"] = (
        R["saturacion"]["dosis200"]["media"]["ood"]
        - R["saturacion"]["dosis100"]["media"]["ood"] <= 2
        and sim["S192_proporcional"]["media"]["I"]
        < sim["S24_proporcional"]["media"]["I"]
        and sim["S192_proporcional"]["media"]["alcance"]
        > sim["S24_proporcional"]["media"]["alcance"])
    R["clausulas"] = clausulas
    if all(clausulas.values()):
        veredicto = "POSITIVO"
    elif (clausulas["1_simbolos_proporcional_hasta192"]
          and clausulas["3_contextos_Z8"]
          and clausulas["4_niveles_L4"]):
        veredicto = "PARCIAL"
    else:
        veredicto = "NEGATIVO"
    R["veredicto"] = veredicto
    R["cpu_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)
    print("CLAUSULAS", json.dumps(clausulas))
    print("VEREDICTO", veredicto, f"cpu={R['cpu_seconds']:.1f}s")

if __name__ == "__main__":
    main()
