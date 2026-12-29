"""Correccion hasta donde: S hasta 1536, dosis de vida, ley m=24/48,
niveles L=6..8. Ver PLAN-CORRECCION.md (puerta MCP)."""
import json, math, os, random, time, zlib
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

def acc(preds, verdad):
    return 100 * sum(1 for p, t in zip(preds, verdad) if p == t) / len(verdad)

def ajustar(vida, ks, S, m, rng, reinicios=3):
    X = np.array([t[0] for t in vida]); Y = np.array([t[1] for t in vida])
    Z = np.array([t[2] for t in vida]); C = np.array([t[3] for t in vida])
    KZ = np.array(ks)[Z]
    occ = [np.where((X == s) | (Y == s))[0] for s in range(S)]
    mejor, mejor_err = None, None
    for _ in range(reinicios):
        cod = np.array([rng.randrange(m) for _ in range(S)])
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
                cand = np.arange(m)
                pred = (base_x[:, None] + base_y[:, None]
                        + coef[:, None] * cand[None, :]) % m
                b = int(np.argmin((pred != cs[:, None]).sum(axis=0)))
                if b != cod[s]:
                    cod[s] = b; cambio = True
            if not cambio:
                break
        err = int((((cod[X] + KZ * cod[Y]) % m) != C).sum())
        if mejor_err is None or err < mejor_err:
            mejor, mejor_err = cod.copy(), err
    return [int(c) for c in mejor]

def mundo(m, alias, ks, vida_n, seed, tag):
    S, Z = m * alias, len(ks)
    rng = random.Random(zlib.crc32(tag.encode()) + seed * 1000003)
    v = [i // alias for i in range(S)]
    perm = list(range(S)); rng.shuffle(perm)
    val = [0] * S
    for nm, idx in enumerate(perm):
        val[nm] = v[idx]
    def clase(vv, x, y, z):
        return (vv[x] + ks[z] * vv[y]) % m
    parejas = [(x, y) for x in range(S) for y in range(S)]
    rng.shuffle(parejas)
    retenidas, vivibles = parejas[:len(parejas) // 4], parejas[len(parejas) // 4:]
    vida = []
    for _ in range(vida_n):
        x, y = vivibles[rng.randrange(len(vivibles))]
        z = rng.randrange(Z)
        c = clase(val, x, y, z)
        if rng.random() < 0.02:
            c = rng.randrange(m)
        vida.append((x, y, z, c))
    pruebas = [(x, y, rng.randrange(Z)) for (x, y) in retenidas[:2000]]
    verdad = [clase(val, x, y, z) for x, y, z in pruebas]
    return dict(m=m, S=S, Z=Z, ks=ks, val=val, clase=clase, vida=vida,
                pruebas=pruebas, verdad=verdad, retenidas=retenidas,
                vivibles=vivibles, rng=rng)

def brazo_base(w):
    rng, S, Z, ks, m = w["rng"], w["S"], w["Z"], w["ks"], w["m"]
    cod = ajustar(w["vida"], ks, S, m, rng)
    def c1(cd, x, y, z):
        return (cd[x] + ks[z] * cd[y]) % m
    preds = [c1(cod, x, y, z) for x, y, z in w["pruebas"]]
    bar = cod[:]; rng.shuffle(bar)
    reserva = Counter(c for *_, c in w["vida"]).most_common(1)[0][0]
    bits = math.ceil(math.log2(m))
    b = math.ceil(S * bits / 8) + Z + 4
    ood = acc(preds, w["verdad"])
    rev = acc([c1(bar, x, y, z) for x, y, z in w["pruebas"]], w["verdad"])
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
    return {k: sum(f[k] for f in filas) / len(filas) for k in filas[0]}

def main():
    t0 = time.time()
    R = {}

    # A. S=768 y 1536, proporcional vs fija 2400 (3 semillas)
    R["simbolos"] = {}
    for alias in [64, 128]:
        S = 12 * alias
        for regimen, vida_n in [("proporcional", 50 * S), ("fija2400", 2400)]:
            filas = []
            for seed in range(3):
                w = mundo(12, alias, [1, 2, 3, 4], vida_n, seed,
                          f"corr-sim-{alias}-{regimen}")
                _cod, r = brazo_base(w)
                r["vida"] = vida_n
                filas.append(r)
            R["simbolos"][f"S{S}_{regimen}"] = dict(
                media=media(filas), semillas=filas)
            mm = R["simbolos"][f"S{S}_{regimen}"]["media"]
            print(f"A S={S} {regimen} vida={vida_n} OOD={mm['ood']:.2f} "
                  f"rev={mm['revuelto']:.2f} I={mm['I']:.0f} "
                  f"alcance={mm['alcance']:.0f} "
                  f"alc/B={mm['alcance_por_byte']:.0f}", flush=True)

    # B. Dosis de vida S=384 (5 semillas)
    R["dosis"] = {}
    for vida_n in [300, 600, 1200, 2400]:
        filas = []
        for seed in range(5):
            w = mundo(12, 32, [1, 2, 3, 4], vida_n, seed, f"corr-dosis-{vida_n}")
            _cod, r = brazo_base(w)
            r["vida"] = vida_n
            r["vida_por_simbolo"] = vida_n / 384
            filas.append(r)
        R["dosis"][f"vida{vida_n}"] = dict(media=media(filas), semillas=filas)
        mm = R["dosis"][f"vida{vida_n}"]["media"]
        print(f"B S=384 vida={vida_n} ({vida_n/384:.2f}/simbolo) "
              f"OOD={mm['ood']:.2f}", flush=True)

    # C. Ley rica m=24 y 48 (3 semillas)
    R["ley_rica"] = {}
    for m in [24, 48]:
        S = m * 4
        filas = []
        for seed in range(3):
            w = mundo(m, 4, [1, 2, 3, 4], 50 * S, seed, f"corr-ley-{m}")
            _cod, r = brazo_base(w)
            r["vida"] = 50 * S
            filas.append(r)
        R["ley_rica"][f"m{m}"] = dict(media=media(filas), semillas=filas)
        mm = R["ley_rica"][f"m{m}"]["media"]
        print(f"C m={m} S={S} OOD={mm['ood']:.2f} rev={mm['revuelto']:.2f} "
              f"I={mm['I']:.0f} bytes={mm['bytes']:.0f}", flush=True)

    # D. Niveles L=6,7,8 (5 semillas)
    R["niveles"] = {}
    filas_nivel = {L: [] for L in [6, 7, 8]}
    for seed in range(5):
        w = mundo(12, 8, [1, 2, 3, 4], 50 * 96, seed, "corr-niveles")
        cod, _r = brazo_base(w)
        rng = w["rng"]
        # aprender coeficiente con 600 experiencias nivel 2
        qs = []
        for _ in range(600):
            x, y = w["vivibles"][rng.randrange(len(w["vivibles"]))]
            u, t = w["vivibles"][rng.randrange(len(w["vivibles"]))]
            qs.append((x, y, rng.randrange(4), u, t, rng.randrange(4)))
        pares_cod = [(w["clase"](cod, q[0], q[1], q[2]),
                      w["clase"](cod, q[3], q[4], q[5])) for q in qs]
        verdad_q = [(w["clase"](w["val"], q[0], q[1], q[2])
                     + 2 * w["clase"](w["val"], q[3], q[4], q[5])) % 12
                    for q in qs]
        obs = [t if rng.random() >= 0.02 else rng.randrange(12)
               for t in verdad_q]
        coef = max(range(1, 12), key=lambda c: sum(
            1 for (a, b), o in zip(pares_cod, obs) if (a + c * b) % 12 == o))
        for L in [6, 7, 8]:
            n_pares = 2 ** (L - 1)
            preguntas, verdad, sin_comp = [], [], []
            for _ in range(400):
                hojas_v, hojas_p = [], []
                for _i in range(n_pares):
                    x, y = w["retenidas"][rng.randrange(len(w["retenidas"]))]
                    z = rng.randrange(4)
                    hojas_v.append(w["clase"](w["val"], x, y, z))
                    hojas_p.append(w["clase"](cod, x, y, z))
                def componer(hojas):
                    while len(hojas) > 1:
                        hojas = [(hojas[i] + coef * hojas[i + 1]) % 12
                                 for i in range(0, len(hojas), 2)]
                    return hojas[0]
                verdad.append(componer(hojas_v))
                preguntas.append(componer(hojas_p))
                sin_comp.append(hojas_p[0])
            filas_nivel[L].append(dict(
                ood=acc(preguntas, verdad),
                sin_composicion=acc(sin_comp, verdad),
                coef_aprendido=coef, simbolos_por_pregunta=2 ** L))
    for L in [6, 7, 8]:
        R["niveles"][f"L{L}"] = dict(media=media(filas_nivel[L]),
                                     semillas=filas_nivel[L])
        mm = R["niveles"][f"L{L}"]["media"]
        print(f"D L={L} ({2**L} simbolos/pregunta) OOD={mm['ood']:.2f} "
              f"sin={mm['sin_composicion']:.2f}", flush=True)

    azar12 = 100 / 12
    sim = R["simbolos"]
    clausulas = {}
    clausulas["1_S768_S1536_proporcional"] = all(
        sim[f"S{S}_proporcional"]["media"]["ood"] >= 90
        and sim[f"S{S}_proporcional"]["media"]["revuelto"] <= azar12 + 15
        and sim[f"S{S}_proporcional"]["media"]["constante"] <= azar12 + 15
        and sim[f"S{S}_proporcional"]["media"]["rechazo"] == 100
        for S in [768, 1536])
    clausulas["2_ruptura_vida_fija_S1536"] = (
        sim["S1536_proporcional"]["media"]["ood"]
        - sim["S1536_fija2400"]["media"]["ood"] >= 30)
    clausulas["3_curva_dosis_S384"] = (
        R["dosis"]["vida300"]["media"]["ood"] <= 50
        and R["dosis"]["vida2400"]["media"]["ood"] >= 90)
    clausulas["4_ley_rica"] = all(
        R["ley_rica"][f"m{m}"]["media"]["ood"] >= 90 for m in [24, 48])
    clausulas["5_nivel_L8"] = (
        R["niveles"]["L8"]["media"]["ood"] >= 90
        and R["niveles"]["L8"]["media"]["sin_composicion"] <= 40)
    R["clausulas"] = clausulas
    if all(clausulas.values()):
        veredicto = "POSITIVO"
    elif clausulas["1_S768_S1536_proporcional"] and clausulas["4_ley_rica"]:
        veredicto = "PARCIAL"
    else:
        veredicto = "NEGATIVO"
    R["veredicto_correccion"] = veredicto
    R["cpu_seconds"] = time.time() - t0
    with open(os.path.join(HERE, "results-correccion.json"), "w",
              encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)
    print("CLAUSULAS", json.dumps(clausulas))
    print("VEREDICTO CORRECCION", veredicto, f"cpu={R['cpu_seconds']:.1f}s")

if __name__ == "__main__":
    main()
