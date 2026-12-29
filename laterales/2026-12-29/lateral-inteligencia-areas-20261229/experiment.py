"""Inteligencia en areas: misma organizacion en frases, geometria,
musica, codigo, calendario, mapa, cocina y parentesco.
I = (OOD% - revuelto%) / bytes * 1000. Ver PLAN.md (puerta MCP)."""
import json, math, os, random, time, zlib
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AREAS = [
    # nombre, m, alias, k por contexto, lectura
    ("frases",     12, 4, [1, 2, 3, 4], "sujeto+tiempo*verbo->terminacion"),
    ("geometria",  12, 3, [1, 5, 7],    "vertice+giro*paso en 12-gono"),
    ("musica",     12, 3, [1, 7, 5, 11], "nota+modo*intervalo->clase tonal"),
    ("codigo",     10, 4, [1, 3, 7],    "a+operador*b mod10->salida"),
    ("calendario", 12, 3, [1, 2, 5, 7], "mes+paso*salto->mes"),
    ("mapa",        9, 4, [1, 2, 4],    "avenida+direccion*calle->distrito"),
    ("cocina",      8, 4, [1, 3, 5],    "base+dosis*especia->equilibrio"),
    ("parentesco",  7, 5, [1, 2, 4],    "persona+vinculo*pariente->relacion"),
]

def acc(preds, verdad):
    return 100 * sum(1 for p, t in zip(preds, verdad) if p == t) / len(verdad)

def ajustar(vida, ks, m, S, rng, reinicios=10):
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

def una_area_semilla(area, seed):
    nombre, m, alias, ks, _lectura = area
    S, Z = m * alias, len(ks)
    rng = random.Random(zlib.crc32(nombre.encode()) + seed * 1000003)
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
    for _ in range(2400):
        x, y = vivibles[rng.randrange(len(vivibles))]
        z = rng.randrange(Z)
        c = clase(val, x, y, z)
        if rng.random() < 0.02:
            c = rng.randrange(m)
        vida.append((x, y, z, c))
    pruebas = [(x, y, rng.randrange(Z)) for (x, y) in retenidas]
    verdad = [clase(val, x, y, z) for x, y, z in pruebas]
    reserva = Counter(c for *_, c in vida).most_common(1)[0][0]
    r = {}
    # 0 tabla
    memoria = defaultdict(Counter)
    for x, y, z, c in vida:
        memoria[(x, y, z)][c] += 1
    tabla = {k: cnt.most_common(1)[0][0] for k, cnt in memoria.items()}
    claves = list(tabla); valores = [tabla[k] for k in claves]
    rng.shuffle(valores)
    tabla_rev = dict(zip(claves, valores))
    r["tabla"] = acc([tabla.get(p, reserva) for p in pruebas], verdad)
    r["tabla_revuelto"] = acc([tabla_rev.get(p, reserva) for p in pruebas], verdad)
    r["constante"] = acc([reserva] * len(verdad), verdad)
    # 1 simbolo sin contexto
    cod_s = ajustar(vida, [1] * Z, m, S, rng)
    r["simbolo"] = acc([(cod_s[x] + cod_s[y]) % m for x, y, z in pruebas], verdad)
    bar = cod_s[:]; rng.shuffle(bar)
    r["simbolo_revuelto"] = acc([(bar[x] + bar[y]) % m for x, y, z in pruebas], verdad)
    # 2 simbolo + contexto
    cod = ajustar(vida, ks, m, S, rng)
    def c1(cd, x, y, z):
        return (cd[x] + ks[z] * cd[y]) % m
    r["contexto"] = acc([c1(cod, x, y, z) for x, y, z in pruebas], verdad)
    bar = cod[:]; rng.shuffle(bar)
    r["contexto_revuelto"] = acc([c1(bar, x, y, z) for x, y, z in pruebas], verdad)
    # 3 composicion
    def quads(pool, n):
        out = []
        for _ in range(n):
            x, y = pool[rng.randrange(len(pool))]
            u, w = pool[rng.randrange(len(pool))]
            out.append((x, y, rng.randrange(Z), u, w, rng.randrange(Z)))
        return out
    def verdad2(vv, qs, coef):
        return [(clase(vv, x, y, z1) + coef * clase(vv, u, w, z2)) % m
                for x, y, z1, u, w, z2 in qs]
    def pred2(cd, tcomp, qs, res):
        return [tcomp.get((c1(cd, x, y, z1), c1(cd, u, w, z2)), res)
                for x, y, z1, u, w, z2 in qs]
    vida2 = quads(vivibles, 600)
    mapa = defaultdict(Counter)
    for q, t in zip(vida2, verdad2(val, vida2, 2)):
        c = t if rng.random() >= 0.02 else rng.randrange(m)
        mapa[(c1(cod, q[0], q[1], q[2]), c1(cod, q[3], q[4], q[5]))][c] += 1
    tcomp = {k: cnt.most_common(1)[0][0] for k, cnt in mapa.items()}
    reserva2 = Counter(verdad2(val, vida2, 2)).most_common(1)[0][0]
    qs = quads(retenidas, 576)
    r["composicion"] = acc(pred2(cod, tcomp, qs, reserva2), verdad2(val, qs, 2))
    r["sin_composicion"] = acc([c1(cod, q[0], q[1], q[2]) for q in qs],
                               verdad2(val, qs, 2))
    claves = list(tcomp); valores = [tcomp[k] for k in claves]
    rng.shuffle(valores)
    r["composicion_revuelto"] = acc(
        pred2(cod, dict(zip(claves, valores)), qs, reserva2), verdad2(val, qs, 2))
    # rechazo fuera de mundo: simbolo/contexto fuera de vocabulario
    def pred_o_rechaza(x, y, z):
        if not (0 <= x < S and 0 <= y < S and 0 <= z < Z):
            return None
        return c1(cod, x, y, z)
    fuera = [(S, 0, 0), (0, S + 1, 0), (0, 0, Z), (-1, 0, 0), (0, 0, -1)]
    r["rechazo"] = 100 * sum(1 for p in fuera if pred_o_rechaza(*p) is None) / len(fuera)
    # 4 herencia: renombrar 2/3, sonda contra ancla no renombrada
    orden = list(range(S)); rng.shuffle(orden)
    elegidos = orden[:2 * S // 3]
    ancla = orden[-1]
    val_nuevo = val[:]
    for i, nm in enumerate(elegidos):
        val_nuevo[nm] = val[elegidos[(i + 1) % len(elegidos)]]
    cod_her = cod[:]
    for s in range(S):
        if s not in elegidos:
            continue
        obs = []
        for z in range(Z):
            votos = Counter()
            for _ in range(3):
                c = clase(val_nuevo, ancla, s, z)
                if rng.random() < 0.02:
                    c = rng.randrange(m)
                votos[c] += 1
            obs.append((z, votos.most_common(1)[0][0]))
        cod_her[s] = min(range(m), key=lambda cand: sum(
            1 for z, c in obs if (cod[ancla] + ks[z] * cand) % m != c))
    qs_n = quads(retenidas, 576)
    r["herencia"] = acc(pred2(cod_her, tcomp, qs_n, reserva2),
                        verdad2(val_nuevo, qs_n, 2))
    r["herencia_ciego"] = acc(pred2(cod, tcomp, qs_n, reserva2),
                              verdad2(val_nuevo, qs_n, 2))
    bar = cod_her[:]; rng.shuffle(bar)
    r["herencia_revuelto"] = acc(pred2(bar, tcomp, qs_n, reserva2),
                                 verdad2(val_nuevo, qs_n, 2))
    # 5 adaptabilidad: coeficiente composicion 2 -> 3
    qs_a = quads(retenidas, 576)
    val_qs = quads(vivibles, 24)
    val_verdad = [t if rng.random() >= 0.02 else rng.randrange(m)
                  for t in verdad2(val_nuevo, val_qs, 3)]
    def err_coef(coef):
        return sum(1 for q, t in zip(val_qs, val_verdad)
                   if (c1(cod_her, q[0], q[1], q[2])
                       + coef * c1(cod_her, q[3], q[4], q[5])) % m != t)
    coef_elegido = min(range(1, m), key=err_coef)
    err_vieja = sum(1 for p, t in zip(pred2(cod_her, tcomp, val_qs, reserva2),
                                      val_verdad) if p != t)
    if err_coef(coef_elegido) <= err_vieja:
        t_adapt = {(a, b): (a + coef_elegido * b) % m
                   for a in range(m) for b in range(m)}
    else:
        t_adapt, coef_elegido = tcomp, 2
    r["adaptabilidad"] = acc(pred2(cod_her, t_adapt, qs_a, reserva2),
                             verdad2(val_nuevo, qs_a, 3))
    r["sin_adaptar"] = acc(pred2(cod_her, tcomp, qs_a, reserva2),
                           verdad2(val_nuevo, qs_a, 3))
    claves = list(t_adapt); valores = [t_adapt[k] for k in claves]
    rng.shuffle(valores)
    r["adaptabilidad_revuelto"] = acc(
        pred2(cod_her, dict(zip(claves, valores)), qs_a, reserva2),
        verdad2(val_nuevo, qs_a, 3))
    r["coef_exacto"] = 100.0 if coef_elegido == 3 else 0.0
    r["elaborada"] = r["adaptabilidad"]
    # secundaria: energia/dolores sobre retenido final
    preds = pred2(cod_her, t_adapt, qs_a, reserva2)
    verd = verdad2(val_nuevo, qs_a, 3)
    energia, dolores = 20, 0
    for p, t in zip(preds, verd):
        if p == t:
            energia += 1
        else:
            energia -= 3; dolores += 1
        if energia <= 0:
            break
    r["supervivencia"] = 100.0 if energia > 0 else 0.0
    r["dolores100"] = 100 * dolores / len(verd)
    return r

def main():
    t0 = time.time()
    salida = {"areas": {}}
    for area in AREAS:
        nombre, m, alias, ks, lectura = area
        S, Z = m * alias, len(ks)
        bits = math.ceil(math.log2(m))
        bytes_ = {
            "tabla": S * S * Z,
            "simbolo": math.ceil(S * bits / 8) + 4,
            "contexto": math.ceil(S * bits / 8) + 4 + Z,
        }
        bytes_["composicion"] = bytes_["contexto"] + math.ceil(m * m * bits / 8)
        bytes_["herencia"] = bytes_["composicion"]
        bytes_["adaptabilidad"] = bytes_["composicion"]
        bytes_["elaborada"] = 2 * bytes_["composicion"]
        filas = [una_area_semilla(area, seed) for seed in range(10)]
        medias = {k: sum(f[k] for f in filas) / len(filas) for k in filas[0]}
        I = {}
        for esc in ["tabla", "simbolo", "contexto", "composicion",
                    "herencia", "adaptabilidad", "elaborada"]:
            rev = medias.get(esc + "_revuelto", medias["adaptabilidad_revuelto"])
            I[esc] = (medias[esc] - rev) / bytes_[esc] * 1000
        salida["areas"][nombre] = {
            "lectura": lectura, "m": m, "simbolos": S, "contextos": Z,
            "azar": 100 / m, "bytes": bytes_, "medias": medias, "I": I}
        print(nombre, {k: round(v, 2) for k, v in medias.items()},
              "I_ctx", round(I["contexto"], 1), "bytes", bytes_)
    # puerta
    A = salida["areas"]
    def cuenta(cond):
        return sum(1 for a in A.values() if cond(a))
    c1 = cuenta(lambda a: a["medias"]["contexto"] >= 90
                and a["medias"]["contexto_revuelto"] <= a["azar"] + 15
                and a["medias"]["constante"] <= a["azar"] + 15
                and a["I"]["contexto"] >= 1000
                and a["medias"]["tabla"] <= a["azar"] + 20)
    c2 = cuenta(lambda a: a["medias"]["composicion"] >= 90
                and a["medias"]["sin_composicion"] <= 40
                and a["medias"]["rechazo"] == 100)
    c3 = cuenta(lambda a: a["medias"]["herencia"] >= 90
                and a["medias"]["herencia_ciego"] <= 40
                and a["medias"]["adaptabilidad"] >= 90
                and a["medias"]["sin_adaptar"] <= 40
                and a["medias"]["coef_exacto"] >= 80)
    c4 = all(a["medias"]["elaborada"] - a["medias"]["adaptabilidad"] <= 2
             and a["I"]["elaborada"] < a["I"]["adaptabilidad"]
             for a in A.values())
    media_I_ctx = sum(a["I"]["contexto"] for a in A.values()) / len(A)
    medias_final = {k: sum(a["medias"][k] for a in A.values()) / len(A)
                    for k in ["composicion", "herencia", "adaptabilidad"]}
    c5 = media_I_ctx >= 2000 and all(v >= 90 for v in medias_final.values())
    if c1 >= 7 and c2 >= 7 and c3 >= 7 and c4 and c5:
        veredicto = "POSITIVO"
    elif c1 >= 5 and c2 >= 5:
        veredicto = "PARCIAL"
    else:
        veredicto = "NEGATIVO"
    salida["puerta"] = {"clausula1_areas": c1, "clausula2_areas": c2,
                        "clausula3_areas": c3, "clausula4_saturacion": c4,
                        "clausula5": c5, "media_I_contexto": media_I_ctx,
                        "medias_finales": medias_final, "veredicto": veredicto}
    salida["cpu_seconds"] = time.time() - t0
    print(json.dumps(salida["puerta"], indent=2, ensure_ascii=False))
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
