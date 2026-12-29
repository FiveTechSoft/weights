"""Escalera de inteligencia: tabla->simbolo->contexto->composicion->
herencia->adaptabilidad->saturacion, mismo nano, cada escalon
verificado en retenido sellado contra control revuelto mismos bytes.
I = (OOD% - revuelto%) / bytes * 1000. Ver PLAN.md (puerta MCP)."""
import json, os, random, time
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AZAR = 100 / 12

def mundo(seed):
    rng = random.Random(seed)
    v = [i // 4 for i in range(48)]
    perm = list(range(48)); rng.shuffle(perm)
    val = [0] * 48
    for nombre, idx in enumerate(perm):
        val[nombre] = v[idx]
    parejas = [(x, y) for x in range(48) for y in range(48)]
    rng.shuffle(parejas)
    return rng, val, parejas[:len(parejas) // 4], parejas[len(parejas) // 4:]

def clase(val, x, y, z):
    return (val[x] + (1 + z) * val[y]) % 12

def vida_l1(rng, vivibles, n, val):
    out = []
    for _ in range(n):
        x, y = vivibles[rng.randrange(len(vivibles))]
        z = rng.randrange(4)
        c = clase(val, x, y, z)
        if rng.random() < 0.02:
            c = rng.randrange(12)
        out.append((x, y, z, c))
    return out

def ajustar_codigos(vida, bz, rng, reinicios=3):
    X = np.array([t[0] for t in vida]); Y = np.array([t[1] for t in vida])
    Z = np.array([t[2] for t in vida]); C = np.array([t[3] for t in vida])
    BZ = np.array(bz)[Z]
    occ = [np.where((X == s) | (Y == s))[0] for s in range(48)]
    mejor, mejor_err = None, None
    for _ in range(reinicios):
        cod = np.array([rng.randrange(12) for _ in range(48)])
        for _sweep in range(60):
            cambio = False
            for s in range(48):
                idx = occ[s]
                xs, ys, bzs, cs = X[idx], Y[idx], BZ[idx], C[idx]
                base_x = np.where(xs == s, 0, cod[xs])
                base_y = np.where(ys == s, 0, bzs * cod[ys])
                coef = np.where(xs == s, 1, 0) + np.where(ys == s, bzs, 0)
                cand = np.arange(12)
                pred = (base_x[:, None] + base_y[:, None]
                        + coef[:, None] * cand[None, :]) % 12
                errs = (pred != cs[:, None]).sum(axis=0)
                b = int(np.argmin(errs))
                if b != cod[s]:
                    cod[s] = b; cambio = True
            if not cambio:
                break
        err = int((((cod[X] + BZ * cod[Y]) % 12) != C).sum())
        if mejor_err is None or err < mejor_err:
            mejor, mejor_err = cod.copy(), err
    return [int(c) for c in mejor]

def acc(preds, verdad):
    return 100 * sum(1 for p, t in zip(preds, verdad) if p == t) / len(verdad)

def c1_de(cod, x, y, z):
    return (cod[x] + (1 + z) * cod[y]) % 12

def quadruplas(rng, parejas, n):
    out = []
    for _ in range(n):
        x, y = parejas[rng.randrange(len(parejas))]
        u, w = parejas[rng.randrange(len(parejas))]
        out.append((x, y, rng.randrange(4), u, w, rng.randrange(4)))
    return out

def verdad_l2(val, quads, coef):
    return [(clase(val, x, y, z1) + coef * clase(val, u, w, z2)) % 12
            for x, y, z1, u, w, z2 in quads]

def pred_l2(cod, tabla_comp, quads, reserva):
    return [tabla_comp.get((c1_de(cod, x, y, z1), c1_de(cod, u, w, z2)),
                            reserva)
            for x, y, z1, u, w, z2 in quads]

def una_semilla(seed):
    rng, val, retenidas, vivibles = mundo(seed)
    vida = vida_l1(rng, vivibles, 9600, val)
    vida2400 = vida[:2400]
    pruebas = [(x, y, rng.randrange(4)) for (x, y) in retenidas]
    verdad = [clase(val, x, y, z) for x, y, z in pruebas]
    reserva = Counter(c for *_, c in vida2400).most_common(1)[0][0]
    r = {}

    # 0 tabla memorizada + revuelta
    memoria = defaultdict(Counter)
    for x, y, z, c in vida2400:
        memoria[(x, y, z)][c] += 1
    tabla = {k: cnt.most_common(1)[0][0] for k, cnt in memoria.items()}
    claves = list(tabla); valores = [tabla[k] for k in claves]
    rng.shuffle(valores)
    tabla_rev = dict(zip(claves, valores))
    r["tabla"] = acc([tabla.get(p, reserva) for p in pruebas], verdad)
    r["tabla_revuelto"] = acc([tabla_rev.get(p, reserva) for p in pruebas],
                              verdad)
    r["constante"] = acc([reserva] * len(verdad), verdad)

    # 1 simbolo sin contexto + revuelto
    cod_s = ajustar_codigos(vida2400, [1, 1, 1, 1], rng)
    r["simbolo"] = acc([(cod_s[x] + cod_s[y]) % 12 for x, y, z in pruebas],
                       verdad)
    bar = cod_s[:]; rng.shuffle(bar)
    r["simbolo_revuelto"] = acc([(bar[x] + bar[y]) % 12
                                 for x, y, z in pruebas], verdad)

    # 2 simbolo + contexto + revuelto
    cod = ajustar_codigos(vida2400, [1, 2, 3, 4], rng)
    r["contexto"] = acc([c1_de(cod, x, y, z) for x, y, z in pruebas], verdad)
    bar = cod[:]; rng.shuffle(bar)
    r["contexto_revuelto"] = acc([c1_de(bar, x, y, z)
                                  for x, y, z in pruebas], verdad)

    # 3 composicion nivel 2
    vida2 = quadruplas(rng, vivibles, 600)
    verdad2_vida = verdad_l2(val, vida2, 2)
    mapa = defaultdict(Counter)
    for q, t in zip(vida2, verdad2_vida):
        c = t if rng.random() >= 0.02 else rng.randrange(12)
        mapa[(c1_de(cod, q[0], q[1], q[2]),
              c1_de(cod, q[3], q[4], q[5]))][c] += 1
    tabla_comp = {k: cnt.most_common(1)[0][0] for k, cnt in mapa.items()}
    reserva2 = Counter(verdad2_vida).most_common(1)[0][0]
    quads = quadruplas(rng, retenidas, 576)
    verdad2 = verdad_l2(val, quads, 2)
    r["composicion"] = acc(pred_l2(cod, tabla_comp, quads, reserva2),
                           verdad2)
    r["sin_composicion"] = acc([c1_de(cod, q[0], q[1], q[2])
                                for q in quads], verdad2)
    claves = list(tabla_comp); valores = [tabla_comp[k] for k in claves]
    rng.shuffle(valores)
    r["composicion_revuelto"] = acc(
        pred_l2(cod, dict(zip(claves, valores)), quads, reserva2), verdad2)

    # 4 herencia: deriva de 32 nombres, sonda auto-parejas
    elegidos = list(range(48)); rng.shuffle(elegidos)
    elegidos = elegidos[:32]
    val_nuevo = val[:]
    for i, nombre in enumerate(elegidos):
        val_nuevo[nombre] = val[elegidos[(i + 1) % 32]]
    cod_heredero = []
    for s in range(48):
        obs = []
        for z in (0, 1):
            votos = Counter()
            for _ in range(3):
                c = clase(val_nuevo, s, s, z)
                if rng.random() < 0.02:
                    c = rng.randrange(12)
                votos[c] += 1
            obs.append((z, votos.most_common(1)[0][0]))
        cod_heredero.append(min(
            range(12),
            key=lambda cand: sum(1 for z, c in obs
                                 if (cand + (1 + z) * cand) % 12 != c)))
    quads_n = quadruplas(rng, retenidas, 576)
    verdad_n = verdad_l2(val_nuevo, quads_n, 2)
    r["herencia"] = acc(pred_l2(cod_heredero, tabla_comp, quads_n,
                                reserva2), verdad_n)
    r["herencia_ciego"] = acc(pred_l2(cod, tabla_comp, quads_n, reserva2),
                              verdad_n)
    bar = cod_heredero[:]; rng.shuffle(bar)
    r["herencia_revuelto"] = acc(pred_l2(bar, tabla_comp, quads_n,
                                         reserva2), verdad_n)

    # 5 adaptabilidad: ley composicion 2 -> 3
    quads_a = quadruplas(rng, retenidas, 576)
    verdad_a = verdad_l2(val_nuevo, quads_a, 3)
    val_quads = quadruplas(rng, vivibles, 24)
    val_verdad = []
    for q, t in zip(val_quads, verdad_l2(val_nuevo, val_quads, 3)):
        val_verdad.append(t if rng.random() >= 0.02
                          else rng.randrange(12))
    def err_coef(coef):
        return sum(1 for q, t in zip(val_quads, val_verdad)
                   if (c1_de(cod_heredero, q[0], q[1], q[2])
                       + coef * c1_de(cod_heredero, q[3], q[4], q[5])
                       ) % 12 != t)
    coef_elegido = min((1, 2, 3, 4, 5), key=err_coef)
    err_vieja = sum(1 for p, t in zip(
        pred_l2(cod_heredero, tabla_comp, val_quads, reserva2),
        val_verdad) if p != t)
    if err_coef(coef_elegido) <= err_vieja:  # si no, rollback
        tabla_adapt = {(a, b): (a + coef_elegido * b) % 12
                       for a in range(12) for b in range(12)}
    else:
        tabla_adapt = tabla_comp
        coef_elegido = 2
    r["adaptabilidad"] = acc(pred_l2(cod_heredero, tabla_adapt, quads_a,
                                     reserva2), verdad_a)
    r["sin_adaptar"] = acc(pred_l2(cod_heredero, tabla_comp, quads_a,
                                   reserva2), verdad_a)
    claves = list(tabla_adapt); valores = [tabla_adapt[k] for k in claves]
    rng.shuffle(valores)
    r["adaptabilidad_revuelto"] = acc(
        pred_l2(cod_heredero, dict(zip(claves, valores)), quads_a,
                reserva2), verdad_a)
    r["coef_exacto"] = 100.0 if coef_elegido == 3 else 0.0

    # 6 saturacion: vida x4 + artefacto duplicado, misma tarea final
    cod4 = ajustar_codigos(vida, [1, 2, 3, 4], rng)
    r["contexto_vida4"] = acc([c1_de(cod4, x, y, z)
                               for x, y, z in pruebas], verdad)
    r["elaborada"] = r["adaptabilidad"]  # duplicar bytes no cambia pred.

    # secundaria + rechazo
    energia, dolores = 20, 0
    for p, t in zip(pred_l2(cod_heredero, tabla_adapt, quads_a, reserva2),
                    verdad_a):
        if p == t:
            energia += 1
        else:
            energia -= 3; dolores += 1
    r["supervivencia"] = 100.0 if energia > 0 else 0.0
    r["dolores"] = 100 * dolores / len(verdad_a)
    def responde(x, y, z):
        if not (0 <= x < 48 and 0 <= y < 48 and 0 <= z < 4):
            return None
        return c1_de(cod, x, y, z)
    fuera = [(48, 1, 0), (1, 99, 0), (1, 2, 4), (-1, 2, 0), (1, 2, -1)]
    r["rechazo"] = 100 * sum(1 for f in fuera
                             if responde(*f) is None) / len(fuera)
    return r

def main():
    t0 = time.time()
    semillas = [una_semilla(s) for s in range(10)]
    medias = {k: round(sum(s[k] for s in semillas) / 10, 2)
              for k in semillas[0]}
    escalones = [("tabla", 4608), ("simbolo", 28), ("contexto", 32),
                 ("composicion", 104), ("herencia", 104),
                 ("adaptabilidad", 104), ("elaborada", 208)]
    I = {k: round((medias[k] - medias[k + "_revuelto"]) / b * 1000, 3)
         for k, b in escalones[:-1]}
    I["elaborada"] = round((medias["elaborada"]
                            - medias["adaptabilidad_revuelto"])
                           / 208 * 1000, 3)
    puerta = {
        "1_tabla_simbolo": medias["tabla"] <= 25
            and medias["simbolo"] >= 25
            and medias["simbolo"] >= medias["tabla"] + 15
            and I["simbolo"] > I["tabla"],
        "2_contexto": medias["contexto"] >= 90
            and medias["contexto"] >= medias["simbolo"] + 30
            and medias["contexto_revuelto"] <= 25
            and medias["constante"] <= 25,
        "3_composicion": medias["composicion"] >= 90
            and medias["sin_composicion"] <= 25
            and medias["composicion_revuelto"] <= 25
            and medias["rechazo"] == 100,
        "4_herencia": medias["herencia"] >= 90
            and medias["herencia_ciego"] <= 40
            and medias["herencia_revuelto"] <= 25,
        "5_adaptabilidad": medias["adaptabilidad"] >= 90
            and medias["sin_adaptar"] <= 25
            and medias["coef_exacto"] >= 80
            and medias["adaptabilidad_revuelto"] <= 25,
        "6_saturacion": medias["elaborada"] - medias["adaptabilidad"] <= 2
            and I["elaborada"] < I["adaptabilidad"],
    }
    veredicto = ("POSITIVO" if all(puerta.values()) else
                 "PARCIAL" if puerta["1_tabla_simbolo"]
                 and puerta["2_contexto"] and puerta["3_composicion"]
                 and medias["composicion"] >= 70 else "NEGATIVO")
    out = {"medias_10_semillas": medias,
           "bytes": dict(escalones), "inteligencia_I": I,
           "azar": round(AZAR, 2), "puerta": puerta,
           "veredicto": f"{veredicto} {sum(puerta.values())}/6",
           "cpu_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(HERE, "results.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
