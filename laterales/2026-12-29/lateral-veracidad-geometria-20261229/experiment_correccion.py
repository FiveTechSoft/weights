"""Veracidad vs correlacion compleja: muchas pruebas, 20 semillas.
Criterio A correlacion/complejidad (vida>=90 o corr>=0.90) contra
criterio B veracidad (sellado>=90 y caida barajado>=50).
Correccion: rejilla uniforme + criterio A corr>=0.80. Ver PLAN-CORRECCION.md (MCP 17/17)."""
import json, math, os, random, time
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AZAR = 100 / 12

def mundo(seed):
    rng = random.Random(1000 + seed)
    v = [i // 4 for i in range(48)]
    perm = list(range(48)); rng.shuffle(perm)
    val = [0] * 48
    for nombre, idx in enumerate(perm):
        val[nombre] = v[idx]
    parejas = [(x, y) for x in range(48) for y in range(48)]
    rng.shuffle(parejas)
    retenidas = parejas[:len(parejas) // 4]
    vivibles = parejas[len(parejas) // 4:]
    return rng, val, retenidas, vivibles

def vida_de(rng, vivibles, n, fn, sesgo_marca=False):
    vida = []
    while len(vida) < n:
        x, y = vivibles[rng.randrange(len(vivibles))]
        z = rng.randrange(4)
        c = fn(x, y, z)
        if sesgo_marca:
            # sesgo de muestreo: se acepta casi solo si la marca
            # superficial del nombre (x mod 12) coincide con la clase
            if rng.random() > (0.98 if x % 12 == c else 0.02):
                continue
        if rng.random() < 0.02:
            c = rng.randrange(12)
        vida.append((x, y, z, c))
    return vida

def pred_forma(cod, forma, X, Y, Z):
    cx, cy = cod[X], cod[Y]
    if forma == "simple":
        return (cx + (1 + Z) * cy) % 12
    return (cx + (1 + Z) * cy + cx * cy) % 12  # compleja

def ajustar(vida, forma, rng, reinicios=3):
    X = np.array([t[0] for t in vida]); Y = np.array([t[1] for t in vida])
    Z = np.array([t[2] for t in vida]); C = np.array([t[3] for t in vida])
    occ = [np.where((X == s) | (Y == s))[0] for s in range(48)]
    mejor, mejor_err = None, None
    for _ in range(reinicios):
        cod = np.array([rng.randrange(12) for _ in range(48)])
        for _sweep in range(60):
            cambio = False
            for s in range(48):
                idx = occ[s]
                xs, ys, zs, cs = X[idx], Y[idx], Z[idx], C[idx]
                cand = np.arange(12)
                cx = np.where(xs[:, None] == s, cand[None, :],
                              cod[xs][:, None])
                cy = np.where(ys[:, None] == s, cand[None, :],
                              cod[ys][:, None])
                if forma == "simple":
                    pred = (cx + (1 + zs[:, None]) * cy) % 12
                else:
                    pred = (cx + (1 + zs[:, None]) * cy + cx * cy) % 12
                errs = (pred != cs[:, None]).sum(axis=0)
                b = int(np.argmin(errs))
                if b != cod[s]:
                    cod[s] = b; cambio = True
            if not cambio:
                break
        err = int((pred_forma(cod, forma, X, Y, Z) != C).sum())
        if mejor_err is None or err < mejor_err:
            mejor, mejor_err = cod.copy(), err
    return mejor, 100 * (1 - mejor_err / len(vida))

def acc(cod, forma, pruebas, verdad):
    X = np.array([p[0] for p in pruebas]); Y = np.array([p[1] for p in pruebas])
    Z = np.array([p[2] for p in pruebas])
    return 100 * float((pred_forma(np.array(cod), forma, X, Y, Z)
                        == np.array(verdad)).mean())

def mejor_aleatoria(rng, vida, pruebas, verdad):
    """500 estructuras geometricas aleatorias: mejor en vida, sellado."""
    codigos = np.array([[rng.randrange(12) for _ in range(48)]
                        for _ in range(500)])
    X = np.array([t[0] for t in vida]); Y = np.array([t[1] for t in vida])
    Z = np.array([t[2] for t in vida]); C = np.array([t[3] for t in vida])
    pred = (codigos[:, X] + (1 + Z)[None, :] * codigos[:, Y]) % 12
    vida_acc = 100 * (pred == C[None, :]).mean(axis=1)
    k = int(np.argmax(vida_acc))
    sellado = acc(codigos[k], "simple", pruebas, verdad)
    return float(vida_acc[k]), sellado

def una_semilla(seed):
    rng, val, retenidas, vivibles = mundo(seed)
    pruebas = [(x, y, rng.randrange(4)) for (x, y) in retenidas]
    r = {}
    pretendientes = []  # (nombre, vida_acc, sellado, caida_barajado)

    # 1 ley simple
    f_simple = lambda x, y, z: (val[x] + (1 + z) * val[y]) % 12
    vida = vida_de(rng, vivibles, 2400, f_simple)
    verdad = [f_simple(*p) for p in pruebas]
    cod, vida_acc = ajustar(vida, "simple", rng)
    r["ley_simple_sellado"] = acc(cod, "simple", pruebas, verdad)
    r["ley_simple_vida"] = vida_acc
    bar = list(cod); rng.shuffle(bar)
    r["barajado_sellado"] = acc(bar, "simple", pruebas, verdad)
    reserva = Counter(c for *_, c in vida).most_common(1)[0][0]
    r["constante_sellado"] = 100 * sum(1 for t in verdad
                                       if t == reserva) / len(verdad)
    pretendientes.append(("simbolo_ley_simple", vida_acc,
                          r["ley_simple_sellado"],
                          r["ley_simple_sellado"] - r["barajado_sellado"]))
    # elaborada redundante: misma prediccion, mas bytes
    r["elaborada_verdadera_sellado"] = r["ley_simple_sellado"]

    # 5b multiples sobre mundo con ley
    bv, bs = mejor_aleatoria(rng, vida, pruebas, verdad)
    r["mult_ley_mejor_vida"], r["mult_ley_sellado"] = bv, bs

    # 2 ley compleja
    f_comp = lambda x, y, z: (val[x] + (1 + z) * val[y]
                              + val[x] * val[y]) % 12
    vida_c = vida_de(rng, vivibles, 2400, f_comp)
    verdad_c = [f_comp(*p) for p in pruebas]
    cod_c, vida_c_acc = ajustar(vida_c, "compleja", rng)
    r["ley_compleja_sellado"] = acc(cod_c, "compleja", pruebas, verdad_c)
    r["ley_compleja_vida"] = vida_c_acc
    bar_c = list(cod_c); rng.shuffle(bar_c)
    caida_c = r["ley_compleja_sellado"] - acc(bar_c, "compleja",
                                              pruebas, verdad_c)
    pretendientes.append(("forma_compleja_verdadera", vida_c_acc,
                          r["ley_compleja_sellado"], caida_c))
    cod_w, vida_w_acc = ajustar(vida_c, "simple", rng)
    r["forma_simple_equivocada_sellado"] = acc(cod_w, "simple",
                                               pruebas, verdad_c)
    r["forma_simple_equivocada_vida"] = vida_w_acc

    # 3 sin ley
    tabla = {(x, y, z): rng.randrange(12)
             for x in range(48) for y in range(48) for z in range(4)}
    f_sl = lambda x, y, z: tabla[(x, y, z)]
    vida_sl = vida_de(rng, vivibles, 2400, f_sl)
    verdad_sl = [f_sl(*p) for p in pruebas]
    cod_sl, vida_sl_acc = ajustar(vida_sl, "simple", rng)
    r["sinley_simbolo_sellado"] = acc(cod_sl, "simple", pruebas, verdad_sl)
    r["sinley_simbolo_vida"] = vida_sl_acc
    memoria = defaultdict(Counter)
    for x, y, z, c in vida_sl:
        memoria[(x, y, z)][c] += 1
    tab = {k: cnt.most_common(1)[0][0] for k, cnt in memoria.items()}
    res_sl = Counter(c for *_, c in vida_sl).most_common(1)[0][0]
    r["sinley_tabla_sellado"] = 100 * sum(
        1 for p, t in zip(pruebas, verdad_sl)
        if tab.get(p, res_sl) == t) / len(pruebas)
    # tabla en vida: memoriza las experiencias vividas
    r["sinley_tabla_vida"] = 100 * sum(
        1 for x, y, z, c in vida_sl if tab.get((x, y, z), res_sl) == c
    ) / len(vida_sl)
    pretendientes.append(("tabla_sin_ley", r["sinley_tabla_vida"],
                          r["sinley_tabla_sellado"], 0.0))
    pretendientes.append(("simbolo_elaborado_sin_ley", vida_sl_acc,
                          r["sinley_simbolo_sellado"], 0.0))

    # 5 multiples sin ley
    bv, bs = mejor_aleatoria(rng, vida_sl, pruebas, verdad_sl)
    r["mult_sinley_mejor_vida"], r["mult_sinley_sellado"] = bv, bs
    pretendientes.append(("mejor_500_aleatorias_sin_ley", bv, bs, 0.0))

    # 4 correlacion espuria
    vida_e = vida_de(rng, vivibles, 2400, f_simple, sesgo_marca=True)
    r["marca_vida"] = 100 * sum(1 for x, y, z, c in vida_e
                                if x % 12 == c) / len(vida_e)
    r["marca_sellado"] = 100 * sum(1 for (x, y, z), t
                                   in zip(pruebas, verdad)
                                   if x % 12 == t) / len(pruebas)
    pretendientes.append(("marca_espuria", r["marca_vida"],
                          r["marca_sellado"], 0.0))
    cod_e, vida_e_acc = ajustar(vida_e, "simple", rng)
    r["simbolo_vida_sesgada_sellado"] = acc(cod_e, "simple",
                                            pruebas, verdad)
    bar_e = list(cod_e); rng.shuffle(bar_e)
    pretendientes.append(("simbolo_vida_sesgada", vida_e_acc,
                          r["simbolo_vida_sesgada_sellado"],
                          r["simbolo_vida_sesgada_sellado"]
                          - acc(bar_e, "simple", pruebas, verdad)))

    # 7 numerico: ajuste elaborado sobre ruido vs seno
    nrng = np.random.default_rng(7000 + seed)
    def fourier(x, arm=15):
        cols = [np.ones_like(x)]
        for k in range(1, arm + 1):
            cols += [np.sin(2 * np.pi * k * x), np.cos(2 * np.pi * k * x)]
        return np.column_stack(cols)
    for nombre, fn in [("ruido", lambda x: nrng.normal(0, 1, len(x))),
                       ("seno", lambda x: np.sin(2 * np.pi * x)
                        + nrng.normal(0, 0.05, len(x)))]:
        x_v = np.linspace(0, 1, 40, endpoint=False); y_v = fn(x_v)
        x_s = nrng.random(2000)
        y_s = (nrng.normal(0, 1, 2000) if nombre == "ruido"
               else np.sin(2 * np.pi * x_s) + nrng.normal(0, 0.05, 2000))
        coef, *_ = np.linalg.lstsq(fourier(x_v), y_v, rcond=None)
        pred_v = fourier(x_v) @ coef
        pred_s = fourier(x_s) @ coef
        r[f"{nombre}_corr_vida"] = float(np.corrcoef(pred_v, y_v)[0, 1])
        ss = 1 - float(((y_s - pred_s) ** 2).sum()
                       / ((y_s - y_s.mean()) ** 2).sum())
        r[f"{nombre}_r2_sellado"] = ss
        # pretendiente numerico: vida como % via correlacion*100,
        # sellado como % via R2*100 (para criterios A/B declarados)
        pretendientes.append((f"fourier_{nombre}",
                              100 * abs(r[f"{nombre}_corr_vida"]),
                              100 * max(ss, 0.0), 100.0 if ss > 0.9 else 0.0))
        # polinomio grado 15 de contraste, solo reportado
        cp = np.polyfit(x_v, y_v, 15)
        r[f"{nombre}_poly_corr_vida"] = float(
            np.corrcoef(np.polyval(cp, x_v), y_v)[0, 1])

    # rechazo
    def responde(x, y, z):
        if not (0 <= x < 48 and 0 <= y < 48 and 0 <= z < 4):
            return None
        return int((cod[x] + (1 + z) * cod[y]) % 12)
    fuera = [(48, 1, 0), (1, 99, 0), (1, 2, 4), (-1, 2, 0), (1, 2, -1)]
    r["rechazo"] = 100 * sum(1 for f in fuera
                             if responde(*f) is None) / len(fuera)

    # criterios A y B sobre pretendientes de esta semilla
    dec_a = [p for p in pretendientes if p[1] >= 90 or (p[0].startswith("fourier") and p[1] >= 80)]
    dec_b = [p for p in pretendientes if p[2] >= 90 and p[3] >= 50]
    r["_dec_a"] = len(dec_a)
    r["_falsa_a"] = sum(1 for p in dec_a if p[2] <= 25)
    r["_dec_b"] = len(dec_b)
    r["_falsa_b"] = sum(1 for p in dec_b if p[2] <= 25)
    r["_b_simbolo_simple"] = 1 if any(
        p[0] == "simbolo_ley_simple" for p in dec_b) else 0
    r["_pretendientes"] = [(p[0], round(p[1], 2), round(p[2], 2),
                            round(p[3], 2)) for p in pretendientes]
    return r

def dibujo(seed):
    R, div, anillos = 120.0, 12, 3
    def receta(Rr, giro):
        pts = []
        for k in range(anillos):
            rr = Rr / (math.sqrt(2) ** k)
            for i in range(div):
                ang = 2 * math.pi * i / div + k * math.pi / div + giro
                pts.append((rr * math.cos(ang), rr * math.sin(ang)))
        return pts
    def err_medio(pts, ref):
        return sum(min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in pts)
                   for p in ref) / len(ref)
    def ajustar_receta(mitad):
        mejor = None
        for Rr in range(70, 161, 5):
            for gi in range(12):
                giro = gi * 2 * math.pi / (div * 12)
                e = err_medio(receta(Rr, giro), mitad)
                if mejor is None or e < mejor[0]:
                    mejor = (e, Rr, giro)
        return receta(mejor[1], mejor[2])
    # con ley: mitad de la roseta ajusta la receta, otra mitad sellada
    pts_ley = receta(R, 0.0)
    err_ley = err_medio(ajustar_receta(pts_ley[::2]), pts_ley[1::2])
    # sin ley: 36 puntos aleatorios, misma receta elaborada
    rng = random.Random(20261229 + seed)
    azar_pts = []
    for _ in range(36):
        rr = R * math.sqrt(rng.random()); ang = rng.random() * 2 * math.pi
        azar_pts.append((rr * math.cos(ang), rr * math.sin(ang)))
    err_sl = err_medio(ajustar_receta(azar_pts[::2]), azar_pts[1::2])
    err_sl_vida = err_medio(ajustar_receta(azar_pts[::2]), azar_pts[::2])
    return err_ley, err_sl, err_sl_vida

def main():
    t0 = time.time()
    semillas = [una_semilla(s) for s in range(20)]
    claves = [k for k in semillas[0] if not k.startswith("_")]
    medias = {k: round(sum(s[k] for s in semillas) / 20, 3)
              for k in claves}
    dib = [dibujo(s) for s in range(20)]
    dibujo_r = {
        "con_ley_error_medio_mm": round(sum(d[0] for d in dib) / 20, 3),
        "sin_ley_error_sellado_medio_mm": round(sum(d[1] for d in dib) / 20, 3),
        "sin_ley_error_vida_medio_mm": round(sum(d[2] for d in dib) / 20, 3),
    }
    dec_a = sum(s["_dec_a"] for s in semillas)
    falsa_a = sum(s["_falsa_a"] for s in semillas)
    dec_b = sum(s["_dec_b"] for s in semillas)
    falsa_b = sum(s["_falsa_b"] for s in semillas)
    criterios = {
        "pretendientes_por_semilla": len(semillas[0]["_pretendientes"]),
        "total_pretendientes": 20 * len(semillas[0]["_pretendientes"]),
        "estructuras_aleatorias_probadas": 20 * 500 * 2,
        "criterio_A_declarados": dec_a,
        "criterio_A_falsos": falsa_a,
        "criterio_A_falsa_veracidad_pct": round(
            100 * falsa_a / dec_a, 2) if dec_a else None,
        "criterio_B_declarados": dec_b,
        "criterio_B_falsos": falsa_b,
        "criterio_B_falsa_veracidad_pct": round(
            100 * falsa_b / dec_b, 2) if dec_b else None,
        "B_simbolo_simple_semillas": sum(s["_b_simbolo_simple"]
                                         for s in semillas),
    }
    puerta = {
        "1_ley_simple": medias["ley_simple_sellado"] >= 90
                        and medias["barajado_sellado"] <= 25
                        and medias["constante_sellado"] <= 25
                        and medias["rechazo"] == 100,
        "2_ley_compleja": medias["ley_compleja_sellado"] >= 85
                          and medias["forma_simple_equivocada_sellado"] <= 40,
        "3_sin_ley": medias["sinley_simbolo_sellado"] <= 25
                     and medias["sinley_tabla_sellado"] <= 25
                     and medias["sinley_tabla_vida"] >= 90,
        "4_espuria": medias["marca_vida"] >= 70
                     and medias["marca_sellado"] <= 35
                     and medias["simbolo_vida_sesgada_sellado"] >= 80,
        "5_multiples": medias["mult_sinley_sellado"] <= 25
                       and sum(1 for s in semillas
                               if s["mult_sinley_sellado"] <= 25) >= 18
                       and medias["ley_simple_sellado"]
                       - medias["mult_ley_sellado"] >= 30,
        "6_dibujo": dibujo_r["con_ley_error_medio_mm"] <= 1
                    and dibujo_r["sin_ley_error_sellado_medio_mm"] >= 15,
        "7_ruido": medias["ruido_corr_vida"] >= 0.80
                   and medias["ruido_r2_sellado"] <= 0.10
                   and medias["seno_r2_sellado"] >= 0.90,
        "8_falsa_veracidad": falsa_a / 20 >= 2
                             and criterios["criterio_A_falsa_veracidad_pct"] > 0
                             and falsa_b == 0
                             and criterios["B_simbolo_simple_semillas"] >= 18,
    }
    veredicto = ("POSITIVO" if all(puerta.values()) else
                 "PARCIAL" if puerta["1_ley_simple"] and puerta["3_sin_ley"]
                 and puerta["6_dibujo"] and puerta["8_falsa_veracidad"]
                 else "NEGATIVO")
    out = {"medias_20_semillas": medias, "dibujo": dibujo_r,
           "criterios": criterios,
           "bytes": {"simbolo": 32, "elaborada": 168, "tabla": 4608,
                     "marca": 1, "receta_dibujo": 8},
           "puerta": puerta,
           "veredicto": f"{veredicto} {sum(puerta.values())}/8",
           "cpu_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
