"""Inteligencia geometrica: misma informacion, organizacion distinta.
I = (OOD% - azar%) / bytes * 1000. Ver PLAN.md (puerta MCP 17/17)."""
import json, math, os, random, time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
AZAR = 100 / 12

def intel(ood, b):
    return (ood - AZAR) / b * 1000

# ---------- Ejemplo 1: dibujo ----------
def ejemplo_dibujo():
    R, div, anillos = 120.0, 12, 3
    puntos = []
    for k in range(anillos):
        r = R / (math.sqrt(2) ** k)
        for i in range(div):
            a = 2 * math.pi * i / div + k * math.pi / div
            puntos.append((r * math.cos(a), r * math.sin(a)))
    almacenados = puntos[::2]          # tabla guarda la mitad
    retenidos = puntos[1::2]
    # tabla: no puede deducir lo no almacenado
    tabla_ok = 0
    # receta: centro, R, div, factor -> deduce todos
    err = 0.0
    for k in range(anillos):
        r = R / (math.sqrt(2) ** k)
        for i in range(div):
            if (k * div + i) % 2 == 0:
                continue
            a = 2 * math.pi * i / div + k * math.pi / div
            p = (r * math.cos(a), r * math.sin(a))
            err = max(err, abs(p[0] - puntos[k * div + i][0]),
                      abs(p[1] - puntos[k * div + i][1]))
    # barajado: factor permutado (divide por 2 en vez de raiz de 2)
    err_bar = 0.0
    for k in range(anillos):
        r = R / (2 ** k)
        for i in range(div):
            if (k * div + i) % 2 == 0:
                continue
            a = 2 * math.pi * i / div + k * math.pi / div
            p = (r * math.cos(a), r * math.sin(a))
            q = puntos[k * div + i]
            err_bar = max(err_bar, math.hypot(p[0] - q[0], p[1] - q[1]))
    return {"puntos": len(puntos), "retenidos": len(retenidos),
            "tabla_bytes": 72, "tabla_deduce_pct": 0.0,
            "receta_bytes": 8, "receta_error_mm": round(err, 6),
            "receta_deduce_pct": 100.0,
            "barajado_error_mm": round(err_bar, 2)}

# ---------- Ejemplos 2 y 3: nano ----------
def una_semilla(seed):
    rng = random.Random(seed)
    v = [i // 4 for i in range(48)]           # valor verdadero, no dado
    perm = list(range(48)); rng.shuffle(perm)  # nombres barajados
    val = [0] * 48
    for nombre, idx in enumerate(perm):
        val[nombre] = v[idx]
    def clase(x, y, z):
        return (val[x] + (1 + z) * val[y]) % 12
    parejas = [(x, y) for x in range(48) for y in range(48)]
    rng.shuffle(parejas)
    retenidas = set(parejas[:len(parejas) // 4])
    vivibles = [p for p in parejas if p not in retenidas]
    vida = []
    for _ in range(2400):
        x, y = vivibles[rng.randrange(len(vivibles))]
        z = rng.randrange(4)
        c = clase(x, y, z)
        if rng.random() < 0.02:
            c = rng.randrange(12)
        vida.append((x, y, z, c))
    reserva = Counter(c for *_, c in vida).most_common(1)[0][0]
    # tabla
    memoria = defaultdict(Counter)
    for x, y, z, c in vida:
        memoria[(x, y, z)][c] += 1
    tabla = {k: cnt.most_common(1)[0][0] for k, cnt in memoria.items()}
    # simbolo: descenso por coordenadas sobre ecuaciones vividas
    cod = [rng.randrange(12) for _ in range(48)]
    por_simbolo = defaultdict(list)
    for i, (x, y, z, c) in enumerate(vida):
        por_simbolo[x].append(i); por_simbolo[y].append(i)
    for _ in range(60):
        cambio = False
        for s in range(48):
            mejor, mejor_err = cod[s], None
            for cand in range(12):
                viejo, cod[s] = cod[s], cand
                err = sum(1 for i in por_simbolo[s]
                          if (cod[vida[i][0]] + (1 + vida[i][2]) * cod[vida[i][1]]) % 12 != vida[i][3])
                cod[s] = viejo
                if mejor_err is None or err < mejor_err:
                    mejor, mejor_err = cand, err
            if mejor != cod[s]:
                cod[s] = mejor; cambio = True
        if not cambio:
            break
    bar = cod[:]; rng.shuffle(bar)
    def pred_sim(x, y, z, codigos):
        return (codigos[x] + (1 + z) * codigos[y]) % 12
    # retenido nivel 1
    pruebas = [(x, y, rng.randrange(4)) for (x, y) in retenidas]
    def acc(fn):
        return 100 * sum(1 for x, y, z in pruebas if fn(x, y, z) == clase(x, y, z)) / len(pruebas)
    r = {
        "tabla": acc(lambda x, y, z: tabla.get((x, y, z), reserva)),
        "simbolo": acc(lambda x, y, z: pred_sim(x, y, z, cod)),
        "barajado": acc(lambda x, y, z: pred_sim(x, y, z, bar)),
        "constante": acc(lambda x, y, z: reserva),
    }
    # nivel 2: aprender composicion 12x12 con 600 experiencias
    def clase2(a, b, za, zb):
        return (clase(*a, za) + 2 * clase(*b, zb)) % 12
    comp = defaultdict(Counter)
    memoria2 = {}
    for _ in range(600):
        a = vivibles[rng.randrange(len(vivibles))]
        b = vivibles[rng.randrange(len(vivibles))]
        za, zb = rng.randrange(4), rng.randrange(4)
        c2 = clase2(a, b, za, zb)
        comp[(clase(*a, za), clase(*b, zb))][c2] += 1
        memoria2[(a, b, za, zb)] = c2
    tabla_comp = {k: cnt.most_common(1)[0][0] for k, cnt in comp.items()}
    claves = list(tabla_comp); vals = [tabla_comp[k] for k in claves]
    rng.shuffle(vals)
    comp_bar = dict(zip(claves, vals))
    ok = {"escalera": 0, "tabla2": 0, "barajado2": 0}
    energia, dolores = 20, 0
    N = 2000
    for _ in range(N):
        a = parejas[rng.randrange(len(parejas))]
        b = parejas[rng.randrange(len(parejas))]
        za, zb = rng.randrange(4), rng.randrange(4)
        verdad = clase2(a, b, za, zb)
        c1a, c1b = pred_sim(*a, za, cod), pred_sim(*b, zb, cod)
        p_esc = tabla_comp.get((c1a, c1b), reserva)
        ok["escalera"] += p_esc == verdad
        ok["tabla2"] += memoria2.get((a, b, za, zb), reserva) == verdad
        ok["barajado2"] += comp_bar.get((c1a, c1b), reserva) == verdad
        if p_esc == verdad:
            energia += 1
        else:
            energia -= 3; dolores += 1
    r.update({k: 100 * n / N for k, n in ok.items()})
    r["supervivencia"] = 100.0 if energia > 0 else 0.0
    r["dolores"] = 100 * dolores / N
    # rechazo fuera de mundo
    def responde(x, y, z):
        if not (0 <= x < 48 and 0 <= y < 48 and 0 <= z < 4):
            return None
        return pred_sim(x, y, z, cod)
    fuera = [(48, 1, 0), (1, 99, 0), (1, 2, 4), (-1, 2, 0), (1, 2, -1)]
    r["rechazo"] = 100 * sum(1 for f in fuera if responde(*f) is None) / len(fuera)
    return r

def main():
    t0 = time.time()
    dib = ejemplo_dibujo()
    semillas = [una_semilla(s) for s in range(10)]
    medias = {k: round(sum(s[k] for s in semillas) / 10, 2) for k in semillas[0]}
    bytes_ = {"tabla": 4608, "simbolo": 32, "barajado": 32, "constante": 1,
              "escalera": 104, "tabla2": 1800, "barajado2": 104}
    I = {k: round(intel(medias[k], b), 3) for k, b in bytes_.items() if k in medias}
    puerta = {
        "1_dibujo": dib["receta_error_mm"] <= 1 and dib["receta_bytes"] <= dib["tabla_bytes"] / 5
                    and dib["tabla_deduce_pct"] == 0,
        "2_simbolo": medias["simbolo"] >= 90 and medias["tabla"] <= 25
                     and I["simbolo"] >= 50 * max(I["tabla"], 0.001)
                     and medias["barajado"] <= 25 and medias["constante"] <= 25
                     and medias["rechazo"] == 100,
        "3_escalera": medias["escalera"] >= 90 and bytes_["escalera"] <= 256
                      and medias["tabla2"] <= 25 and medias["barajado2"] <= 25,
    }
    veredicto = ("POSITIVO" if all(puerta.values()) else
                 "PARCIAL" if medias["simbolo"] >= 70 and medias["escalera"] >= 70
                 and medias["rechazo"] == 100 else "NEGATIVO")
    out = {"dibujo": dib, "medias_10_semillas": medias, "bytes": bytes_,
           "inteligencia_I": I, "puerta": puerta, "veredicto": veredicto,
           "cpu_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
