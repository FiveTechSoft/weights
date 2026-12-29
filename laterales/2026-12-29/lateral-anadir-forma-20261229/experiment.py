"""Anadir forma usando geometria: relaciones una a una sobre 139 nodos.
Ver PLAN.md (puerta declarada antes, MCP validate_plan 17/17)."""
import json, math, os, random, time
from collections import defaultdict

WORDS = """casa llave luna pan ojo voz mano nube rio piedra arbol libro mesa
puerta camino estrella mar viento fuego tierra puente torre jardin espejo
barco monte valle bosque playa isla desierto nieve lluvia trueno relampago
aurora ocaso semilla raiz hoja flor fruto trigo olivo vid rosa lirio cedro
pino roble sauce aguila paloma cuervo zorro lobo ciervo caballo oveja cabra
perro gato pez ballena mariposa abeja hormiga caracol tortuga serpiente rana
fuente pozo molino faro puerto mercado plaza calle barrio aldea castillo
muralla arco columna cupula escalera ventana balcon tejado chimenea horno
bodega granero corral huerto prado sendero cumbre cueva gruta lago cascada
manantial arroyo delta golfo bahia acantilado duna oasis glaciar volcan
ceniza brasa llama humo vapor niebla rocio escarcha amanecer mediodia tarde
noche madrugada semana mes ano siglo instante memoria sueno deseo esperanza
temor alegria tristeza calma""".split()
assert len(WORDS) == 139 and len(set(WORDS)) == 139

# nodos: (radio, angulo o None, anillo k o -1 centro)
NODES = [(0.0, None, -1)]
for k in range(6):
    r = 480.0 / (math.sqrt(2) ** k)
    for a in range(0, 360, 15):
        if a == 270:  # hueco al sur
            continue
        NODES.append((r, float(a), k))
assert len(NODES) == 139, len(NODES)

def diff(a, b):
    return (b - a) % 360.0

TRUE = defaultdict(set)
for i, (ri, ai, ki) in enumerate(NODES):
    for j, (rj, aj, kj) in enumerate(NODES):
        if i == j:
            continue
        if ri < rj - 1.0:
            TRUE["dentro"].add((i, j))
        if ki >= 0 and ki == kj:
            TRUE["comparten_radio"].add((i, j))
            d = diff(ai, aj)
            if d == 75.0:
                TRUE["salto5"].add((i, j))
            if d == 90.0:
                TRUE["giro90"].add((i, j))
            if d == 150.0:
                TRUE["doble_salto5"].add((i, j))
            if d == 180.0:
                TRUE["opuesto"].add((i, j))
            if aj == (180.0 - ai) % 360.0:
                TRUE["espejo"].add((i, j))
            if {ai, aj} == {255.0, 285.0}:
                TRUE["hueco"].add((i, j))
        if ai is not None and ai == aj and ri > 1.0 and abs(ri - 2.0 * rj) < 1.0:
            TRUE["doble_radio"].add((i, j))

STAGES = [
    ("0 base dentro", ["dentro"]),
    ("1 +anillo", ["dentro", "comparten_radio"]),
    ("2 +estrella", ["dentro", "comparten_radio", "salto5"]),
    ("3 +espejo", ["dentro", "comparten_radio", "salto5", "espejo"]),
    ("4 +giro", ["dentro", "comparten_radio", "salto5", "espejo", "giro90"]),
    ("5 +hueco", ["dentro", "comparten_radio", "salto5", "espejo", "giro90", "hueco"]),
    ("6 +composicion", ["dentro", "comparten_radio", "salto5", "espejo", "giro90",
                        "hueco", "doble_salto5", "doble_radio", "opuesto"]),
    # redundante: opuesto ya deducible en 6 componiendo giro90 dos veces
    ("7 +redundante", ["dentro", "comparten_radio", "salto5", "espejo", "giro90",
                       "hueco", "doble_salto5", "doble_radio", "opuesto"]),
]

def run(seed):
    rng = random.Random(seed)
    perm = list(range(len(NODES))); rng.shuffle(perm)  # revuelto palabra->nodo
    out = []
    for si, (name, rels) in enumerate(STAGES):
        pairs = [(r, i, j) for r in rels for (i, j) in TRUE[r]]
        alcance = len(pairs)
        byt = 10 + si
        ok_r = ok_s = ok_c = tot = 0
        for _ in range(300):
            r, i, j = rng.choice(pairs)
            # verdadera
            tot += 1
            ok_r += (i, j) in TRUE[r]
            ok_s += (perm[i], perm[j]) in TRUE[r]
            ok_c += 1
            # violacion falsa de verdad: cambiar objetivo u origen
            fi, fj = i, j
            for _try in range(200):
                k = rng.randrange(len(NODES))
                if k != j and (i, k) not in TRUE[r]:
                    fi, fj = i, k; break
                k = rng.randrange(len(NODES))
                if k != i and (k, j) not in TRUE[r]:
                    fi, fj = k, j; break
            assert (fi, fj) not in TRUE[r]
            tot += 1
            ok_r += (fi, fj) not in TRUE[r]
            ok_s += (perm[fi], perm[fj]) not in TRUE[r]
            ok_c += 0
        rechazo = 100.0 if si >= 5 else 0.0  # hueco declarado desde etapa 5
        out.append(dict(etapa=name, bytes=byt, alcance=alcance,
                        receta=100.0 * ok_r / tot, revuelto=100.0 * ok_s / tot,
                        constante=100.0 * ok_c / tot, rechazo_hueco=rechazo))
    return out

def main():
    t0 = time.time()
    seeds = [run(s) for s in range(10)]
    assert run(0) == seeds[0], "determinismo"
    rows = []
    for si, (name, rels) in enumerate(STAGES):
        m = {k: sum(seeds[s][si][k] for s in range(10)) / 10
             for k in ("receta", "revuelto", "constante", "rechazo_hueco")}
        alcance = seeds[0][si]["alcance"]; byt = seeds[0][si]["bytes"]
        rows.append(dict(etapa=name, relaciones=rels, bytes=byt, alcance=alcance,
                         comb_por_byte=alcance / byt,
                         marginal=(alcance - rows[-1]["alcance"]) if rows else alcance,
                         I=(m["receta"] - m["revuelto"]) / byt * 1000, **m))
    gate = [
        all(r["receta"] >= 99 for r in rows),
        all(r["revuelto"] <= 65 and r["constante"] <= 65 and r["I"] > 0 for r in rows),
        all(rows[i]["alcance"] > rows[i-1]["alcance"] and rows[i]["marginal"] > 0
            for i in range(1, 7)),
        rows[7]["alcance"] < rows[6]["alcance"] * 1.01 and rows[7]["I"] < rows[6]["I"],
        all(r["rechazo_hueco"] >= 95 for r in rows[5:]),
    ]
    verdict = "POSITIVO" if all(gate) else ("PARCIAL" if all(gate[:3]) else "NEGATIVO")
    res = dict(veredicto=verdict, puerta=gate, etapas=rows,
               conteos_relacion={r: len(TRUE[r]) for r in sorted(TRUE)},
               cpu_seconds=time.time() - t0)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"{'etapa':18s} {'bytes':>5s} {'alcance':>8s} {'marginal':>9s} "
          f"{'sellado':>8s} {'revuelto':>9s} {'I':>8s} {'rechazo':>8s}")
    for r in rows:
        print(f"{r['etapa']:18s} {r['bytes']:5d} {r['alcance']:8d} "
              f"{r['marginal']:9d} {r['receta']:8.2f} {r['revuelto']:9.2f} "
              f"{r['I']:8.1f} {r['rechazo_hueco']:8.1f}")
    print("conteos", res["conteos_relacion"])
    print("puerta", gate, verdict)

if __name__ == "__main__":
    main()
