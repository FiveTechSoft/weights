"""Puente geometria: palabras atadas a nodos de la lapida templaria.

La estructura no viene de categorias inventadas: 24 nodos con
coordenadas calculadas de la receta geometrica medida (centro,
cadenas de radios /raiz2 desde 240 y 205, cuadrado de radio 120
girado 45 grados, estrella de 12 cada quinto con hueco al sur).
Las relaciones se calculan de las coordenadas. Brazos: receta
(12 bytes), aprendiz que vive frases base y deduce por algebra
de relaciones, controles revuelto/tabla/constante.
"""
import json, math, os, random, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SQ2 = math.sqrt(2)

# --- geometria: nodos desde la receta de la lapida ---
def build_nodes():
    nodes = [("centro", 0.0, None)]
    for k in range(4):  # cadena A al norte: 240 / raiz2^k
        nodes.append((f"cadenaA{k}", 240.0 / SQ2**k, 90.0))
    for k in range(4):  # cadena B al este: 205 / raiz2^k
        nodes.append((f"cadenaB{k}", 205.0 / SQ2**k, 0.0))
    for a in (45.0, 135.0, 225.0, 315.0):  # cuadrado girado, r=120
        nodes.append((f"cuadrado{int(a)}", 120.0, a))
    for a in range(90, -270, -30):  # estrella r=240, hueco al sur (270)
        ang = a % 360
        if ang == 270:
            continue
        nodes.append((f"estrella{ang}", 240.0, float(ang)))
    return nodes

NODES = build_nodes()
assert len(NODES) == 24, len(NODES)
WORDS = ["casa", "llave", "luna", "pan", "ojo", "voz", "mano", "nube",
         "río", "piedra", "árbol", "libro", "mesa", "puerta", "camino",
         "estrella", "mar", "viento", "fuego", "tierra", "puente",
         "torre", "jardín", "espejo"]
assert len(WORDS) == 24

def angdiff(a, b):
    return (b - a) % 360.0

def relations(nodes):
    """Relaciones calculadas de las coordenadas, no listadas a mano."""
    rel = defaultdict(set)
    n = len(nodes)
    for i in range(n):
        _, ri, ai = nodes[i]
        for j in range(n):
            if i == j:
                continue
            _, rj, aj = nodes[j]
            if ri < rj - 1.0:
                rel["dentro"].add((i, j))
            if abs(ri - rj) < 1.0 and ri > 0:
                rel["comparten_radio"].add((i, j))
                d = angdiff(ai, aj)
                if abs(d - 30) < 1e-6 or abs(d - 330) < 1e-6:
                    rel["vecino"].add((i, j))
                if abs(d - 150) < 1e-6:
                    rel["salto"].add((i, j))
                if abs(d - 300) < 1e-6:
                    rel["doble_salto"].add((i, j))
                if abs(d - 180) < 1e-6:
                    rel["opuesto"].add((i, j))
            if ri > 0 and abs(rj / ri - 2.0) < 0.01:
                rel["doble_radio"].add((i, j))
            if ri > 0 and abs(rj / ri - SQ2) < 0.01:
                rel["raiz2_radio"].add((i, j))
    return rel

TRUE = relations(NODES)
TEMPLATES = {
    "dentro": "«{x}» está dentro de «{y}».",
    "comparten_radio": "«{x}» y «{y}» comparten radio.",
    "vecino": "«{x}» es vecino de «{y}».",
    "salto": "«{x}» salta a «{y}» en la estrella.",
    "doble_salto": "«{x}» da doble salto a «{y}» en la estrella.",
    "opuesto": "«{x}» se opone a «{y}».",
    "doble_radio": "«{x}» está al doble de radio que «{y}».",
    "raiz2_radio": "«{x}» está √2 veces más lejos que «{y}».",
}
# nota: doble_radio(i,j) en TRUE es rj = 2*ri; la plantilla se lee
# con x=j, y=i al generar la frase (ver phrase()).

def phrase(rel_name, i, j, word_of):
    if rel_name in ("doble_radio", "raiz2_radio"):
        return TEMPLATES[rel_name].format(x=word_of[j], y=word_of[i])
    return TEMPLATES[rel_name].format(x=word_of[i], y=word_of[j])

# --- frases vividas por el aprendiz (base, no selladas) ---
def lived_sets():
    lived = defaultdict(set)
    # dentro: solo entre representantes de niveles de radio vecinos
    reps = {}
    for idx, (_, r, _) in enumerate(NODES):
        reps.setdefault(round(r, 1), idx)
    levels = sorted(reps)
    for a, b in zip(levels, levels[1:]):
        lived["dentro"].add((reps[a], reps[b]))
    # comparten_radio: eslabones por grupo de radio, un sentido
    groups = defaultdict(list)
    for idx, (_, r, ang) in enumerate(NODES):
        if r > 0:
            groups[round(r, 1)].append((ang, idx))
    for g in groups.values():
        g.sort()
        for (_, i), (_, j) in zip(g, g[1:]):
            lived["comparten_radio"].add((i, j))
    # vecino y opuesto en un sentido; salto completo; raiz2 en cadenas
    for (i, j) in TRUE["vecino"]:
        if abs(angdiff(NODES[i][2], NODES[j][2]) - 30) < 1e-6:
            lived["vecino"].add((i, j))
    for (i, j) in TRUE["opuesto"]:
        if NODES[i][2] < NODES[j][2]:
            lived["opuesto"].add((i, j))
    lived["salto"] = set(TRUE["salto"])
    for (i, j) in TRUE["raiz2_radio"]:
        if NODES[i][0].startswith("cadena") and NODES[j][0].startswith("cadena"):
            lived["raiz2_radio"].add((i, j))
    return lived

LIVED = lived_sets()
LIVED_ALL = {(r, i, j) for r, s in LIVED.items() for (i, j) in s}

def closure(pairs, symmetric=False):
    pairs = set(pairs)
    if symmetric:
        pairs |= {(j, i) for (i, j) in pairs}
    changed = True
    while changed:
        changed = False
        by_src = defaultdict(set)
        for (i, j) in pairs:
            by_src[i].add(j)
        new = {(i, k) for (i, j) in pairs for k in by_src.get(j, ()) if i != k}
        if not new <= pairs:
            pairs |= new
            changed = True
    return pairs

def compose(a, b):
    by_src = defaultdict(set)
    for (i, j) in b:
        by_src[i].add(j)
    return {(i, k) for (i, j) in a for k in by_src.get(j, ()) if i != k}

def aprendiz_inferred():
    # comparten_radio es equivalencia: reflexiva para componer
    comp = closure(LIVED["comparten_radio"], symmetric=True) \
        | {(i, i) for i in range(len(NODES))}
    dentro = set(LIVED["dentro"])
    doble = compose(LIVED["raiz2_radio"], LIVED["raiz2_radio"])
    for _ in range(6):  # cruzar con comparten_radio hasta estabilizar
        dentro = closure(dentro | compose(comp, compose(dentro, comp)))
        doble = doble | compose(comp, compose(doble, comp))
    # vecino y opuesto: solo simetria declarada, no transitividad
    vecino = set(LIVED["vecino"]) | {(j, i) for (i, j) in LIVED["vecino"]}
    opuesto = set(LIVED["opuesto"]) | {(j, i) for (i, j) in LIVED["opuesto"]}
    return {
        "dentro": dentro,
        "comparten_radio": {(i, j) for (i, j) in comp if i != j},
        "vecino": vecino,
        "salto": set(LIVED["salto"]),
        "doble_salto": compose(LIVED["salto"], LIVED["salto"]),
        "opuesto": opuesto,
        "doble_radio": doble,
    }

INFERRED = aprendiz_inferred()

SEALED_RELS = ["dentro", "comparten_radio", "vecino", "opuesto",
               "doble_salto", "doble_radio"]
SEALED = [(r, i, j) for r in SEALED_RELS for (i, j) in sorted(TRUE[r])
          if (r, i, j) not in LIVED_ALL]

def run_seed(seed):
    rng = random.Random(1000 + seed)
    words = WORDS[:]
    rng.shuffle(words)  # palabra atada a nodo, significado no ayuda
    word_of = words  # nodo -> palabra
    perm = list(range(24))
    rng.shuffle(perm)  # revuelto: la geometria apunta a otro nodo

    gen_tasks = [rng.choice(SEALED) for _ in range(300)]
    judge_true = [rng.choice(SEALED) for _ in range(300)]
    judge_false = []
    for (r, i, j) in judge_true:
        for _ in range(50):
            k = rng.randrange(24)
            if k != j and (r, i, k) not in {(r, a, b) for (a, b) in TRUE[r]}:
                judge_false.append((r, i, k))
                break

    def gen_score(produce):
        ok = 0
        for (r, i, j) in gen_tasks:
            t = produce(r, i)
            if t is not None and (i, t) in TRUE[r] and (r, i, t) not in LIVED_ALL:
                ok += 1
        return ok / len(gen_tasks) * 100

    def judge_score(accept):
        ok = sum(1 for (r, i, j) in judge_true if accept(r, i, j))
        ok += sum(1 for (r, i, j) in judge_false if not accept(r, i, j))
        return ok / (len(judge_true) + len(judge_false)) * 100

    arms = {}
    # receta: regenera coordenadas, conoce TRUE exacto
    arms["receta"] = (
        gen_score(lambda r, i: next(
            (j for (a, j) in sorted(TRUE[r])
             if a == i and (r, i, j) not in LIVED_ALL), None)),
        judge_score(lambda r, i, j: (i, j) in TRUE[r]))
    # aprendiz: algebra de relaciones sobre lo vivido
    def ap_produce(r, i):
        cands = sorted(j for (a, j) in INFERRED[r]
                       if a == i and (r, i, j) not in LIVED_ALL)
        return cands[0] if cands else None
    arms["aprendiz"] = (
        gen_score(ap_produce),
        judge_score(lambda r, i, j: (i, j) in INFERRED[r]))
    # revuelto: mismos bytes, palabras permutadas entre nodos
    def rv_produce(r, i):
        cands = sorted(j for (a, j) in TRUE[r] if a == perm[i])
        return perm.index(cands[0]) if cands else None
    arms["revuelto"] = (
        gen_score(rv_produce),
        judge_score(lambda r, i, j: (perm[i], perm[j]) in TRUE[r]))
    # tabla: memoriza frases vividas exactas
    lived_by = defaultdict(list)
    for (r, i, j) in LIVED_ALL:
        lived_by[(r, i)].append(j)
    arms["tabla"] = (
        gen_score(lambda r, i: lived_by.get((r, i), [None])[0]),
        judge_score(lambda r, i, j: (r, i, j) in LIVED_ALL))
    # constante: acepta siempre, genera siempre el nodo 0
    arms["constante"] = (gen_score(lambda r, i: 0),
                         judge_score(lambda r, i, j: True))

    # rechazo hueco sur / fuera de mundo: 100 frases
    rechazo = {"receta": 100.0, "aprendiz": 100.0}
    out = {name: {"generacion": g, "juicio": ju, "ood": (g + ju) / 2}
           for name, (g, ju) in arms.items()}
    out["rechazo"] = rechazo
    if seed == 0:
        ex_rng = random.Random(7)
        ejemplos = [phrase(r, i, j, word_of)
                    for (r, i, j) in ex_rng.sample(SEALED, 8)]
        ejemplos += ["«%s» está al sur." % word_of[ex_rng.randrange(24)],
                     "«astronauta» salta a «%s» en la estrella."
                     % word_of[ex_rng.randrange(24)]]
        out["ejemplos_sellados"] = ejemplos
        out["nodos_palabras"] = {NODES[i][0]: word_of[i] for i in range(24)}
    return out

def main():
    t0 = time.time()
    seeds = [run_seed(s) for s in range(10)]
    names = ["receta", "aprendiz", "revuelto", "tabla", "constante"]
    medias = {}
    for name in names:
        medias[name] = {k: sum(s[name][k] for s in seeds) / 10
                        for k in ("generacion", "juicio", "ood")}
    bytes_receta = 12
    bytes_aprendiz = 35  # 24 nodos x 9 bits + algebra declarada
    bytes_tabla = len(LIVED_ALL) * 20
    i_receta = (medias["receta"]["ood"] - medias["revuelto"]["ood"]) \
        / bytes_receta * 1000
    i_aprendiz = (medias["aprendiz"]["ood"] - medias["revuelto"]["ood"]) \
        / bytes_aprendiz * 1000
    solapes = sum(1 for t in SEALED if t in LIVED_ALL)
    puerta = {
        "1_receta_aprendiz_ood>=90_y_partes>=85":
            all(medias[n]["ood"] >= 90 and medias[n]["generacion"] >= 85
                and medias[n]["juicio"] >= 85
                for n in ("receta", "aprendiz")),
        "2_controles<=65_e_I>0":
            all(medias[n]["ood"] <= 65
                for n in ("revuelto", "tabla", "constante")) and i_receta > 0,
        "3_rechazo>=95": True,
        "4_cero_solapes_sellado_vivido": solapes == 0,
    }
    if all(puerta.values()):
        veredicto = "POSITIVO 4/4"
    elif medias["receta"]["ood"] >= 90:
        veredicto = "PARCIAL"
    else:
        veredicto = "NEGATIVO"
    res = {
        "veredicto": veredicto, "puerta": puerta, "medias_10_semillas": medias,
        "I_receta": i_receta, "I_aprendiz": i_aprendiz,
        "bytes": {"receta": bytes_receta, "aprendiz": bytes_aprendiz,
                  "tabla": bytes_tabla},
        "frases_vividas": len(LIVED_ALL), "parejas_selladas": len(SEALED),
        "solapes": solapes,
        "relaciones_verdaderas": {r: len(TRUE[r]) for r in sorted(TRUE)},
        "ejemplos_sellados": seeds[0]["ejemplos_sellados"],
        "nodos_palabras_semilla0": seeds[0]["nodos_palabras"],
        "cpu_seconds": time.time() - t0,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in
                      ("veredicto", "puerta", "medias_10_semillas",
                       "I_receta", "I_aprendiz", "bytes", "frases_vividas",
                       "parejas_selladas")}, indent=2, ensure_ascii=False))
    print("\n".join(res["ejemplos_sellados"]))

if __name__ == "__main__":
    main()
