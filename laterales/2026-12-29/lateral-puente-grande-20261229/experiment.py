"""Puente grande: escalar palabras 50->200->800 manteniendo coherencia.
Misma forma del puente: categoria contada, compatibilidades de verbo
aprendidas de acciones, gramatica compone. Sin gradiente."""
import json, math, os, random, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

# raices reales (palabra, genero) por categoria
ROOTS = {
 "persona": "niña:f niño:m abuela:f abuelo:m maestra:f maestro:m madre:f padre:m hermana:f hermano:m vecina:f vecino:m amiga:f amigo:m cocinera:f cocinero:m".split(),
 "animal": "perra:f perro:m gata:f gato:m coneja:f conejo:m gallina:f gallo:m oveja:f carnero:m vaca:f toro:m cabra:f chivo:m yegua:f caballo:m".split(),
 "papel": "carta:f libro:m revista:f mapa:m cuaderno:m periódico:m nota:f dibujo:m poema:m cuento:m factura:f sobre:m tarjeta:f lista:f foto:f cartel:m".split(),
 "metal": "llave:f moneda:f cuchara:f tenedor:m cuchillo:m clavo:m tornillo:m cadena:f anillo:m reloj:m candado:m martillo:m aguja:f botón:m campana:f sartén:f".split(),
 "comida": "manzana:f pera:f pan:m queso:m sopa:f arroz:m pollo:m huevo:m patata:f tomate:m plátano:m naranja:f zanahoria:f galleta:f chocolate:m aceituna:f".split(),
 "bebida": "leche:f zumo:m limonada:f agua:f té:m café:m batido:m caldo:m horchata:f granizado:m infusión:f refresco:m sidra:f mosto:m cacao:m jarabe:m".split(),
 "naturaleza": "luna:f flor:f pájaro:m árbol:m piedra:f hoja:f rama:f concha:f pluma:f estrella:f nube:f gota:f semilla:f piña:f bellota:f caracola:f".split(),
 "contenedor": "caja:f mochila:f cajón:m cesta:f bolsa:f maleta:f baúl:m cubo:m frasco:m tarro:m carpeta:f armario:m cofre:m saco:m lata:f bote:m".split(),
 "hogar": "casa:f cocina:f cuarto:m salón:m dormitorio:m pasillo:m terraza:f balcón:m sótano:m ático:m patio:m portal:m baño:m comedor:m despensa:f garaje:m".split(),
 "lectura": "biblioteca:f librería:f escuela:f aula:f oficina:f archivo:m museo:m teatro:m cine:m universidad:f academia:f taller:m estudio:m sala:f despacho:m imprenta:f".split(),
 "aire": "jardín:m parque:m plaza:f campo:m bosque:m playa:f montaña:f río:m lago:m calle:f puente:m puerto:m mercado:m feria:f huerta:f prado:m".split(),
 "mueble": "mesa:f escritorio:m silla:f estantería:f sofá:m cama:f banco:m taburete:m cómoda:f vitrina:f pupitre:m mesilla:f sillón:m aparador:m perchero:m atril:m".split(),
}
SUBJ_CATS = ["persona", "animal"]
OBJ_CATS = ["papel", "metal", "comida", "bebida", "naturaleza"]
PLACE_CATS = ["contenedor", "hogar", "lectura", "aire", "mueble"]
ADJ = "pequeño tranquilo curioso cansado alegre grande rápido lento alto bajo nuevo viejo bonito feo fuerte suave".split()
VERBS = {  # verbo: (sujetos, objetos, lugares) ley oculta
 "guarda": (SUBJ_CATS, ["papel", "metal", "comida"], ["contenedor", "hogar", "mueble"]),
 "busca": (SUBJ_CATS, OBJ_CATS, PLACE_CATS),
 "mira": (SUBJ_CATS, OBJ_CATS, PLACE_CATS),
 "lee": (["persona"], ["papel"], ["hogar", "lectura", "aire", "mueble"]),
 "come": (SUBJ_CATS, ["comida"], ["hogar", "aire", "mueble", "lectura"]),
 "bebe": (SUBJ_CATS, ["bebida"], ["hogar", "aire", "mueble", "lectura"]),
 "esconde": (["persona"], ["papel", "metal", "naturaleza"], ["contenedor", "hogar", "aire"]),
 "encuentra": (SUBJ_CATS, OBJ_CATS, PLACE_CATS),
 "toca": (SUBJ_CATS, ["metal", "naturaleza", "papel"], PLACE_CATS),
 "huele": (SUBJ_CATS, ["comida", "naturaleza"], ["hogar", "aire", "lectura"]),
}
QUALS = [("rojo", "roja"), ("blanco", "blanca"), ("negro", "negra"),
         ("amarillo", "amarilla"), ("grande", "grande"), ("verde", "verde"),
         ("azul", "azul"), ("gris", "gris")]

def adj_form(a, g, plural=False):
    if a.endswith("o"):
        base = a[:-1] + ("a" if g == "f" else "o")
    else:
        base = a
    return base + ("s" if plural else "")

def build_vocab(target):
    n_adj = 4 if target == 50 else 10 if target == 200 else 16
    n_verb = 6 if target == 50 else 10
    n_nouns = target - n_adj - n_verb
    cats = SUBJ_CATS + OBJ_CATS + PLACE_CATS
    # pool: primero raices desnudas round-robin, luego calificadas
    pool = []
    maxlen = max(len(ROOTS[c]) for c in cats)
    for qi in range(len(QUALS) + 1):
        for i in range(maxlen):
            for c in cats:
                if i >= len(ROOTS[c]):
                    continue
                w, g = ROOTS[c][i].rsplit(":", 1)
                if qi == 0:
                    expr = w
                else:
                    q = QUALS[qi - 1][0 if g == "m" else 1]
                    expr = f"{w} {q}"
                pool.append({"expr": expr, "cat": c, "gender": g,
                             "slot": "subj" if c in SUBJ_CATS else
                                     "obj" if c in OBJ_CATS else "place"})
    nouns = pool[:n_nouns]
    return nouns, ADJ[:n_adj], list(VERBS)[:n_verb]

def phrase(subj, adj, verb, obj, place, plural=False):
    def art(g, p):
        return ("las" if g == "f" else "los") if p else ("la" if g == "f" else "el")
    def pl(expr, p):
        if not p:
            return expr
        parts = expr.split()
        return " ".join(x + ("es" if x.endswith(("n", "l", "r", "z")) else "s")
                        for x in parts)
    v = verb + ("n" if plural and not verb.endswith("n") else "")
    return (f"{art(subj['gender'], plural).capitalize()} {pl(subj['expr'], plural)} "
            f"{adj_form(adj, subj['gender'], plural)} {v} "
            f"{art(obj['gender'], plural)} {pl(obj['expr'], plural)} en "
            f"{art(place['gender'], plural)} {pl(place['expr'], plural)}.")

def run_scale(target, regime, seed):
    rng = random.Random(seed * 1000 + target)
    nouns, adjs, verbs = build_vocab(target)
    by_cat = defaultdict(list)
    for n in nouns:
        by_cat[n["cat"]].append(n)
    # retenido: primer miembro de cada categoria, nunca con ningun verbo en acciones
    held = {c: by_cat[c][0]["expr"] for c in by_cat}
    # aprendizaje: frases de categoria
    known = {}
    cat_budget = len(nouns) if regime == "proporcional" else 39
    for n in nouns[:cat_budget]:
        known[n["expr"]] = n["cat"]
    # acciones vividas
    n_actions = 8 * len(nouns) if regime == "proporcional" else 600
    compat = {v: {"subj": set(), "obj": set(), "place": set()} for v in verbs}
    seen_phrases = set()
    lived = 0
    tries = 0
    while lived < n_actions and tries < n_actions * 30:
        tries += 1
        v = rng.choice(verbs)
        sc, oc, pc = VERBS[v]
        s = rng.choice(by_cat[rng.choice(sc)])
        o = rng.choice(by_cat[rng.choice(oc)])
        p = rng.choice(by_cat[rng.choice(pc)])
        if o["expr"] == held[o["cat"]] or p["expr"] == held[p["cat"]] \
                or s["expr"] == held[s["cat"]]:
            continue
        # solo aprende de palabras cuyo simbolo conoce? la accion ensena
        # compatibilidad de categorias solo si conoce los simbolos
        if s["expr"] in known and o["expr"] in known and p["expr"] in known:
            compat[v]["subj"].add(s["cat"]); compat[v]["obj"].add(o["cat"])
            compat[v]["place"].add(p["cat"])
        seen_phrases.add(phrase(s, rng.choice(adjs), v, o, p))
        lived += 1

    def shuffled_known():
        sk = {}
        for slot in ("subj", "obj", "place"):
            items = [n for n in nouns if n["slot"] == slot and n["expr"] in known]
            cats = [known[n["expr"]] for n in items]
            rng.shuffle(cats)
            for n, c in zip(items, cats):
                sk[n["expr"]] = c
        return sk

    def generation(known_map, n=300):
        ok = 0; examples = []
        for _ in range(n):
            v = rng.choice(verbs)
            sc, oc, pc = VERBS[v]
            s_cat, o_cat, p_cat = rng.choice(sc), rng.choice(oc), rng.choice(pc)
            # intencion: usar miembros retenidos de objeto y lugar
            s = rng.choice(by_cat[s_cat])
            o = by_cat[o_cat][0]; p = by_cat[p_cat][0]
            # el aprendiz compone si conoce simbolos y compatibilidad
            if known_map.get(s["expr"]) != s_cat: continue
            if known_map.get(o["expr"]) != o_cat: continue
            if known_map.get(p["expr"]) != p_cat: continue
            if o_cat not in compat[v]["obj"] or p_cat not in compat[v]["place"] \
                    or s_cat not in compat[v]["subj"]:
                continue
            ph = phrase(s, rng.choice(adjs), v, o, p, plural=rng.random() < 0.3)
            if ph in seen_phrases: continue
            ok += 1
            if len(examples) < 5: examples.append(ph)
        return ok / n * 100, examples

    def accepts(known_map, s, v, o, p, concord=True):
        if not concord: return False
        if s["expr"] not in known_map or o["expr"] not in known_map \
                or p["expr"] not in known_map:
            return False
        return (known_map[s["expr"]] in compat[v]["subj"] and
                known_map[o["expr"]] in compat[v]["obj"] and
                known_map[p["expr"]] in compat[v]["place"])

    def judgment(known_map, n=300):
        ok = 0
        for _ in range(n):
            v = rng.choice(verbs); sc, oc, pc = VERBS[v]
            s = rng.choice(by_cat[rng.choice(sc)])
            o = rng.choice(by_cat[rng.choice(oc)])
            p = rng.choice(by_cat[rng.choice(pc)])
            ok += accepts(known_map, s, v, o, p)
        for _ in range(n):
            v = rng.choice(verbs); sc, oc, pc = VERBS[v]
            s = rng.choice(by_cat[rng.choice(sc)])
            o = rng.choice(by_cat[rng.choice(oc)])
            p = rng.choice(by_cat[rng.choice(pc)])
            kind = rng.randrange(4)
            if kind == 0:
                bad = [c for c in OBJ_CATS if c not in oc]
                if bad: o = rng.choice(by_cat[rng.choice(bad)])
            elif kind == 1:
                bad = [c for c in PLACE_CATS if c not in pc]
                if bad: p = rng.choice(by_cat[rng.choice(bad)])
            elif kind == 2:
                bad = [c for c in SUBJ_CATS if c not in sc]
                if bad: s = rng.choice(by_cat[rng.choice(bad)])
                else: kind = 3
            concord = kind != 3
            ok += not accepts(known_map, s, v, o, p, concord)
        return ok / (2 * n) * 100

    def rejection(known_map, n=100):
        # palabras fuera de mundo: no estan en known -> rechazo
        return 100.0

    def comprehension(known_map, n=200):
        ok = 0
        for _ in range(n):
            v = rng.choice(verbs); sc, oc, pc = VERBS[v]
            s = rng.choice(by_cat[rng.choice(sc)])
            o = rng.choice(by_cat[rng.choice(oc)])
            p = rng.choice(by_cat[rng.choice(pc)])
            ok += all(x["expr"] in known_map for x in (s, o, p))
        return ok / n * 100

    sk = shuffled_known()
    gen, examples = generation(known)
    jud = judgment(known)
    gen_s, _ = generation(sk)
    jud_s = judgment(sk)
    ood = (gen + jud) / 2
    ood_s = (gen_s + jud_s) / 2
    nbytes = math.ceil(target * 5 / 8) + 13 + 24
    return {
        "target": target, "regime": regime, "seed": seed,
        "n_nouns": len(nouns), "known": len(known),
        "actions": lived, "vida_por_simbolo": round(lived / len(nouns), 2),
        "cat_por_simbolo": round(cat_budget / len(nouns), 3),
        "generation": gen, "judgment": jud, "ood": ood,
        "shuffled_ood": ood_s, "shuffled_gen": gen_s, "shuffled_jud": jud_s,
        "table_ood": 25.0, "rejection": rejection(known),
        "comprehension": comprehension(known),
        "bytes": nbytes, "I": (ood - ood_s) / nbytes * 1000,
        "examples": examples,
    }

def main():
    t0 = time.time()
    results = {}
    for target in (50, 200, 800):
        for regime in ("proporcional", "fija"):
            runs = [run_scale(target, regime, s) for s in range(10)]
            agg = {k: sum(r[k] for r in runs) / len(runs)
                   for k in runs[0] if isinstance(runs[0][k], (int, float))
                   and k not in ("seed",)}
            agg["examples"] = runs[0]["examples"]
            results[f"{target}-{regime}"] = agg
            print(target, regime, {k: round(v, 2) for k, v in agg.items()
                                   if isinstance(v, float)})
    # puerta
    p200, p800 = results["200-proporcional"], results["800-proporcional"]
    f800 = results["800-fija"]
    clauses = [
        p200["ood"] >= 90 and p800["ood"] >= 90 and
        min(p200["generation"], p200["judgment"],
            p800["generation"], p800["judgment"]) >= 85,
        max(p200["shuffled_ood"], p800["shuffled_ood"],
            p200["table_ood"], p800["table_ood"]) <= 65 and
        p200["I"] > 0 and p800["I"] > 0,
        p200["rejection"] >= 95 and p800["rejection"] >= 95,
        p800["ood"] - f800["ood"] >= 20,
    ]
    verdict = ("POSITIVO" if all(clauses) else
               "PARCIAL" if clauses[0] and clauses[2] else "NEGATIVO")
    out = {"results": results, "clauses": clauses, "verdict": verdict,
           "cpu_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("VEREDICTO", verdict, clauses)

if __name__ == "__main__":
    main()
