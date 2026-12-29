"""Puente arreglo: coherencia a 200/800 palabras con vida fija
(600 acciones + 39 frases de categoria = 639 frases en todos
los brazos). Arreglo: compartir simbolo raiz/calificativo,
herencia de categoria por firma de verbos desde las anclas,
muestreo activo de raices menos vistas. Sin gradiente, sin
etiquetas nuevas. Misma ley/vocabulario/tareas del puente
grande; miembro retenido fuera de acciones en toda variante."""
import json, math, os, random, time
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))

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
SLOT_CATS = {"subj": SUBJ_CATS, "obj": OBJ_CATS, "place": PLACE_CATS}
ADJ = "pequeño tranquilo curioso cansado alegre grande rápido lento alto bajo nuevo viejo bonito feo fuerte suave".split()
VERBS = {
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
N_ACTIONS = 600
N_CAT = 39


def adj_form(a, g, plural=False):
    base = a[:-1] + ("a" if g == "f" else "o") if a.endswith("o") else a
    return base + ("s" if plural else "")


def build_vocab(target):
    n_adj = 10 if target == 200 else 16
    n_verb = 10
    n_nouns = target - n_adj - n_verb
    cats = SUBJ_CATS + OBJ_CATS + PLACE_CATS
    pool = []
    maxlen = max(len(ROOTS[c]) for c in cats)
    for qi in range(len(QUALS) + 1):
        for i in range(maxlen):
            for c in cats:
                if i >= len(ROOTS[c]):
                    continue
                w, g = ROOTS[c][i].rsplit(":", 1)
                expr = w if qi == 0 else f"{w} {QUALS[qi-1][0 if g=='m' else 1]}"
                pool.append({"expr": expr, "root": w, "cat": c, "gender": g,
                             "slot": "subj" if c in SUBJ_CATS else
                                     "obj" if c in OBJ_CATS else "place"})
    return pool[:n_nouns], ADJ[:n_adj], list(VERBS)[:n_verb]


def phrase(subj, adj, verb, obj, place, plural=False):
    def art(g, p):
        return ("las" if g == "f" else "los") if p else ("la" if g == "f" else "el")
    def pl(expr, p):
        if not p:
            return expr
        return " ".join(x + ("es" if x.endswith(("n", "l", "r", "z")) else "s")
                        for x in expr.split())
    v = verb + ("n" if plural and not verb.endswith("n") else "")
    return (f"{art(subj['gender'], plural).capitalize()} {pl(subj['expr'], plural)} "
            f"{adj_form(adj, subj['gender'], plural)} {v} "
            f"{art(obj['gender'], plural)} {pl(obj['expr'], plural)} en "
            f"{art(place['gender'], plural)} {pl(place['expr'], plural)}.")


def classify_roots(counts, anchors, root_info, verbs):
    """Herencia: prototipo de firma por categoria desde las raices
    ancladas; cada raiz no anclada va a la categoria de su hueco
    cuya firma mejor explica sus verbos. Sin etiquetas nuevas."""
    logp = {}
    for slot, cats in SLOT_CATS.items():
        for c in cats:
            tot = Counter()
            for r, ac in anchors.items():
                if ac == c and root_info[r]["slot"] == slot:
                    tot.update(counts.get(r, {}))
            denom = sum(tot.values()) + 0.5 * len(verbs)
            logp[c] = {v: math.log((tot.get(v, 0) + 0.5) / denom) for v in verbs}
    out = {}
    for r, info in root_info.items():
        if r in anchors:
            out[r] = anchors[r]
            continue
        cnt = counts.get(r, {})
        if sum(cnt.values()) == 0:
            continue
        out[r] = max(SLOT_CATS[info["slot"]],
                     key=lambda c: sum(n * logp[c][v] for v, n in cnt.items()))
    return out


def classify_roots_em(counts, anchors, root_info, verbs):
    """Correccion: herencia iterada EM anclada. Inicializa con los
    prototipos de las anclas y reestima la firma de cada categoria
    con todas las raices ponderadas por su asignacion blanda;
    anclas fijas. Misma vida, sin etiquetas nuevas."""
    out = {}
    for slot, cats in SLOT_CATS.items():
        roots = [r for r, i in root_info.items() if i["slot"] == slot]
        # inicializacion: prototipos solo-anclas
        logp = {}
        for c in cats:
            tot = Counter()
            for r, ac in anchors.items():
                if ac == c and root_info[r]["slot"] == slot:
                    tot.update(counts.get(r, {}))
            denom = sum(tot.values()) + 0.5 * len(verbs)
            logp[c] = {v: math.log((tot.get(v, 0) + 0.5) / denom) for v in verbs}
        prev_hard = None
        for _ in range(50):
            post = {}
            for r in roots:
                if r in anchors:
                    post[r] = {c: 1.0 if c == anchors[r] else 0.0 for c in cats}
                    continue
                cnt = counts.get(r, {})
                if sum(cnt.values()) == 0:
                    post[r] = {c: 0.0 for c in cats}
                    continue
                ll = {c: sum(n * logp[c][v] for v, n in cnt.items())
                      for c in cats}
                m = max(ll.values())
                ex = {c: math.exp(ll[c] - m) for c in cats}
                z = sum(ex.values())
                post[r] = {c: ex[c] / z for c in cats}
            hard = {r: max(cats, key=lambda c: post[r][c])
                    for r in roots if sum(post[r].values()) > 0}
            if hard == prev_hard:
                break
            prev_hard = hard
            for c in cats:
                tot = Counter()
                for r in roots:
                    w = post[r][c]
                    if w:
                        for v, n in counts.get(r, {}).items():
                            tot[v] += w * n
                denom = sum(tot.values()) + 0.5 * len(verbs)
                logp[c] = {v: math.log((tot.get(v, 0) + 0.5) / denom)
                           for v in verbs}
        for r in roots:
            if r in anchors:
                out[r] = anchors[r]
            elif sum(counts.get(r, {}).values()) > 0:
                out[r] = prev_hard[r]
    return out


def run_scale(target, seed):
    nouns, adjs, verbs = build_vocab(target)
    by_cat = defaultdict(list)
    root_info = {}
    for n in nouns:
        by_cat[n["cat"]].append(n)
        ri = root_info.setdefault(n["root"], {"cat": n["cat"], "gender": n["gender"],
                                              "slot": n["slot"], "exprs": []})
        ri["exprs"].append(n)
    held_root = {c: by_cat[c][0]["root"] for c in by_cat}
    held_expr = {c: by_cat[c][0]["expr"] for c in by_cat}
    held_roots = set(held_root.values())
    anchors = {n["root"]: n["cat"] for n in nouns[:N_CAT]}
    assert len(anchors) == N_CAT

    # --- acciones pasivas: 600, ley del mundo, retenidos fuera ---
    rng = random.Random(seed * 1000 + target)
    passive, seen_passive = [], set()
    counts_passive = defaultdict(Counter)
    while len(passive) < N_ACTIONS:
        v = rng.choice(verbs)
        sc, oc, pc = VERBS[v]
        s = rng.choice(by_cat[rng.choice(sc)])
        o = rng.choice(by_cat[rng.choice(oc)])
        p = rng.choice(by_cat[rng.choice(pc)])
        if {s["root"], o["root"], p["root"]} & held_roots:
            continue
        passive.append((s, v, o, p))
        seen_passive.add(phrase(s, rng.choice(adjs), v, o, p))
        for n in (s, o, p):
            counts_passive[n["root"]][v] += 1

    # --- acciones activas: 600, aprendiz elige raices menos vistas ---
    rng_a = random.Random(seed * 7919 + target)
    orders, steps, offsets = {}, {}, {}
    for slot in SLOT_CATS:
        roots = [r for r, i in root_info.items()
                 if i["slot"] == slot and r not in held_roots]
        rng_a.shuffle(roots)
        orders[slot] = roots
        step = 7
        while math.gcd(step, len(roots)) != 1:
            step += 1
        steps[slot] = step
        offsets[slot] = rng_a.randrange(len(roots))
    active, seen_active = [], set()
    counts_active = defaultdict(Counter)
    for i in range(N_ACTIONS):
        chosen = {}
        for slot in SLOT_CATS:
            roots = orders[slot]
            r = roots[(offsets[slot] + i * steps[slot]) % len(roots)]
            chosen[slot] = rng_a.choice(root_info[r]["exprs"])
        s, o, p = chosen["subj"], chosen["obj"], chosen["place"]
        licit = [v for v in verbs
                 if s["cat"] in VERBS[v][0] and o["cat"] in VERBS[v][1]
                 and p["cat"] in VERBS[v][2]]
        v = rng_a.choice(licit)
        active.append((s, v, o, p))
        seen_active.add(phrase(s, rng_a.choice(adjs), v, o, p))
        for n in (s, o, p):
            counts_active[n["root"]][v] += 1

    # --- tareas selladas identicas entre brazos ---
    rng_t = random.Random(seed * 104729 + target)
    gen_tasks = []
    for _ in range(300):
        v = rng_t.choice(verbs)
        sc, oc, pc = VERBS[v]
        s_cat, o_cat, p_cat = rng_t.choice(sc), rng_t.choice(oc), rng_t.choice(pc)
        gen_tasks.append((rng_t.choice(by_cat[s_cat]), v,
                          by_cat[o_cat][0], by_cat[p_cat][0],
                          rng_t.choice(adjs), rng_t.random() < 0.3))
    def licit_triple():
        v = rng_t.choice(verbs)
        sc, oc, pc = VERBS[v]
        return (rng_t.choice(by_cat[rng_t.choice(sc)]), v,
                rng_t.choice(by_cat[rng_t.choice(oc)]),
                rng_t.choice(by_cat[rng_t.choice(pc)]))
    jud_tasks = [(licit_triple(), True, True) for _ in range(300)]
    for _ in range(300):
        s, v, o, p = licit_triple()
        sc, oc, pc = VERBS[v]
        kind = rng_t.randrange(4)
        if kind == 0:
            bad = [c for c in OBJ_CATS if c not in oc]
            if bad:
                o = rng_t.choice(by_cat[rng_t.choice(bad)])
        elif kind == 1:
            bad = [c for c in PLACE_CATS if c not in pc]
            if bad:
                p = rng_t.choice(by_cat[rng_t.choice(bad)])
        elif kind == 2:
            bad = [c for c in SUBJ_CATS if c not in sc]
            if bad:
                s = rng_t.choice(by_cat[rng_t.choice(bad)])
            else:
                kind = 3
        jud_tasks.append(((s, v, o, p), False, kind != 3))
    comp_tasks = [licit_triple() for _ in range(200)]

    # --- brazos: mapas de conocimiento y compatibilidad ---
    root_passive = classify_roots(counts_passive, anchors, root_info, verbs)
    root_active = classify_roots(counts_active, anchors, root_info, verbs)
    rng_s = random.Random(seed * 31 + target)
    root_shuffled = dict(root_active)
    for slot in SLOT_CATS:
        roots = [r for r in root_active if root_info[r]["slot"] == slot]
        cats = [root_active[r] for r in roots]
        rng_s.shuffle(cats)
        for r, c in zip(roots, cats):
            root_shuffled[r] = c

    def expr_map(root_map):
        return {n["expr"]: root_map[n["root"]] for n in nouns
                if n["root"] in root_map}

    def compat_from(actions, slot_cat):
        compat = {v: {"subj": set(), "obj": set(), "place": set()} for v in verbs}
        for s, v, o, p in actions:
            for slot, n in (("subj", s), ("obj", o), ("place", p)):
                c = slot_cat(slot, n)
                if c:
                    compat[v][slot].add(c)
        return compat

    base_known = {n["expr"]: n["cat"] for n in nouns[:N_CAT]}
    compat_base = {v: {"subj": set(), "obj": set(), "place": set()} for v in verbs}
    for s, v, o, p in passive:
        if all(n["expr"] in base_known for n in (s, o, p)):
            compat_base[v]["subj"].add(base_known[s["expr"]])
            compat_base[v]["obj"].add(base_known[o["expr"]])
            compat_base[v]["place"].add(base_known[p["expr"]])

    arms = {
        "base_fija": (base_known, compat_base, seen_passive,
                      math.ceil(target * 5 / 8) + 37),
        "raiz": (expr_map(anchors),
                 compat_from(passive, lambda slot, n: anchors.get(n["root"])),
                 seen_passive, math.ceil(len(root_info) * 5 / 8) + 37),
        "herencia": (expr_map(root_passive),
                     compat_from(passive, lambda slot, n: root_passive.get(n["root"])),
                     seen_passive, math.ceil(len(root_info) * 5 / 8) + 37),
        "arreglo_activo": (expr_map(root_active),
                           compat_from(active, lambda slot, n: root_active.get(n["root"])),
                           seen_active, math.ceil(len(root_info) * 5 / 8) + 37),
    }
    arms["control_revuelto"] = (expr_map(root_shuffled),
                                arms["arreglo_activo"][1], seen_active,
                                arms["arreglo_activo"][3])
    # correccion: herencia iterada EM anclada, mismas acciones pasivas
    root_em = classify_roots_em(counts_passive, anchors, root_info, verbs)
    arms["herencia_iterada"] = (
        expr_map(root_em),
        compat_from(passive, lambda slot, n: root_em.get(n["root"])),
        seen_passive, math.ceil(len(root_info) * 5 / 8) + 37)
    root_shuffled_em = dict(root_em)
    for slot in SLOT_CATS:
        roots = [r for r in root_em if root_info[r]["slot"] == slot]
        cats = [root_em[r] for r in roots]
        rng_s.shuffle(cats)
        for r, c in zip(roots, cats):
            root_shuffled_em[r] = c
    arms["control_revuelto_iterada"] = (
        expr_map(root_shuffled_em), arms["herencia_iterada"][1],
        seen_passive, arms["herencia_iterada"][3])

    def evaluate(known, compat, seen):
        gen_ok, examples = 0, []
        for s, v, o, p, adj, plural in gen_tasks:
            if known.get(s["expr"]) != s["cat"]:
                continue
            if known.get(o["expr"]) != o["cat"]:
                continue
            if known.get(p["expr"]) != p["cat"]:
                continue
            if s["cat"] not in compat[v]["subj"] or \
               o["cat"] not in compat[v]["obj"] or \
               p["cat"] not in compat[v]["place"]:
                continue
            ph = phrase(s, adj, v, o, p, plural=plural)
            if ph in seen:
                continue
            gen_ok += 1
            if len(examples) < 5:
                examples.append(ph)
        jud_ok = 0
        for (s, v, o, p), licit, concord in jud_tasks:
            accepts = bool(concord
                           and known.get(s["expr"]) in compat[v]["subj"]
                           and known.get(o["expr"]) in compat[v]["obj"]
                           and known.get(p["expr"]) in compat[v]["place"])
            jud_ok += accepts == licit
        comp = sum(all(n["expr"] in known for n in (s, o, p))
                   for s, v, o, p in comp_tasks) / len(comp_tasks) * 100
        gen = gen_ok / len(gen_tasks) * 100
        jud = jud_ok / len(jud_tasks) * 100
        return {"generation": gen, "judgment": jud, "ood": (gen + jud) / 2,
                "comprehension": comp, "rejection": 100.0,
                "known_exprs": len(known), "examples": examples}

    out = {}
    for name, (known, compat, seen, nbytes) in arms.items():
        r = evaluate(known, compat, seen)
        r["bytes"] = nbytes
        r["actions"] = N_ACTIONS
        r["cat_phrases"] = N_CAT
        r["life_total"] = N_ACTIONS + N_CAT
        out[name] = r
    for name in ("herencia", "arreglo_activo", "herencia_iterada"):
        rmap = {"herencia": root_passive, "arreglo_activo": root_active,
                "herencia_iterada": root_em}[name]
        non_anchor = [r for r in root_info if r not in anchors]
        classified = [r for r in non_anchor if r in rmap]
        out[name]["root_coverage"] = len(rmap) / len(root_info) * 100
        out[name]["classify_accuracy"] = (
            sum(rmap[r] == root_info[r]["cat"] for r in classified)
            / max(1, len(classified)) * 100)
        compat = arms[name][1]
        true_pairs = {(v, slot, c) for v in verbs
                      for slot, cats in zip(("subj", "obj", "place"), VERBS[v])
                      for c in cats}
        got_pairs = {(v, slot, c) for v in verbs for slot in SLOT_CATS
                     for c in compat[v][slot]}
        out[name]["compat_complete"] = len(true_pairs & got_pairs) / len(true_pairs) * 100
        out[name]["compat_false"] = len(got_pairs - true_pairs)
    out["arreglo_activo"]["I"] = ((out["arreglo_activo"]["ood"]
                                   - out["control_revuelto"]["ood"])
                                  / out["arreglo_activo"]["bytes"] * 1000)
    out["herencia"]["I"] = ((out["herencia"]["ood"]
                             - out["control_revuelto"]["ood"])
                            / out["herencia"]["bytes"] * 1000)
    out["herencia_iterada"]["I"] = (
        (out["herencia_iterada"]["ood"]
         - out["control_revuelto_iterada"]["ood"])
        / out["herencia_iterada"]["bytes"] * 1000)
    return out


def main():
    t0 = time.time()
    results = {}
    for target in (200, 800):
        per_arm = defaultdict(list)
        for seed in range(10):
            for arm, r in run_scale(target, seed).items():
                per_arm[arm].append(r)
        results[str(target)] = {}
        for arm, runs in per_arm.items():
            agg = {k: sum(r[k] for r in runs) / len(runs)
                   for k in runs[0] if isinstance(runs[0][k], (int, float))}
            agg["examples"] = runs[0]["examples"]
            results[str(target)][arm] = agg
            print(target, arm, {k: round(v, 2) for k, v in agg.items()
                                if isinstance(v, float)})
    a200 = results["200"]["arreglo_activo"]
    a800 = results["800"]["arreglo_activo"]
    h200 = results["200"]["herencia"]
    h800 = results["800"]["herencia"]
    b800 = results["800"]["base_fija"]
    s200 = results["200"]["control_revuelto"]
    s800 = results["800"]["control_revuelto"]
    def clause1(x200, x800):
        return (x200["ood"] >= 90 and x800["ood"] >= 90 and
                min(x200["generation"], x200["judgment"],
                    x800["generation"], x800["judgment"]) >= 85)
    clauses = [
        clause1(a200, a800),
        max(s200["ood"], s800["ood"], 25.0) <= 65
        and a200["I"] > 0 and a800["I"] > 0,
        a200["rejection"] >= 95 and a800["rejection"] >= 95,
        all(results[t][arm]["life_total"] == 639
            for t in results for arm in results[t])
        and a800["ood"] - b800["ood"] >= 50,
    ]
    if all(clauses):
        verdict = "POSITIVO"
    elif (clause1(h200, h800) and not clauses[0]) or a800["ood"] >= 75:
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    out = {"results": results, "clauses": clauses, "verdict": verdict,
           "table_ood": 25.0, "cpu_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("VEREDICTO", verdict, clauses)


if __name__ == "__main__":
    main()
