"""Puente de palabras con sentido, sin entrenamiento por gradiente.

El aprendiz solo cuenta frases vividas y elabora simbolos:
palabra -> categoria, genero; matrices de compatibilidad
categoria-verbo y categoria_objeto-categoria_lugar. La
gramatica compone frases nuevas selladas. Ley oculta solo
para generar experiencias y juzgar, nunca entregada al
aprendiz como tabla: este recibe frases de texto y las parsea
con las plantillas declaradas en PLAN.md (forma dada).
"""
import json
import os
import random
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))

# --- Mundo con ley (solo para generar experiencias y juzgar) ---
SUBJECTS = {  # palabra: (genero, categoria)
    "niña": ("f", "persona"), "niño": ("m", "persona"),
    "abuela": ("f", "persona"), "abuelo": ("m", "persona"),
    "maestra": ("f", "persona"), "maestro": ("m", "persona"),
    "perra": ("f", "animal"), "perro": ("m", "animal"),
}
ADJECTIVES = {"pequeño": "pequeña", "tranquilo": "tranquila",
              "curioso": "curiosa", "cansado": "cansada"}
VERBS = ["guarda", "busca", "mira", "lee", "come", "bebe"]
OBJECTS = {  # palabra: (genero, categorias)
    "llave": ("f", {"metal"}), "moneda": ("f", {"metal"}),
    "carta": ("f", {"papel"}), "libro": ("m", {"papel"}),
    "revista": ("f", {"papel"}), "mapa": ("m", {"papel"}),
    "manzana": ("f", {"comida"}), "pera": ("f", {"comida"}),
    "pan": ("m", {"comida"}), "queso": ("m", {"comida"}),
    "sopa": ("f", {"comida", "bebida"}),
    "leche": ("f", {"bebida"}), "zumo": ("m", {"bebida"}),
    "limonada": ("f", {"bebida"}),
    "luna": ("f", {"naturaleza"}), "flor": ("f", {"naturaleza"}),
    "pájaro": ("m", {"naturaleza"}), "árbol": ("m", {"naturaleza"}),
}
PLACES = {  # palabra: (genero, categoria)
    "caja": ("f", "contenedor"), "mochila": ("f", "contenedor"),
    "cajón": ("m", "contenedor"),
    "casa": ("f", "hogar"), "cocina": ("f", "hogar"),
    "biblioteca": ("f", "lectura"), "librería": ("f", "lectura"),
    "jardín": ("m", "aire"), "parque": ("m", "aire"),
    "plaza": ("f", "aire"),
    "mesa": ("f", "mueble"), "escritorio": ("m", "mueble"),
}
VERB_SUBJECT = {v: {"persona", "animal"} for v in VERBS}
VERB_SUBJECT["lee"] = {"persona"}
VERB_OBJECT = {
    "guarda": {"papel", "metal", "comida"},
    "busca": {"papel", "metal", "comida", "bebida", "naturaleza"},
    "mira": {"papel", "metal", "comida", "bebida", "naturaleza"},
    "lee": {"papel"}, "come": {"comida"}, "bebe": {"bebida"},
}
VERB_PLACE = {
    "guarda": {"contenedor", "hogar"},
    "busca": {"contenedor", "hogar", "lectura", "aire", "mueble"},
    "mira": {"contenedor", "hogar", "lectura", "aire", "mueble"},
    "lee": {"lectura", "hogar", "aire", "mueble"},
    "come": {"hogar", "aire", "mueble"},
    "bebe": {"hogar", "aire", "mueble"},
}
OBJECT_PLACE = {
    "papel": {"contenedor", "hogar", "lectura", "aire", "mueble"},
    "metal": {"contenedor", "hogar", "lectura", "aire", "mueble"},
    "comida": {"contenedor", "hogar", "aire", "mueble"},
    "bebida": {"contenedor", "hogar", "aire", "mueble"},
    "naturaleza": {"hogar", "aire"},
}
CAT_PHRASE_SUBJECT = {"persona": "una persona", "animal": "un animal"}
CAT_PHRASE_OBJECT = {"papel": "de papel", "metal": "de metal",
                     "comida": "comida", "bebida": "bebida",
                     "naturaleza": "de la naturaleza"}
CAT_PHRASE_PLACE = {"contenedor": "un contenedor", "hogar": "un hogar",
                    "lectura": "un lugar de lectura",
                    "aire": "un lugar al aire libre",
                    "mueble": "un mueble"}
OUT_WORLD = [
    "El astronauta repara el cohete en Marte.",
    "La piloto aterriza el avión en la pista.",
    "El cocinero hornea el pastel en el horno.",
    "La cantante toca la guitarra en el escenario.",
    "El granjero siembra el trigo en el campo.",
]

PLURAL_SPECIAL = {"cajón": "cajones", "jardín": "jardines",
                  "árbol": "árboles"}

def plural(word):
    if word in PLURAL_SPECIAL:
        return PLURAL_SPECIAL[word]
    if word.endswith("z"):
        return word[:-1] + "ces"
    if word[-1] in "aeiouáéíóú":
        return word + "s"
    return word + "es"

def article(gender, number):
    return {("f", "sg"): "la", ("m", "sg"): "el",
            ("f", "pl"): "las", ("m", "pl"): "los"}[(gender, number)]

def verb_form(verb, number):
    return verb if number == "sg" else verb + "n"

def adj_form(lemma_m, gender, number):
    base = lemma_m if gender == "m" else ADJECTIVES[lemma_m]
    return base if number == "sg" else base + "s"

def render(subj, adj, verb, obj, place, number="sg",
           subj_gender=None, obj_gender=None, place_gender=None,
           adj_gender=None):
    sg = subj_gender or SUBJECTS[subj][0]
    og = obj_gender or OBJECTS[obj][0]
    pg = place_gender or PLACES[place][0]
    ag = adj_gender or sg
    s = subj if number == "sg" else plural(subj)
    o = obj if number == "sg" else plural(obj)
    p = place if number == "sg" else plural(place)
    return (f"{article(sg, number).capitalize()} {s} "
            f"{adj_form(adj, ag, number)} {verb_form(verb, number)} "
            f"{article(og, number)} {o} en {article(pg, number)} {p}.")

def lawful(subj, verb, obj, place):
    return (SUBJECTS[subj][1] in VERB_SUBJECT[verb]
            and bool(OBJECTS[obj][1] & VERB_OBJECT[verb])
            and PLACES[place][1] in VERB_PLACE[verb]
            and any(PLACES[place][1] in OBJECT_PLACE[c]
                    for c in OBJECTS[obj][1] & VERB_OBJECT[verb]))

def category_phrases():
    out = []
    for w, (g, cat) in SUBJECTS.items():
        out.append(f"{article(g, 'sg').capitalize()} {w} es "
                   f"{CAT_PHRASE_SUBJECT[cat]}.")
    for w, (g, cats) in OBJECTS.items():
        for cat in sorted(cats):
            out.append(f"{article(g, 'sg').capitalize()} {w} es "
                       f"{CAT_PHRASE_OBJECT[cat]}.")
    for w, (g, cat) in PLACES.items():
        out.append(f"{article(g, 'sg').capitalize()} {w} es "
                   f"{CAT_PHRASE_PLACE[cat]}.")
    return out

def held_out_pairs(rng):
    """Un miembro de cada categoria admitida, retenido por verbo."""
    held_obj, held_place = set(), set()
    for verb in VERBS:
        for cat in sorted(VERB_OBJECT[verb]):
            members = [w for w, (_, cats) in OBJECTS.items() if cat in cats]
            held_obj.add((verb, rng.choice(members)))
        for cat in sorted(VERB_PLACE[verb]):
            members = [w for w, (_, c) in PLACES.items() if c == cat]
            held_place.add((verb, rng.choice(members)))
    return held_obj, held_place

def experiences(rng, held_obj, held_place, n_action=600):
    combos = []
    for subj in SUBJECTS:
        for verb in VERBS:
            for obj in OBJECTS:
                if (verb, obj) in held_obj:
                    continue
                for place in PLACES:
                    if (verb, place) in held_place:
                        continue
                    if lawful(subj, verb, obj, place):
                        combos.append((subj, verb, obj, place))
    rng.shuffle(combos)
    # Cobertura: cada par verbo-objeto y verbo-lugar no retenido
    # aparece al menos una vez si es licito con algun sujeto.
    chosen, seen_obj, seen_place = [], set(), set()
    for c in combos:
        if (c[1], c[2]) not in seen_obj or (c[1], c[3]) not in seen_place:
            chosen.append(c)
            seen_obj.add((c[1], c[2])); seen_place.add((c[1], c[3]))
    rest = [c for c in combos if c not in set(chosen)]
    rng.shuffle(rest)
    chosen = (chosen + rest)[:n_action]
    phrases, tuples = [], []
    adjs = list(ADJECTIVES)
    for i, (subj, verb, obj, place) in enumerate(chosen):
        adj = adjs[i % len(adjs)]
        number = "pl" if i % 3 == 2 else "sg"
        phrases.append(render(subj, adj, verb, obj, place, number))
        tuples.append((subj, adj, verb, obj, place, number))
    return phrases, tuples

# --- Aprendiz: parsea frases, cuenta, elabora simbolos ---
PLURAL_TO_LEMMA = {}
for w in list(SUBJECTS) + list(OBJECTS) + list(PLACES):
    PLURAL_TO_LEMMA[plural(w)] = w
VERB_PLURAL = {verb_form(v, "pl"): v for v in VERBS}
ADJ_FORMS = {}
for lemma_m, fem in ADJECTIVES.items():
    for form in (lemma_m, fem, lemma_m + "s", fem + "s"):
        ADJ_FORMS[form] = lemma_m
REV_CAT_SUBJECT = {v: k for k, v in CAT_PHRASE_SUBJECT.items()}
REV_CAT_OBJECT = {v: k for k, v in CAT_PHRASE_OBJECT.items()}
REV_CAT_PLACE = {v: k for k, v in CAT_PHRASE_PLACE.items()}

class Learner:
    """Simbolos elaborados desde frases; sin gradiente."""
    def __init__(self, cat_phrases, action_phrases):
        self.subj_cat, self.obj_cats, self.place_cat = {}, defaultdict(set), {}
        self.gender = {}
        for ph in cat_phrases:
            toks = ph.rstrip(".").split()
            art, word = toks[0].lower(), toks[1]
            self.gender[word] = "f" if art == "la" else "m"
            rest = " ".join(toks[3:])
            if rest in REV_CAT_SUBJECT:
                self.subj_cat[word] = REV_CAT_SUBJECT[rest]
            elif rest in REV_CAT_OBJECT:
                self.obj_cats[word].add(REV_CAT_OBJECT[rest])
            elif rest in REV_CAT_PLACE:
                self.place_cat[word] = REV_CAT_PLACE[rest]
        self.verb_subj = defaultdict(set)
        self.verb_obj = defaultdict(set)
        self.verb_place = defaultdict(set)
        self.obj_place = defaultdict(set)
        self.pair_obj, self.pair_place = Counter(), Counter()
        self.exact = set(action_phrases)
        for ph in action_phrases:
            parsed = self.parse(ph)
            if not parsed:
                continue
            subj, _adj, verb, obj, place, _number = parsed
            self.verb_subj[verb].add(self.subj_cat[subj])
            for c in self.obj_cats[obj]:
                self.verb_obj[verb].add(c)
                self.obj_place[c].add(self.place_cat[place])
            self.verb_place[verb].add(self.place_cat[place])
            self.pair_obj[(verb, obj)] += 1
            self.pair_place[(verb, place)] += 1

    def parse(self, phrase):
        toks = phrase.rstrip(".").split()
        if len(toks) != 9 or toks[6] != "en":
            return None
        subj = PLURAL_TO_LEMMA.get(toks[1], toks[1])
        obj = PLURAL_TO_LEMMA.get(toks[5], toks[5])
        place = PLURAL_TO_LEMMA.get(toks[8], toks[8])
        verb = VERB_PLURAL.get(toks[3], toks[3])
        adj = ADJ_FORMS.get(toks[2])
        if subj not in self.subj_cat or obj not in self.obj_cats \
                or place not in self.place_cat or verb not in VERBS \
                or adj is None:
            return None
        number = "pl" if toks[0].lower() in ("las", "los") else "sg"
        return subj, adj, verb, obj, place, number


def shuffled_learner(base, rng):
    """Mismos bytes, ataduras palabra-simbolo permutadas."""
    import copy
    L = copy.deepcopy(base)
    for attr in ("subj_cat", "place_cat"):
        d = getattr(L, attr)
        vals = list(d.values()); rng.shuffle(vals)
        setattr(L, attr, dict(zip(d.keys(), vals)))
    vals = [set(v) for v in L.obj_cats.values()]; rng.shuffle(vals)
    L.obj_cats = defaultdict(set, dict(zip(L.obj_cats.keys(), vals)))
    for slot in (SUBJECTS, OBJECTS, PLACES):
        words = list(slot)
        genders = [L.gender[w] for w in words]; rng.shuffle(genders)
        for w, g in zip(words, genders):
            L.gender[w] = g
    return L

def learner_generate(L, subj, adj, verb, obj_cat, place_cat, number):
    if L.subj_cat.get(subj) not in L.verb_subj[verb]:
        return None
    if obj_cat not in L.verb_obj[verb] or place_cat not in L.verb_place[verb]:
        return None
    if place_cat not in L.obj_place[obj_cat]:
        return None
    objs = [w for w in OBJECTS if obj_cat in L.obj_cats[w]]
    places = [w for w in PLACES if L.place_cat[w] == place_cat]
    if not objs or not places:
        return None
    # Curiosidad declarada: preferir pares nunca vividos.
    obj = min(objs, key=lambda w: (L.pair_obj[(verb, w)], w))
    place = min(places, key=lambda w: (L.pair_place[(verb, w)], w))
    return render(subj, adj, verb, obj, place, number,
                  subj_gender=L.gender[subj], obj_gender=L.gender[obj],
                  place_gender=L.gender[place],
                  adj_gender=L.gender[subj]), obj, place

def learner_judge(L, phrase):
    parsed = L.parse(phrase)
    if not parsed:
        return False
    subj, adj, verb, obj, place, number = parsed
    toks = phrase.rstrip(".").split()
    # Concordancia segun genero aprendido.
    if toks[0].lower() != article(L.gender[subj], number):
        return False
    if toks[2] != adj_form(adj, L.gender[subj], number):
        return False
    if toks[4] != article(L.gender[obj], number):
        return False
    if toks[7] != article(L.gender[place], number):
        return False
    if toks[3] != verb_form(verb, number):
        return False
    return (L.subj_cat[subj] in L.verb_subj[verb]
            and bool(L.obj_cats[obj] & L.verb_obj[verb])
            and L.place_cat[place] in L.verb_place[verb]
            and any(L.place_cat[place] in L.obj_place[c]
                    for c in L.obj_cats[obj] & L.verb_obj[verb]))

def run_seed(seed):
    rng = random.Random(seed)
    held_obj, held_place = held_out_pairs(rng)
    cat_ph = category_phrases()
    act_ph, _act_tuples = experiences(rng, held_obj, held_place)
    base = Learner(cat_ph, act_ph)
    arms = {"candidato": base,
            "control_revuelto": shuffled_learner(base, rng)}
    exact = set(act_ph)
    adjs = list(ADJECTIVES)

    # Tareas selladas compartidas por todos los brazos.
    gen_tasks = []
    while len(gen_tasks) < 300:
        verb = rng.choice(VERBS)
        subj = rng.choice([s for s in SUBJECTS
                           if SUBJECTS[s][1] in VERB_SUBJECT[verb]])
        obj_cat = rng.choice(sorted(VERB_OBJECT[verb]))
        place_cats = [c for c in sorted(VERB_PLACE[verb])
                      if c in OBJECT_PLACE[obj_cat]]
        place_cat = rng.choice(place_cats)
        gen_tasks.append((subj, rng.choice(adjs), verb, obj_cat,
                          place_cat, rng.choice(["sg", "pl"])))
    pos, neg = [], []
    while len(pos) < 300:
        verb = rng.choice(VERBS)
        subj = rng.choice([s for s in SUBJECTS
                           if SUBJECTS[s][1] in VERB_SUBJECT[verb]])
        obj = rng.choice([o for o in OBJECTS
                          if OBJECTS[o][1] & VERB_OBJECT[verb]
                          and (verb, o) in held_obj] or
                         [o for o in OBJECTS
                          if OBJECTS[o][1] & VERB_OBJECT[verb]])
        place = rng.choice([p for p in PLACES
                            if lawful(subj, verb, obj, p)
                            and (verb, p) in held_place] or
                           [p for p in PLACES
                            if lawful(subj, verb, obj, p)])
        ph = render(subj, rng.choice(adjs), verb, obj, place,
                    rng.choice(["sg", "pl"]))
        if ph not in exact:
            pos.append(ph)
    while len(neg) < 300:
        kind = len(neg) % 4
        verb = rng.choice(VERBS)
        subj = rng.choice(list(SUBJECTS))
        obj = rng.choice(list(OBJECTS))
        place = rng.choice(list(PLACES))
        adj, number = rng.choice(adjs), rng.choice(["sg", "pl"])
        if kind == 0:  # objeto incompatible
            bad = [o for o in OBJECTS
                   if not (OBJECTS[o][1] & VERB_OBJECT[verb])]
            if not bad:
                continue
            obj = rng.choice(bad)
            subj = rng.choice([s for s in SUBJECTS
                               if SUBJECTS[s][1] in VERB_SUBJECT[verb]])
            place = rng.choice([p for p in PLACES
                                if PLACES[p][1] in VERB_PLACE[verb]])
            ph = render(subj, adj, verb, obj, place, number)
        elif kind == 1:  # lugar incompatible
            bad = [p for p in PLACES
                   if PLACES[p][1] not in VERB_PLACE[verb]]
            if not bad:
                continue
            place = rng.choice(bad)
            subj = rng.choice([s for s in SUBJECTS
                               if SUBJECTS[s][1] in VERB_SUBJECT[verb]])
            obj = rng.choice([o for o in OBJECTS
                              if OBJECTS[o][1] & VERB_OBJECT[verb]])
            ph = render(subj, adj, verb, obj, place, number)
        elif kind == 2:  # sujeto incompatible (animal lee) o genero
            if verb == "lee":
                subj = rng.choice(["perra", "perro"])
                obj = rng.choice([o for o in OBJECTS
                                  if OBJECTS[o][1] & VERB_OBJECT[verb]])
                place = rng.choice([p for p in PLACES
                                    if lawful("niña", verb, obj, p)])
                ph = render(subj, adj, verb, obj, place, number)
            else:
                subj = rng.choice([s for s in SUBJECTS
                                   if SUBJECTS[s][1] in VERB_SUBJECT[verb]])
                obj = rng.choice([o for o in OBJECTS
                                  if OBJECTS[o][1] & VERB_OBJECT[verb]])
                place = rng.choice([p for p in PLACES
                                    if lawful(subj, verb, obj, p)])
                wrong = "m" if SUBJECTS[subj][0] == "f" else "f"
                ph = render(subj, adj, verb, obj, place, number,
                            adj_gender=wrong)
        else:  # concordancia de articulo
            subj = rng.choice([s for s in SUBJECTS
                               if SUBJECTS[s][1] in VERB_SUBJECT[verb]])
            obj = rng.choice([o for o in OBJECTS
                              if OBJECTS[o][1] & VERB_OBJECT[verb]])
            place = rng.choice([p for p in PLACES
                                if lawful(subj, verb, obj, p)])
            wrong = "m" if OBJECTS[obj][0] == "f" else "f"
            ph = render(subj, adj, verb, obj, place, number,
                        obj_gender=wrong)
        if ph not in exact:
            neg.append(ph)
    comp = pos[:200]
    reject = [OUT_WORLD[i % len(OUT_WORLD)] for i in range(100)]

    def gen_score(produce):
        ok = 0
        for subj, adj, verb, obj_cat, place_cat, number in gen_tasks:
            got = produce(subj, adj, verb, obj_cat, place_cat, number)
            if not got:
                continue
            phrase, obj, place = got
            if (obj_cat in OBJECTS[obj][1]
                    and PLACES[place][1] == place_cat
                    and lawful(subj, verb, obj, place)
                    and phrase not in exact
                    and (verb, obj) in held_obj
                    and (verb, place) in held_place
                    and phrase == render(subj, adj, verb, obj, place,
                                         number)):
                ok += 1
        return 100.0 * ok / len(gen_tasks)

    def judge_score(judge):
        tp = sum(1 for ph in pos if judge(ph)) / len(pos)
        tn = sum(1 for ph in neg if not judge(ph)) / len(neg)
        return 100.0 * (tp + tn) / 2

    results = {}
    examples = {}
    for name, L in arms.items():
        g = gen_score(lambda *a, L=L: learner_generate(L, *a))
        j = judge_score(lambda ph, L=L: learner_judge(L, ph))
        comp_ok = 0
        for ph in comp:
            parsed = L.parse(ph)
            toks = ph.rstrip(".").split()
            if parsed and parsed[0] == PLURAL_TO_LEMMA.get(toks[1], toks[1]) \
                    and parsed[2] == VERB_PLURAL.get(toks[3], toks[3]) \
                    and parsed[3] == PLURAL_TO_LEMMA.get(toks[5], toks[5]) \
                    and parsed[4] == PLURAL_TO_LEMMA.get(toks[8], toks[8]):
                comp_ok += 1
        rej = sum(1 for ph in reject if not learner_judge(L, ph))
        results[name] = {"generacion": g, "juicio": j,
                         "retenido_ood": (g + j) / 2,
                         "comprension": 100.0 * comp_ok / len(comp),
                         "rechazo": 100.0 * rej / len(reject)}
    # tabla: solo frases exactas vividas
    g = gen_score(lambda *a: None)
    j = judge_score(lambda ph: ph in exact)
    results["tabla"] = {"generacion": g, "juicio": j,
                        "retenido_ood": (g + j) / 2,
                        "comprension": 0.0, "rechazo": 100.0}
    # constante
    def const_gen(subj, adj, verb, obj_cat, place_cat, number):
        return (render(subj, adj, verb, "llave", "caja", number),
                "llave", "caja")
    g = gen_score(const_gen)
    j = judge_score(lambda ph: True)
    results["constante"] = {"generacion": g, "juicio": j,
                            "retenido_ood": (g + j) / 2,
                            "comprension": 0.0, "rechazo": 0.0}
    # frecuencia: pareja memorizada mas frecuente por verbo
    freq_obj = {v: max(OBJECTS, key=lambda o: base.pair_obj[(v, o)])
                for v in VERBS}
    freq_place = {v: max(PLACES, key=lambda p: base.pair_place[(v, p)])
                  for v in VERBS}
    def freq_gen(subj, adj, verb, obj_cat, place_cat, number):
        obj, place = freq_obj[verb], freq_place[verb]
        return render(subj, adj, verb, obj, place, number), obj, place
    g = gen_score(freq_gen)
    def freq_judge(ph):
        parsed = base.parse(ph)
        if not parsed:
            return False
        _, _, verb, obj, place, _ = parsed
        return base.pair_obj[(verb, obj)] > 0 and \
            base.pair_place[(verb, place)] > 0
    j = judge_score(freq_judge)
    results["frecuencia"] = {"generacion": g, "juicio": j,
                             "retenido_ood": (g + j) / 2,
                             "comprension": 0.0, "rechazo": 100.0}
    # Ejemplos para el informe (semilla 0)
    if seed == 0:
        examples["vivida"] = act_ph[0]
        examples["categoria"] = cat_ph[8]
        made = []
        for task in gen_tasks:
            got = learner_generate(base, *task)
            if got:
                made.append(got[0])
            if len(made) >= 5:
                break
        examples["generadas_nuevas"] = made
        examples["con_sentido_sellada"] = pos[0]
        examples["sin_sentido"] = neg[0]
        examples["fuera_de_mundo"] = reject[0]
    return results, examples, len(cat_ph), len(act_ph)

def main():
    t0 = time.time()
    per_seed, examples = [], {}
    n_cat = n_act = 0
    for seed in range(10):
        r, ex, n_cat, n_act = run_seed(seed)
        per_seed.append(r)
        if ex:
            examples = ex
    arms = list(per_seed[0])
    mean = {a: {k: sum(s[a][k] for s in per_seed) / len(per_seed)
                for k in per_seed[0][a]} for a in arms}
    bytes_travelling = 92
    lexicon_bytes = sum(len(w.encode()) + 1 for w in
                        list(SUBJECTS) + list(OBJECTS) + list(PLACES)
                        + list(ADJECTIVES) + VERBS)
    I = (mean["candidato"]["retenido_ood"]
         - mean["control_revuelto"]["retenido_ood"]) \
        / bytes_travelling * 1000
    clauses = [
        mean["candidato"]["retenido_ood"] >= 90
        and mean["candidato"]["generacion"] >= 85
        and mean["candidato"]["juicio"] >= 85,
        all(mean[a]["retenido_ood"] <= 65 for a in
            ("control_revuelto", "tabla", "constante", "frecuencia")),
        I > 0 and mean["candidato"]["comprension"] >= 90,
        mean["candidato"]["rechazo"] >= 95,
    ]
    verdict = ("POSITIVO" if all(clauses)
               else "PARCIAL" if clauses[0] and clauses[3]
               else "NEGATIVO")
    out = {"veredicto": verdict,
           "clausulas": [bool(c) for c in clauses],
           "medias_10_semillas": mean,
           "I": I, "bytes_que_viajan": bytes_travelling,
           "lexico_bytes_aparte": lexicon_bytes,
           "frases_categoria": n_cat, "frases_accion": n_act,
           "ejemplos": examples,
           "cpu_seconds": time.time() - t0}
    with open(os.path.join(HERE, "results.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
