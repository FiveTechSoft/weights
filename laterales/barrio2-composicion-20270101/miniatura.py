#!/usr/bin/env python3
"""Barrio 2: composition between neighbourhoods (2027-01-01).

Two independent fact tables never composed in episodes --
A: person -> city/verb, B: city -> country -- plus the barrio 0
verbal law (endings discovered from episodes) must chain A then B
then law to answer sealed queries never seen as a whole:
"{Name} vive en {city} ({country}) y {verb conjugated}" and the
two-hop question "country of {Name}".

Provenance: keys, templates, worlds and the chaining rule are given
by the designer and charged in bytes; verb endings are discovered
from episodes; facts A and B are given tables (they do not deduce).
Surface: Python harness; no weights and no .wspl execution compose
the sentence (barrio2.wspl is a checked declaration only).
"""
import json
import os
import random

# Barrio 0 law: endings discovered from episodes, never given directly.
TRUE_ENDINGS = {("ar", "presente"): "a", ("ar", "pretérito"): "ó",
                ("er", "presente"): "e", ("er", "pretérito"): "ió",
                ("ir", "presente"): "e", ("ir", "pretérito"): "ió"}
TENSES = ("presente", "pretérito")

# Neighbourhood B world: 24 cities, 6 countries, 4 cities each.
CITY_COUNTRY = [
    ("Madrid", "España"), ("Sevilla", "España"), ("Valencia", "España"),
    ("Bilbao", "España"), ("París", "Francia"), ("Lyon", "Francia"),
    ("Marsella", "Francia"), ("Nantes", "Francia"), ("Roma", "Italia"),
    ("Milán", "Italia"), ("Nápoles", "Italia"), ("Turín", "Italia"),
    ("Lisboa", "Portugal"), ("Oporto", "Portugal"), ("Coimbra", "Portugal"),
    ("Braga", "Portugal"), ("Berlín", "Alemania"), ("Múnich", "Alemania"),
    ("Hamburgo", "Alemania"), ("Colonia", "Alemania"),
    ("Londres", "Reino Unido"), ("Mánchester", "Reino Unido"),
    ("Leeds", "Reino Unido"), ("Bristol", "Reino Unido"),
]
NAMES = ["Ana", "Luis", "María", "Pedro", "Lucía", "Jorge", "Carmen",
         "Diego", "Elena", "Raúl", "Sofía", "Hugo", "Nuria", "Óscar",
         "Irene", "Pablo", "Rosa", "Andrés", "Marta", "Rubén", "Clara",
         "Iván", "Lola", "Mario"]
VERBS = ["cantar", "comer", "vivir", "bailar", "leer", "escribir",
         "cocinar", "correr", "abrir", "nadar", "beber", "subir",
         "dibujar", "vender", "recibir", "viajar", "aprender", "partir",
         "mirar", "temer", "sufrir", "ganar", "coser", "insistir"]
UNKNOWN = ["Zoe", "Teo", "Uma", "Iker", "Noa", "Leo", "Ada", "Eli"]
UNKNOWN_CITIES = ["Oslo", "Berna", "Viena", "Praga"]


def conj(verb, tense, endings):
    key = (verb[-2:], tense)
    if key not in endings:
        return None
    return verb[:-2] + endings[key]


def learn_endings():
    """Discover endings from lived episodes (one tense per verb, plus
    key coverage); the other tense of each verb stays sealed."""
    bank = {}
    episodes = []
    for i, verb in enumerate(VERBS):
        tense = TENSES[i % 2]
        episodes.append((verb, tense, conj(verb, tense, TRUE_ENDINGS)))
    for verb in ("hablar", "comer", "vivir"):
        for tense in TENSES:
            episodes.append((verb, tense, conj(verb, tense, TRUE_ENDINGS)))
    for verb, tense, form in episodes:
        bank[(verb[-2:], tense)] = form[len(verb) - 2:]
    return bank


def people_n(n):
    """(name, city_idx, verb_idx); generated names when scaling."""
    out = []
    for i in range(n):
        name = NAMES[i % 24] if i < 24 else f"{NAMES[i % 24]}{i // 24}"
        out.append((name, i % 24, (i * 11) % 24))
    return out


def compose(a_table, b_table, endings, name, tense):
    """Chain A (person->city/verb) then B (city->country) then law.
    Abstain (None) whenever any link is missing: never invent."""
    if name not in a_table:
        return None
    city_idx, verb_idx = a_table[name]
    if city_idx not in b_table:
        return None
    city = CITY_COUNTRY[city_idx][0]
    country = b_table[city_idx]
    form = conj(VERBS[verb_idx], tense, endings)
    if form is None:
        return None
    return f"{name} vive en {city} ({country}) y {form}"


def country_of(a_table, b_table, name):
    if name not in a_table:
        return None
    return b_table.get(a_table[name][0])


def truth(name, city_idx, verb_idx, tense):
    city, country = CITY_COUNTRY[city_idx]
    return (f"{name} vive en {city} ({country}) y "
            f"{conj(VERBS[verb_idx], tense, TRUE_ENDINGS)}")


def deranged_shuffle(values, forbidden, rng):
    """Deranged permutation (rotation by a seeded offset) with no
    position keeping its forbidden value, so the control measures
    broken chaining, not lucky fixed points. A plain shuffle almost
    never deranges at 384 persons with 16 copies per city."""
    n = len(values)
    for offset in rng.sample(range(1, n), n - 1):
        cand = values[offset:] + values[:offset]
        if all(c != f for c, f in zip(cand, forbidden)):
            return cand
    raise RuntimeError("no derangement found")


def run_scale(n, endings, seed=7):
    people = people_n(n)
    a_table = {name: (c, v) for name, c, v in people}
    b_table = {i: country for i, (_, country) in enumerate(CITY_COUNTRY)}
    # Sealed: composed sentence in the tense never lived for that verb,
    # plus the two-hop country answer. Neither was ever shown composed.
    sealed = [(name, TENSES[(v + 1) % 2], truth(name, c, v, TENSES[(v + 1) % 2]),
               CITY_COUNTRY[c][1]) for name, c, v in people]

    def acc(fn):
        return sum(fn(nm, t) == w for nm, t, w, _ in sealed) / len(sealed)

    rng = random.Random(seed)
    cities = deranged_shuffle([c for _, c, _ in people],
                              [c for _, c, _ in people], rng)
    shuffled_a = {name: (cities[i], v) for i, (name, _, v) in enumerate(people)}
    countries = deranged_shuffle([ct for _, ct in CITY_COUNTRY],
                                 [ct for _, ct in CITY_COUNTRY], rng)
    shuffled_b = {i: countries[i] for i in range(24)}
    verbs = deranged_shuffle([v for _, _, v in people],
                             [v for _, _, v in people], rng)
    random_site = {name: (c, verbs[i]) for i, (name, c, _) in enumerate(people)}
    constant_b = {i: CITY_COUNTRY[0][1] for i in range(24)}
    # Memorized arm: barrio 1 sentences (no country) memorized whole.
    memorized = {f"{name} vive en {CITY_COUNTRY[c][0]} y "
                 f"{conj(VERBS[v], t, TRUE_ENDINGS)}"
                 for name, c, v in people for t in TENSES}
    # Abstention: unknown person, city missing from B, unknown city.
    b_partial = {i: ct for i, ct in b_table.items() if i % 6 != 0}
    orphan = [name for name, c, _ in people if c % 6 == 0]
    abst_cases = (
        [compose(a_table, b_table, endings, u, t) is None
         for u in UNKNOWN for t in TENSES]
        + [compose(a_table, b_partial, endings, nm, t) is None
           for nm in orphan for t in TENSES]
        + [country_of(a_table, b_table, u) is None for u in UNKNOWN])
    # Bytes: model = index tables A+B + shared lexicons + endings.
    model = {
        "lexicon_cities": [c for c, _ in CITY_COUNTRY],
        "lexicon_countries": sorted({ct for _, ct in CITY_COUNTRY}),
        "lexicon_verbs": VERBS,
        "a_person_city_verb": {nm: [c, v] for nm, c, v in people},
        "b_city_country": [sorted({ct for _, ct in CITY_COUNTRY}).index(ct)
                           for _, ct in CITY_COUNTRY],
        "endings": {f"{k[0]}|{k[1]}": v for k, v in endings.items()},
    }
    bytes_model = len(json.dumps(model, ensure_ascii=False,
                                 separators=(",", ":")).encode())
    full_table = [truth(nm, c, v, t) for nm, c, v in people for t in TENSES]
    bytes_table = len(json.dumps(full_table, ensure_ascii=False,
                                 separators=(",", ":")).encode())
    return {
        "persons": n, "sealed_n": len(sealed),
        "sealed_sentence": acc(lambda nm, t: compose(a_table, b_table, endings, nm, t)),
        "sealed_country_two_hop": sum(
            country_of(a_table, b_table, nm) == ct
            for nm, _, _, ct in sealed) / len(sealed),
        "shuffled_a": acc(lambda nm, t: compose(shuffled_a, b_table, endings, nm, t)),
        "shuffled_b": acc(lambda nm, t: compose(a_table, shuffled_b, endings, nm, t)),
        "random_site": acc(lambda nm, t: compose(random_site, b_table, endings, nm, t)),
        "constant_country": acc(lambda nm, t: compose(a_table, constant_b, endings, nm, t)),
        "memorized_table": sum(w in memorized for _, _, w, _ in sealed) / len(sealed),
        "abstention": sum(abst_cases) / len(abst_cases),
        "abstention_cases": len(abst_cases),
        "bytes_model": bytes_model, "bytes_full_table": bytes_table,
        "bytes_ratio": bytes_model / bytes_table,
        "bytes_per_person": bytes_model / n,
        "examples_sealed": [w for _, _, w, _ in sealed[:3]],
    }


def main():
    endings = learn_endings()
    scales = {str(n): run_scale(n, endings) for n in (24, 96, 384)}
    # Retention barrio 0: verb law alone, both tenses, all verbs.
    ret0 = sum(conj(v, t, endings) == conj(v, t, TRUE_ENDINGS)
               for v in VERBS for t in TENSES) / (len(VERBS) * len(TENSES))
    # Retention barrio 1: person->city sentence without country, 96 people.
    people = people_n(96)
    ret1 = 0
    for i, (name, c, v) in enumerate(people):
        tense = TENSES[(i + 1) % 2]
        got = (f"{name} vive en {CITY_COUNTRY[c][0]} y "
               f"{conj(VERBS[v], tense, endings)}")
        want = (f"{name} vive en {CITY_COUNTRY[c][0]} y "
                f"{conj(VERBS[v], tense, TRUE_ENDINGS)}")
        ret1 += got == want
    ret1 /= len(people)
    big = scales["384"]
    ratios = [scales[str(n)]["bytes_ratio"] for n in (24, 96, 384)]
    gate = {
        "sealed_sentence>=0.90_each_scale": all(
            s["sealed_sentence"] >= 0.90 for s in scales.values()),
        "sealed_country>=0.90_each_scale": all(
            s["sealed_country_two_hop"] >= 0.90 for s in scales.values()),
        "abstention>=0.90_each_scale": all(
            s["abstention"] >= 0.90 for s in scales.values()),
        "shuffled_a<=0.20": big["shuffled_a"] <= 0.20,
        "shuffled_b<=0.20": big["shuffled_b"] <= 0.20,
        "random_site<=0.20": big["random_site"] <= 0.20,
        "constant<=0.20": big["constant_country"] <= 0.20,
        "memorized<0.90": big["memorized_table"] < 0.90,
        "retention_barrio0>=0.90": ret0 >= 0.90,
        "retention_barrio1>=0.90": ret1 >= 0.90,
        "bytes<50%_full_table_384": ratios[-1] < 0.5,
        "bytes_ratio_decreasing": all(a > b for a, b in zip(ratios, ratios[1:])),
    }
    res = {
        "piece": "barrio2 composition A(person->city/verb) then "
                 "B(city->country) then barrio0 verbal law",
        "scales": scales, "retention_barrio0": ret0,
        "retention_barrio1": ret1, "gate": gate,
        "positive": all(gate.values()),
        "provenance": "keys/templates/worlds/chaining rule given and "
                      "charged in bytes; endings discovered from "
                      "episodes; facts A and B given tables",
        "surface": "Python harness; no weights; barrio2.wspl is a "
                   "checked declaration only, it does not compose",
        "limits": "closed world of names/cities/countries; generated "
                  "names at scale; typed lookup chaining is not open "
                  "language and not a general LLM",
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
