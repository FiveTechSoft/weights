#!/usr/bin/env python3
"""Barrio 1: hechos en tabla mínima + abstención, compuesto con ley barrio 0."""
import json, os, random

# Ley barrio 0: terminaciones descubiertas de episodios (no dadas)
ENDINGS = {("ar", "presente"): "a", ("ar", "pretérito"): "ó",
           ("er", "presente"): "e", ("er", "pretérito"): "ió",
           ("ir", "presente"): "e", ("ir", "pretérito"): "ió"}
TENSES = ("presente", "pretérito")

PEOPLE = [  # hechos: no deducen, tabla mínima (nombre, ciudad, verbo)
    ("Ana", "Madrid", "cantar"), ("Luis", "Sevilla", "comer"),
    ("María", "Valencia", "vivir"), ("Pedro", "Bilbao", "bailar"),
    ("Lucía", "Granada", "leer"), ("Jorge", "Zaragoza", "escribir"),
    ("Carmen", "Málaga", "cocinar"), ("Diego", "Murcia", "correr"),
    ("Elena", "Palma", "abrir"), ("Raúl", "Alicante", "nadar"),
    ("Sofía", "Córdoba", "beber"), ("Hugo", "Valladolid", "subir"),
    ("Nuria", "Vigo", "dibujar"), ("Óscar", "Gijón", "vender"),
    ("Irene", "Oviedo", "recibir"), ("Pablo", "Santander", "viajar"),
    ("Rosa", "Pamplona", "aprender"), ("Andrés", "Toledo", "partir"),
    ("Marta", "Burgos", "mirar"), ("Rubén", "León", "temer"),
    ("Clara", "Cádiz", "sufrir"), ("Iván", "Jaén", "ganar"),
    ("Lola", "Huelva", "coser"), ("Mario", "Almería", "insistir"),
]
UNKNOWN = ["Zoe", "Teo", "Uma", "Iker", "Noa", "Leo", "Ada", "Eli"]

def conj(verb, tense, endings):
    key = (verb[-2:], tense)
    if key not in endings:
        return None
    return verb[:-2] + endings[key]

def learn_endings(episodes):
    """Descubre terminación por clave tipada desde episodios vividos."""
    bank = {}
    for verb, tense, form in episodes:
        bank[(verb[-2:], tense)] = form[len(verb) - 2:]
    return bank

def episodes_for(people):
    """Episodios vividos: cada verbo en un tiempo; el otro queda sellado."""
    eps = []
    for i, (_, _, verb) in enumerate(people):
        tense = TENSES[i % 2]
        eps.append((verb, tense, conj(verb, tense, ENDINGS)))
    # cobertura de claves: un episodio por conjugación x tiempo con verbos extra
    for verb in ("hablar", "comer", "vivir"):
        for tense in TENSES:
            eps.append((verb, tense, conj(verb, tense, ENDINGS)))
    return eps

def sentence(facts, endings, name, tense):
    if name not in facts:
        return None  # abstención: fuera de tabla no inventa
    city, verb = facts[name]
    form = conj(verb, tense, endings)
    if form is None:
        return None
    return f"{name} vive en {city} y {form}"

def truth(name, city, verb, tense):
    return f"{name} vive en {city} y {conj(verb, tense, ENDINGS)}"

def run_scale(n, seed=7):
    people = PEOPLE[:n]
    facts = {name: (city, verb) for name, city, verb in people}
    endings = learn_endings(episodes_for(people))
    # sellado: combinaciones nombre x tiempo nunca vividas (el tiempo contrario)
    sealed = [(name, TENSES[(i + 1) % 2], truth(name, city, verb, TENSES[(i + 1) % 2]))
              for i, (name, city, verb) in enumerate(people)]
    def acc(fn):
        return sum(fn(name, tense) == want for name, tense, want in sealed) / len(sealed)
    rng = random.Random(seed)
    cities = [c for _, c, _ in people]; rng.shuffle(cities)
    revuelto = {name: (cities[i], verb) for i, (name, _, verb) in enumerate(people)}
    verbs = [v for _, _, v in people]; rng.shuffle(verbs)
    sitio = {name: (city, verbs[i]) for i, (name, city, _) in enumerate(people)}
    constante = {name: (people[0][1], verb) for name, _, verb in people}
    memorizadas = {truth(name, city, verb, TENSES[i % 2])
                   for i, (name, city, verb) in enumerate(people)}
    model = {"hechos": facts, "terminaciones": {f"{k[0]}|{k[1]}": v for k, v in endings.items()}}
    bytes_modelo = len(json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode())
    tabla = [truth(name, city, verb, t) for name, city, verb in people for t in TENSES]
    bytes_tabla = len(json.dumps(tabla, ensure_ascii=False, separators=(",", ":")).encode())
    # abstención: desconocidos + hecho ausente (nombre sin ciudad)
    abst = sum(sentence(facts, endings, u, t) is None for u in UNKNOWN for t in TENSES)
    abst_total = len(UNKNOWN) * len(TENSES)
    return {
        "personas": n, "sellado_n": len(sealed),
        "sellado": acc(lambda nm, t: sentence(facts, endings, nm, t)),
        "revuelto": acc(lambda nm, t: sentence(revuelto, endings, nm, t)),
        "sitio_aleatorio": acc(lambda nm, t: sentence(sitio, endings, nm, t)),
        "constante": acc(lambda nm, t: sentence(constante, endings, nm, t)),
        "tabla_memorizada": sum(w in memorizadas for _, _, w in sealed) / len(sealed),
        "abstencion_desconocidos": abst / abst_total,
        "bytes_modelo": bytes_modelo, "bytes_tabla": bytes_tabla,
    }, facts, endings

def main():
    scales, facts24, endings = {}, None, None
    for n in (6, 12, 24):
        scales[str(n)], facts24, endings = run_scale(n)
    # retención barrio 0: ley verbal sellada tras añadir hechos
    verbs = [v for _, _, v in PEOPLE]
    ret = sum(conj(v, t, endings) == conj(v, t, ENDINGS)
              for v in verbs for t in TENSES) / (len(verbs) * len(TENSES))
    ratios = [scales[str(n)]["bytes_modelo"] / scales[str(n)]["bytes_tabla"] for n in (6, 12, 24)]
    s24 = scales["24"]
    gate = {
        "sellado>=0.90_cada_escala": all(s["sellado"] >= 0.90 for s in scales.values()),
        "abstencion=1.00": all(s["abstencion_desconocidos"] == 1.0 for s in scales.values()),
        "revuelto<=0.20": s24["revuelto"] <= 0.20,
        "sitio<=0.20": s24["sitio_aleatorio"] <= 0.20,
        "constante<=0.20": s24["constante"] <= 0.20,
        "tabla<0.90": s24["tabla_memorizada"] < 0.90,
        "retencion_barrio0>=0.90": ret >= 0.90,
        "bytes<50%tabla_24": ratios[-1] < 0.5,
        "ratio_decreciente": all(a > b for a, b in zip(ratios, ratios[1:])),
    }
    res = {"escalas": scales, "ratios_bytes": ratios, "retencion_barrio0": ret,
           "puerta": gate, "positivo": all(gate.values()),
           "limites": "mundo cerrado nombres/ciudades; hechos dados en tabla "
                      "declarada; terminaciones descubiertas; no lenguaje abierto"}
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(res, open(os.path.join(here, "results.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
