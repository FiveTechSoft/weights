#!/usr/bin/env python3
"""Barrio 0: ley morfológica española descubierta de episodios + escala.
El aprendiz no conoce terminaciones: las extrae de formas vividas por
clave tipada (conjugación, persona, tiempo) y compone raíz+terminación
en combinaciones selladas. Estructura de claves dada y cargada en bytes.
"""
import json, os, random

# Regla regular declarada SOLO para generar episodios y verdad sellada;
# el aprendiz nunca la lee: descubre terminaciones de las formas vividas.
END = {
    ("ar", "pres"): ["o", "as", "a", "amos", "áis", "an"],
    ("ar", "pret"): ["é", "aste", "ó", "amos", "asteis", "aron"],
    ("er", "pres"): ["o", "es", "e", "emos", "éis", "en"],
    ("er", "pret"): ["í", "iste", "ió", "imos", "isteis", "ieron"],
    ("ir", "pres"): ["o", "es", "e", "imos", "ís", "en"],
    ("ir", "pret"): ["í", "iste", "ió", "imos", "isteis", "ieron"],
}
VERBS = ["hablar", "cantar", "mirar", "estudiar", "trabajar", "comprar",
         "preparar", "escuchar", "comer", "beber", "aprender", "correr",
         "vender", "leer", "comprender", "responder", "vivir", "escribir",
         "subir", "partir", "recibir", "decidir", "permitir", "describir"]
# leer: raíz le-, formas leo/lees... pretérito leí/leíste (acentos reales
# difieren); se excluye de la verdad usando solo verbos sin hiato.
VERBS = [v for v in VERBS if v != "leer"] + ["barrer"]
PERSONS, TENSES = range(6), ["pres", "pret"]

def truth(verb, person, tense):
    return verb[:-2] + END[(verb[-2:], tense)][person]

def split(verbs):
    lived, sealed = [], []
    for vi, v in enumerate(verbs):
        for p in PERSONS:
            for ti, t in enumerate(TENSES):
                ep = (v, p, t, truth(v, p, t))
                (sealed if (vi + p + ti) % 3 == 0 else lived).append(ep)
    return lived, sealed

def learn(lived):
    """Descubre terminación por clave desde episodios; conflicto = error."""
    bank = {}
    for v, p, t, form in lived:
        key, ending = (v[-2:], p, t), form[len(v) - 2:]
        assert bank.setdefault(key, ending) == ending, (key, ending)
    return bank

def predict(bank, v, p, t):
    e = bank.get((v[-2:], p, t))
    return None if e is None else v[:-2] + e

def acc(fn, sealed):
    return sum(fn(v, p, t) == f for v, p, t, f in sealed) / len(sealed)

def model_bytes(bank, verbs):
    obj = {"end": {"|".join(map(str, k)): v for k, v in sorted(bank.items())},
           "lex": verbs}
    return len(json.dumps(obj, ensure_ascii=False,
                          separators=(",", ":")).encode())

def table_bytes(verbs):
    obj = {f"{v}|{p}|{t}": truth(v, p, t)
           for v in verbs for p in PERSONS for t in TENSES}
    return len(json.dumps(obj, ensure_ascii=False,
                          separators=(",", ":")).encode())

def run_scale(n):
    verbs = VERBS[:n] if n <= 12 else VERBS
    # escala equilibrada: tomar n/3 de cada conjugación
    by = {c: [v for v in VERBS if v.endswith(c)] for c in ("ar", "er", "ir")}
    verbs = sum((by[c][: n // 3] for c in by), [])
    lived, sealed = split(verbs)
    bank = learn(lived)
    rng = random.Random(7)
    keys = list(bank)
    shuffled = dict(zip(keys, rng.sample([bank[k] for k in keys], len(keys))))
    perm = keys[:]; rng.shuffle(perm)
    wrong_site = {k: bank[perm[i]] for i, k in enumerate(keys)}
    table = {(v, p, t): f for v, p, t, f in lived}
    const = max(set(bank.values()), key=list(bank.values()).count)
    return {
        "verbos": len(verbs), "vividos": len(lived), "sellados": len(sealed),
        "sellado": acc(lambda v, p, t: predict(bank, v, p, t), sealed),
        "revuelto": acc(lambda v, p, t: predict(shuffled, v, p, t), sealed),
        "sitio_aleatorio": acc(lambda v, p, t: predict(wrong_site, v, p, t), sealed),
        "tabla_memorizada": acc(lambda v, p, t: table.get((v, p, t)), sealed),
        "constante": acc(lambda v, p, t: v[:-2] + const, sealed),
        "bytes_modelo": model_bytes(bank, verbs),
        "bytes_tabla": table_bytes(verbs),
    }, bank

# Barrio 2: concordancia adjetivo género x número
NOUNS = [("libro", "m"), ("casa", "f"), ("perro", "m"), ("mesa", "f"),
         ("coche", "m"), ("flor", "f"), ("niño", "m"), ("puerta", "f")]
ADJS = ["alt", "bonit", "nuev", "pequeñ"]  # raíz; flor alta (f) etc.
ADJ_END = {("m", "sg"): "o", ("f", "sg"): "a", ("m", "pl"): "os", ("f", "pl"): "as"}

def run_adj():
    eps = [(n, g, a, num, a + ADJ_END[(g, num)])
           for n, g in NOUNS for a in ADJS for num in ("sg", "pl")]
    lived = [e for i, e in enumerate(eps) if i % 3]
    sealed = [e for i, e in enumerate(eps) if not i % 3]
    bank = {}
    for n, g, a, num, form in lived:
        bank.setdefault((g, num), form[len(a):])
    ok = sum(a + bank[(g, num)] == f for n, g, a, num, f in sealed)
    return {"vividos": len(lived), "sellados": len(sealed),
            "sellado": ok / len(sealed), "claves": len(bank)}

def main():
    scales, bank24 = {}, None
    for n in (3, 6, 12, 24):
        scales[str(n)], bank = run_scale(n)
        if n == 24:
            bank24 = bank
    adj = run_adj()
    _, sealed24 = split(VERBS)
    retention = acc(lambda v, p, t: predict(bank24, v, p, t), sealed24)
    s24 = scales["24"]
    gate = {
        "sellado>=0.90": all(s["sellado"] >= 0.90 for s in scales.values()),
        "revuelto<=0.20": s24["revuelto"] <= 0.20,
        "sitio<=0.20": s24["sitio_aleatorio"] <= 0.20,
        "constante<=0.20": s24["constante"] <= 0.20,
        "tabla<0.90": s24["tabla_memorizada"] < 0.90,
        "adjetivo>=0.90": adj["sellado"] >= 0.90,
        "retencion>=0.90": retention >= 0.90,
        "bytes<50%tabla": s24["bytes_modelo"] < 0.5 * s24["bytes_tabla"],
    }
    res = {"escalas": scales, "adjetivo": adj, "retencion_verbal": retention,
           "puerta": gate, "positivo": all(gate.values()),
           "limites": "verbos regulares; estructura de claves dada y "
                      "cargada en bytes; ley en miniatura, no LLM general"}
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(res, open(os.path.join(here, "results.json"), "w",
                        encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
