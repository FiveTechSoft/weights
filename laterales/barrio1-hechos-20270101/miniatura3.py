#!/usr/bin/env python3
"""V3 retorno y corrección: escala 96 reutilizando ciudades/verbos."""
import json, os, random
import miniatura as m
from miniatura2 import bytes_minimo

def people_n(n):
    base = m.PEOPLE
    out = []
    for i in range(n):
        name, city, verb = base[i % len(base)]
        out.append((name if i < len(base) else f"{name}{i // len(base)}",
                    base[(i * 7) % len(base)][1], base[(i * 11) % len(base)][2]))
    return out

def run(n, seed=7):
    people = people_n(n)
    facts = {name: (city, verb) for name, city, verb in people}
    endings = m.learn_endings(m.episodes_for(people))
    sealed = [(name, m.TENSES[(i + 1) % 2],
               m.truth(name, city, verb, m.TENSES[(i + 1) % 2]))
              for i, (name, city, verb) in enumerate(people)]
    def acc(fn):
        return sum(fn(nm, t) == w for nm, t, w in sealed) / len(sealed)
    rng = random.Random(seed)
    cities = [c for _, c, _ in people]; rng.shuffle(cities)
    revuelto = {name: (cities[i], verb) for i, (name, _, verb) in enumerate(people)}
    verbs = [v for _, _, v in people]; rng.shuffle(verbs)
    sitio = {name: (city, verbs[i]) for i, (name, city, _) in enumerate(people)}
    constante = {name: (people[0][1], verb) for name, _, verb in people}
    memorizadas = {m.truth(name, city, verb, m.TENSES[i % 2])
                   for i, (name, city, verb) in enumerate(people)}
    tabla = [m.truth(name, city, verb, t) for name, city, verb in people for t in m.TENSES]
    abst = sum(m.sentence(facts, endings, u, t) is None
               for u in m.UNKNOWN for t in m.TENSES) / (len(m.UNKNOWN) * 2)
    return {"personas": n, "sellado_n": len(sealed),
            "sellado": acc(lambda nm, t: m.sentence(facts, endings, nm, t)),
            "revuelto": acc(lambda nm, t: m.sentence(revuelto, endings, nm, t)),
            "sitio_aleatorio": acc(lambda nm, t: m.sentence(sitio, endings, nm, t)),
            "constante": acc(lambda nm, t: m.sentence(constante, endings, nm, t)),
            "tabla_memorizada": sum(w in memorizadas for _, _, w in sealed) / len(sealed),
            "abstencion_desconocidos": abst,
            "bytes_modelo": bytes_minimo(people, endings),
            "bytes_tabla": len(json.dumps(tabla, ensure_ascii=False,
                                           separators=(",", ":")).encode())}, endings

def main():
    scales, endings = {}, None
    for n in (6, 24, 48, 96):
        scales[str(n)], endings = run(n)
    verbs = [v for _, _, v in m.PEOPLE]
    ret = sum(m.conj(v, t, endings) == m.conj(v, t, m.ENDINGS)
              for v in verbs for t in m.TENSES) / (len(verbs) * len(m.TENSES))
    ratios = [scales[str(n)]["bytes_modelo"] / scales[str(n)]["bytes_tabla"]
              for n in (6, 24, 48, 96)]
    s96 = scales["96"]
    gate = {
        "sellado>=0.90_cada_escala": all(s["sellado"] >= 0.90 for s in scales.values()),
        "abstencion=1.00": all(s["abstencion_desconocidos"] == 1.0 for s in scales.values()),
        "revuelto<=0.20": s96["revuelto"] <= 0.20,
        "sitio<=0.20": s96["sitio_aleatorio"] <= 0.20,
        "constante<=0.20": s96["constante"] <= 0.20,
        "tabla<0.90": s96["tabla_memorizada"] < 0.90,
        "retencion_barrio0>=0.90": ret >= 0.90,
        "bytes<50%tabla_96": ratios[-1] < 0.5,
        "ratio_decreciente": all(a > b for a, b in zip(ratios, ratios[1:])),
    }
    res = {"escalas": scales, "ratios_bytes": ratios, "retencion_barrio0": ret,
           "puerta_v3": gate, "positivo": all(gate.values()),
           "v1_v2": "negativas honestas en bytes (53,6% y 63,1% a 24)",
           "limites": "mundo cerrado; nombres generados al escalar; hechos en "
                      "tabla mínima declarada; no lenguaje abierto"}
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(res, open(os.path.join(here, "results3.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
