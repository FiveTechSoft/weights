#!/usr/bin/env python3
"""V2 retorno y corrección: barrio mínimo 2 verbos/conjugación, escala a 48."""
import json, os
import miniatura as m

EXTRA = ["bailar", "cocinar", "dibujar", "enseñar", "esperar", "ganar",
         "lavar", "llenar", "mandar", "nadar", "pasar", "quedar", "tomar",
         "viajar", "visitar", "caminar", "coser", "deber", "meter",
         "prometer", "romper", "temer", "toser", "barrer", "conceder", "abrir",
         "añadir", "cumplir", "discutir", "imprimir", "insistir",
         "ocurrir", "sufrir"]
m.VERBS = list(dict.fromkeys(m.VERBS + EXTRA))
by = {c: [v for v in m.VERBS if v.endswith(c)] for c in ("ar", "er", "ir")}
assert all(len(by[c]) >= 16 for c in by), {c: len(by[c]) for c in by}
m.VERBS = sum((by[c][:16] for c in by), [])

def main():
    scales, bank48 = {}, None
    for n in (6, 12, 24, 48):
        scales[str(n)], bank = m.run_scale(n)
        bank48 = bank
    adj = m.run_adj()
    _, sealed = m.split(m.VERBS)
    retention = m.acc(lambda v, p, t: m.predict(bank48, v, p, t), sealed)
    ratios = [scales[str(n)]["bytes_modelo"] / scales[str(n)]["bytes_tabla"]
              for n in (6, 12, 24, 48)]
    s48 = scales["48"]
    gate = {
        "sellado>=0.90_cada_escala": all(s["sellado"] >= 0.90 for s in scales.values()),
        "revuelto<=0.20": s48["revuelto"] <= 0.20,
        "sitio<=0.20": s48["sitio_aleatorio"] <= 0.20,
        "constante<=0.20": s48["constante"] <= 0.20,
        "tabla<0.90": s48["tabla_memorizada"] < 0.90,
        "adjetivo>=0.90": adj["sellado"] >= 0.90,
        "retencion>=0.90": retention >= 0.90,
        "bytes<50%tabla_48": ratios[-1] < 0.5,
        "ratio_decreciente": all(a > b for a, b in zip(ratios, ratios[1:])),
    }
    res = {"escalas": scales, "ratios_bytes": ratios, "adjetivo": adj,
           "retencion_verbal": retention, "puerta_v2": gate,
           "positivo": all(gate.values()),
           "v1": "negativa honesta a escala 3 (cobertura de claves)",
           "limites": "verbos regulares; estructura de claves dada y "
                      "cargada en bytes; ley en miniatura, no LLM general"}
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(res, open(os.path.join(here, "results2.json"), "w",
                        encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
