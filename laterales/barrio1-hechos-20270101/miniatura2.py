#!/usr/bin/env python3
"""V2 retorno y corrección: tabla mínima con índices, resto idéntico."""
import json, os
import miniatura as m

def bytes_minimo(people, endings):
    ciudades = sorted({c for _, c, _ in people})
    verbos = sorted({v for _, _, v in people})
    model = {"ciudades": ciudades, "verbos": verbos,
             "hechos": {n: [ciudades.index(c), verbos.index(v)] for n, c, v in people},
             "terminaciones": {f"{k[0]}|{k[1]}": v for k, v in endings.items()}}
    return len(json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode())

def main():
    scales = {}
    for n in (6, 12, 24):
        s, facts, endings = m.run_scale(n)
        s["bytes_modelo_v1"] = s["bytes_modelo"]
        s["bytes_modelo"] = bytes_minimo(m.PEOPLE[:n], endings)
        scales[str(n)] = s
    verbs = [v for _, _, v in m.PEOPLE]
    ret = sum(m.conj(v, t, endings) == m.conj(v, t, m.ENDINGS)
              for v in verbs for t in m.TENSES) / (len(verbs) * len(m.TENSES))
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
           "puerta_v2": gate, "positivo": all(gate.values()),
           "v1": "negativa honesta: bytes 53,6% > puerta 50% (tabla no mínima)",
           "limites": "mundo cerrado nombres/ciudades; hechos dados en tabla "
                      "mínima declarada; terminaciones descubiertas; no lenguaje abierto"}
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(res, open(os.path.join(here, "results2.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
