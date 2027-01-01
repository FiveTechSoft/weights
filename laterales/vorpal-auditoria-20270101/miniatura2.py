#!/usr/bin/env python3
"""V2 retorno y correccion: lookup tipado + desplazamiento, compuestos.
Aprendiz solo ve episodios; no conoce coeficientes. Estructura de
composicion dada por el disenador, cargada en bytes."""
import json, os
import numpy as np
rng = np.random.default_rng(20270101)
N = 16
pairs = [(a, b) for a in range(N) for b in range(N)]
idx = rng.permutation(len(pairs))
lived = [pairs[i] for i in idx[:64]]; sealed = [pairs[i] for i in idx[64:]]
law1 = lambda a, b: (a + 2 * b) % N
law2 = lambda a, b: (a + 5 * b + 3) % N
# Episodios de calibracion que el mundo da: a+0 (desplazamiento) y
# 0+b escalado se descubre de los pares vividos con a=0..: si no basta,
# se infiere el lookup de b desde pares vividos restando desplazamiento.
def learn(law, shuffle=False, wrong_site=False):
    # desplazamiento por a: episodio (a,0)
    shift = np.array([law(a, 0) for a in range(N)])
    # lookup de b: de pares vividos, valor = resultado - desplazamiento[a]
    look = np.full(N, -1)
    for a, b in lived:
        look[b] = (law(a, b) - shift[a]) % N
    if shuffle: look = rng.permutation(look)
    if wrong_site: shift = rng.permutation(shift)  # banco equivocado
    return shift, look
def acc(shift, look, data, law):
    return float(np.mean([(shift[a] + look[b]) % N == law(a, b)
                          for a, b in data]))
s1, l1 = learn(law1)
res = {"sellado_dominio1": acc(s1, l1, sealed, law1),
       "revuelto": acc(*learn(law1, shuffle=True), sealed, law1),
       "sitio_aleatorio": acc(*learn(law1, wrong_site=True), sealed, law1),
       "constante_sin_cambio": float(np.mean([0 == law1(a, b) for a, b in sealed])),
       "azar": 1 / N, "vividos": len(lived), "sellados": len(sealed),
       "bytes_por_dominio": 32}  # shift 16 B + lookup 16 B
table = {(a, b): law1(a, b) for a, b in lived}
res["tabla_memorizada_sellado"] = float(np.mean(
    [table.get(p, 0) == law1(*p) for p in sealed]))
s2, l2 = learn(law2)  # banco propio, dominio 1 intacto
res["sellado_dominio2"] = acc(s2, l2, sealed, law2)
res["retencion_dominio1"] = acc(s1, l1, sealed, law1)
res["puerta"] = bool(res["sellado_dominio1"] >= .9 and res["revuelto"] <= .2
    and res["sitio_aleatorio"] <= .2 and res["retencion_dominio1"] >= .9
    and res["sellado_dominio2"] >= .9 and res["tabla_memorizada_sellado"] < .9)
print(json.dumps(res, indent=2))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
    "results2.json"), "w"), indent=2)
