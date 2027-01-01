#!/usr/bin/env python3
"""Miniatura propia: banco tipado + busqueda condicional (idea Vorpal).
Sin codigo ni pesos ajenos. Ley oculta no conocida por el aprendiz:
solo ve episodios (a,b,resultado). Pesos reescritos en forma cerrada."""
import json, os
import numpy as np
rng = np.random.default_rng(20270101)
N = 16
pairs = [(a, b) for a in range(N) for b in range(N)]
idx = rng.permutation(len(pairs))
lived = [pairs[i] for i in idx[:64]]
sealed = [pairs[i] for i in idx[64:]]
def feats(a, b, perm=None):
    x = np.zeros(33); x[a] = 1; x[16 + b] = 1; x[32] = 1
    return x[perm] if perm is not None else x
def fit(data, law, shuffle=False, perm=None):
    X = np.array([feats(a, b, perm) for a, b in data])
    y = np.array([law(a, b) for a, b in data])
    if shuffle: y = rng.permutation(y)
    Y = np.eye(N)[y]
    W = np.linalg.solve(X.T @ X + 1e-6 * np.eye(33), X.T @ Y)
    return W
def acc(W, data, law, perm=None):
    X = np.array([feats(a, b, perm) for a, b in data])
    pred = (X @ W).argmax(1)
    return float((pred == [law(a, b) for a, b in data]).mean())
law1 = lambda a, b: (a + 2 * b) % N
law2 = lambda a, b: (a + 5 * b + 3) % N
perm = rng.permutation(33)  # sitio aleatorio: escribir en bancos permutados
W1 = fit(lived, law1)
res = {
 "sellado_dominio1": acc(W1, sealed, law1),
 "revuelto": acc(fit(lived, law1, shuffle=True), sealed, law1),
 "sitio_aleatorio": acc(fit(lived, law1, perm=perm), sealed, law1),
 "constante_sin_cambio": acc(np.zeros((33, N)), sealed, law1),
 "azar": 1 / N,
}
# tabla memorizada: solo pares vividos, resto azar declarado (predice 0)
table = {(a, b): law1(a, b) for a, b in lived}
res["tabla_memorizada_sellado"] = float(np.mean(
    [table.get(p, 0) == law1(*p) for p in sealed]))
# dominio 2 en su propio banco de salida; dominio 1 no se reescribe
W2 = fit(lived, law2)
res["sellado_dominio2"] = acc(W2, sealed, law2)
res["retencion_dominio1"] = acc(W1, sealed, law1)
res["bytes_por_dominio_int8"] = 33 * N
res["vividos"] = len(lived); res["sellados"] = len(sealed)
res["puerta"] = bool(res["sellado_dominio1"] >= .9 and res["revuelto"] <= .2
    and res["sitio_aleatorio"] <= .2 and res["retencion_dominio1"] >= .9
    and res["sellado_dominio2"] >= .9 and res["tabla_memorizada_sellado"] < .9)
print(json.dumps(res, indent=2))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
    "results.json"), "w"), indent=2)
