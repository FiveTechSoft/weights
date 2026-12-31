#!/usr/bin/env python3
"""Pilotos por categoria (movilidad, logistica, agro, gaming).

Uso: python3 examples/pilotos_categorias.py --quick
Espejo Python exacto del nucleo JS de las paginas piloto.

Datos simulados declarados. Vida 240 episodios, ridge cerrado
tras cada lote de 20, sellado 120 nunca vividos, controles
revuelto/constante/base a igual coste (14 bytes float16).
"""
import json, math, os, time

PILOTOS = {
 "movilidad": dict(verdad=[0.34,0.16,0.14,0.18,0.22,0.08], sesgo=-0.10, semilla=1101),
 "logistica": dict(verdad=[0.30,0.24,-0.26,0.14,0.18,0.08], sesgo=0.12, semilla=2202),
 "agro": dict(verdad=[0.24,-0.22,0.20,0.10,0.28,0.16], sesgo=0.02, semilla=3303),
 "gaming": dict(verdad=[0.26,0.12,0.24,0.16,-0.14,0.18], sesgo=0.04, semilla=4404),
}

def mulberry32(a):
    state = [a & 0xFFFFFFFF]
    def rng():
        state[0] = (state[0] + 0x6D2B79F5) & 0xFFFFFFFF
        a_ = state[0]
        t = ((a_ ^ (a_ >> 15)) * (1 | a_)) & 0xFFFFFFFF
        # JS: t = t + Math.imul(t^t>>>7, 61|t) ^ t
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & 0xFFFFFFFF))
             & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
    return rng

def clip(v): return max(0.0, min(1.0, v))

def episodio(cfg, rng):
    x = [rng() for _ in range(6)]
    y = cfg["sesgo"] + sum(cfg["verdad"][i]*x[i] for i in range(6))
    y += (rng() - 0.5) * 0.06
    return {"x": x, "y": clip(y)}

def ridge(datos, lam=0.001):
    n = 7
    A = [[0.0]*n for _ in range(n)]; b = [0.0]*n
    for d in datos:
        v = d["x"] + [1.0]
        for i in range(n):
            b[i] += v[i]*d["y"]
            for j in range(n): A[i][j] += v[i]*v[j]
    for i in range(n): A[i][i] += lam
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(A[k][i]))
        A[i], A[p] = A[p], A[i]; b[i], b[p] = b[p], b[i]
        for k in range(i+1, n):
            f = A[k][i]/A[i][i]
            for j in range(i, n): A[k][j] -= f*A[i][j]
            b[k] -= f*b[i]
    w = [0.0]*n
    for i in range(n-1, -1, -1):
        w[i] = (b[i] - sum(A[i][j]*w[j] for j in range(i+1, n)))/A[i][i]
    return w

def predecir(w, x): return clip(w[6] + sum(w[i]*x[i] for i in range(6)))

def metricas(w, datos):
    media = sum(d["y"] for d in datos)/len(datos)
    ss = sum((d["y"]-media)**2 for d in datos)
    se = sum((d["y"]-predecir(w, d["x"]))**2 for d in datos)
    ae = sum(abs(d["y"]-predecir(w, d["x"])) for d in datos)
    return {"r2": 1-se/ss, "mae": ae/len(datos)}

def correr(clave):
    cfg = PILOTOS[clave]; rng = mulberry32(cfg["semilla"])
    vida, w, prev, dist = [], [0.0]*7, None, 0.0
    for i in range(240):
        vida.append(episodio(cfg, rng))
        if (i+1) % 20 == 0:
            w = ridge(vida)
            if prev: dist = max(dist, math.sqrt(sum((w[j]-prev[j])**2 for j in range(7))))
            prev = w[:]
    rng_s = mulberry32(cfg["semilla"] + 100000)
    sellado = [episodio(cfg, rng_s) for _ in range(120)]
    rev = w[1:6] + [w[0], w[6]]
    media = sum(d["y"] for d in vida)/len(vida)
    return {"clave": clave, "pesos": w, "revuelto": rev,
            "distancia_lotes": dist,
            "aprendiz": metricas(w, sellado),
            "revuelto_m": metricas(rev, sellado),
            "constante": metricas([0.0]*7, sellado),
            "base": metricas([0,0,0,0,0,0,media], sellado),
            "bytes": 14}

if __name__ == "__main__":
    t0 = time.time()
    out = {k: correr(k) for k in PILOTOS}
    for k, r in out.items():
        r["I"] = (r["aprendiz"]["r2"] - r["revuelto_m"]["r2"])/14*1000
        print(k, "R2 %.4f MAE %.4f rev %.4f const %.4f base %.4f I %.1f"
              % (r["aprendiz"]["r2"], r["aprendiz"]["mae"],
                 r["revuelto_m"]["r2"], r["constante"]["r2"],
                 r["base"]["r2"], r["I"]))
    out["_cpu_seconds"] = time.time() - t0
    here = os.path.dirname(os.path.abspath(__file__))
    if "--quick" not in __import__("sys").argv:
        with open(os.path.join(here, "results.json"), "w") as f:
            json.dump(out, f, indent=2)
