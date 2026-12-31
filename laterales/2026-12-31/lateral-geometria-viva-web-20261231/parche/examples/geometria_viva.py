#!/usr/bin/env python3
"""Geometria viva: una figura que se organiza conforme sus pesos
aprenden. Ley oculta armonica h en {1,5,9} (simetria rotacional
orden 4); aprendiz con 24 rasgos armonicos y 48 pesos reescritos
con ridge en formula cerrada tras cada lote vivido, sin
gradientes ni maestro. Solo stdlib. Uso: --quick
"""
import json
import math
import sys

MASK = 0xFFFFFFFF


def mulberry32(a):
    state = [a & MASK]

    def rng():
        state[0] = (state[0] + 0x6D2B79F5) & MASK
        t = state[0]
        t = ((t ^ (t >> 15)) * (1 | t)) & MASK
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & MASK)) & MASK) ^ t
        return ((t ^ (t >> 14)) & MASK) / 4294967296.0

    return rng


def gauss(rng):
    u = v = 0.0
    while u == 0:
        u = rng()
    while v == 0:
        v = rng()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


TRUE_H = [(1, 1.0, 0.0), (5, 0.45, 0.7), (9, 0.18, -0.4)]
NF = 24


def true_point(t):
    x = sum(a * math.cos(h * t + f) for h, a, f in TRUE_H)
    y = sum(a * math.sin(h * t + f) for h, a, f in TRUE_H)
    return [x, y]


def features(t):
    p = []
    for h in range(1, 13):
        p += [math.cos(h * t), math.sin(h * t)]
    return p


def predict(W, t):
    p = features(t)
    return [sum(p[i] * W[i][0] for i in range(NF)),
            sum(p[i] * W[i][1] for i in range(NF))]


def solve(A, B):
    n = len(A)
    M = [row[:] + B[i][:] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        d = M[c][c]
        for j in range(c, n + 2):
            M[c][j] /= d
        for r in range(n):
            if r == c or M[r][c] == 0:
                continue
            f = M[r][c]
            for j in range(c, n + 2):
                M[r][j] -= f * M[c][j]
    return [[row[n], row[n + 1]] for row in M]


def train(n_exp, seed):
    rng, lam = mulberry32(seed), 1e-3
    A = [[0.0] * NF for _ in range(NF)]
    B = [[0.0, 0.0] for _ in range(NF)]
    for _ in range(n_exp):
        t = rng() * 2 * math.pi
        tp = true_point(t)
        y = [tp[0] + 0.01 * gauss(rng), tp[1] + 0.01 * gauss(rng)]
        p = features(t)
        for i in range(NF):
            for j in range(NF):
                A[i][j] += p[i] * p[j]
            B[i][0] += p[i] * y[0]
            B[i][1] += p[i] * y[1]
    for i in range(NF):
        A[i][i] += lam
    return solve(A, B)


def metrics(W):
    rng, ok, se, N = mulberry32(777000), 0, 0.0, 200
    for _ in range(N):
        t = rng() * 2 * math.pi
        tp, pp = true_point(t), predict(W, t)
        e = math.hypot(pp[0] - tp[0], pp[1] - tp[1])
        se += e * e
        ok += e <= 0.05
    acc, rmse = ok / N, math.sqrt(se / N)
    sse = rms = 0.0
    for k in range(N):
        t = k / N * 2 * math.pi
        a, b = predict(W, t), predict(W, t + math.pi / 2)
        sse += (b[0] + a[1]) ** 2 + (b[1] - a[0]) ** 2
        rms += a[0] ** 2 + a[1] ** 2
    rms = math.sqrt(rms / N)
    sym = 0.0 if rms < 1e-9 else max(0.0, 1 - math.sqrt(sse / N) / rms)
    nodes = [predict(W, k / 24 * 2 * math.pi) for k in range(24)]
    lens = [math.hypot(nodes[k][0] - nodes[(k + 5) % 24][0],
                       nodes[k][1] - nodes[(k + 5) % 24][1])
            for k in range(24)]
    med = sorted(lens)[12]
    rel = 0.0 if med < 1e-9 else sum(
        abs(l - lens[(k + 6) % 24]) <= 0.02 * med
        for k, l in enumerate(lens)) / 24
    energies = [sum(W[r][0] ** 2 + W[r][1] ** 2 for r in (2 * h, 2 * h + 1))
                for h in range(12)]
    tot = sum(energies)
    harm = 0 if tot < 1e-12 else sum(e > 0.01 * tot for e in energies)
    arc, prev = 0.0, predict(W, 0)
    for k in range(1, 361):
        p = predict(W, k / 360 * 2 * math.pi)
        arc += math.hypot(p[0] - prev[0], p[1] - prev[1])
        prev = p
    return {"acc": acc, "rmse": rmse, "sym": sym, "rel": rel,
            "harm": harm, "arc": arc, "org": acc * sym * rel}


def shuffled_w(W, seed):
    rng, idx = mulberry32(seed), list(range(len(W)))
    for i in range(len(idx) - 1, 0, -1):
        j = int(rng() * (i + 1))
        idx[i], idx[j] = idx[j], idx[i]
    return [W[i][:] for i in idx]


def zero_w():
    return [[0.0, 0.0] for _ in range(NF)]


def true_w():
    W = zero_w()
    for h, a, f in TRUE_H:
        W[2 * (h - 1)] = [a * math.cos(f), a * math.sin(f)]
        W[2 * (h - 1) + 1] = [-a * math.sin(f), a * math.cos(f)]
    return W


def run():
    gens, prev, out = [0, 5, 10, 20, 40, 80, 160], None, {"generations": []}
    for n in gens:
        W = zero_w() if n == 0 else train(n, 424242)
        dist = None
        if prev is not None:
            dist = math.sqrt(sum((W[i][j] - prev[i][j]) ** 2
                                 for i in range(NF) for j in range(2)))
        out["generations"].append({"n": n, **metrics(W), "dist_prev": dist})
        prev = W
        if n == 160:
            out["shuffled"] = metrics(shuffled_w(W, 99))
            out["constant"] = metrics(zero_w())
            out["base"] = metrics(true_w())
            out["final_W"] = W
    g, fin = out["generations"], out["generations"][-1]
    out["bytes"] = 96
    out["I"] = (fin["acc"] - out["shuffled"]["acc"]) / 96 * 1000
    out["gate"] = {
        "1_acc": fin["acc"] >= 0.90 and fin["acc"] - g[0]["acc"] >= 0.50,
        "2_org": fin["org"] >= 0.8 and fin["org"] > g[1]["org"],
        "3_controls": out["shuffled"]["acc"] <= fin["acc"] - 0.40
        and out["constant"]["acc"] <= 0.05,
        "4_weights_complexity": all(x["dist_prev"] > 0.001 for x in g[1:])
        and fin["harm"] >= 3,
        "secondary_rmse": fin["rmse"] <= 0.05,
    }
    return out


if __name__ == "__main__":
    if "--quick" in sys.argv:
        print(json.dumps(run(), indent=1))
    else:
        r = run()
        for g in r["generations"]:
            print(f"n={g['n']:3d} acierto={g['acc']:.3f} "
                  f"simetria={g['sym']:.3f} relaciones={g['rel']:.3f} "
                  f"organizacion={g['org']:.3f}")
        print("puerta:", r["gate"], "I=", round(r["I"], 1), "bytes=96")
