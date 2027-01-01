#!/usr/bin/env python3
"""Miniatura propia TanPC/DeltaPC: predictive coding local en red profunda.

Idea (Forasassi, Qi y Salvatori, arXiv:2612.49276): cada capa predice a la
siguiente y el error viaja solo entre vecinos; equilibrar el peso de cada
error por la amplificacion acumulada, heavy-ball en el asentamiento y
guardar el delta separado de la actividad hacen que el asentamiento
converja en profundidad y aproxime el gradiente de backprop.

Aqui: red tanh 12 capas ancho 16 ganancia 1,4, maestro oculto 3 capas.
Brazos: backprop oraculo, PC equilibrado, PC ingenuo, revuelto, placebo
igual norma, constante. Sellado: 512 casos nunca vividos.
Sin codigo ajeno; implementacion propia en numpy.
"""
import json
import os

import numpy as np

L, D, ALPHA = 12, 16, 1.4
SETTLE_STEPS = 60
TRAIN_STEPS, LR, BATCH = 150, 3.0, 64


def make(seed, layers, alpha=ALPHA):
    rng = np.random.default_rng(seed)
    Ws = np.empty((layers, D, D))
    bs = rng.normal(scale=0.1, size=(layers, D))
    for l in range(layers):
        q, _ = np.linalg.qr(rng.normal(size=(D, D)))
        Ws[l] = alpha * q
    return Ws, bs


def fwd(Ws, bs, X):
    hs = [X]
    h = X
    for W, b in zip(Ws, bs):
        h = np.tanh(h @ W.T + b)
        hs.append(h)
    return np.array(hs)


def bp_grad(Ws, bs, X, Y):
    hs = fwd(Ws, bs, X)
    delta = (hs[-1] - Y) * 2 / (len(X) * D) * (1 - hs[-1] ** 2)
    grads = np.empty_like(Ws)
    for l in reversed(range(len(Ws))):
        grads[l] = delta.T @ hs[l]
        if l > 0:
            delta = (delta @ Ws[l]) * (1 - hs[l] ** 2)
    return grads


def pc_grad(Ws, bs, X, Y, mode, steps=SETTLE_STEPS, beta=1e-3, merged=False):
    """Gradiente estimado solo con mensajes entre capas vecinas.

    Energia: 0,5 * sum_l pi_l ||delta_l - J_l delta_{l-1}||^2
             + beta * e_L . delta_L,  e_L = dPerdida/dh_L.
    En el equilibrio pi_l * eps_l = -beta * dPerdida/dh_l.
    mode='equi': pi_l = 1/amplificacion_acumulada^2 (normas espectrales
    locales), heavy-ball y paso por capa eta/pi_l.
    mode='naive': pi_l = 1, descenso simple, paso global estable.
    merged=True suma el delta a la actividad en float32 cada paso
    (ablacion de redondeo); separado lo guarda aparte (TanPC-like).
    """
    hs = fwd(Ws, bs, X)
    layers, n = len(Ws), len(X)
    e_out = (hs[-1] - Y) * 2 / (n * D)
    gains = np.array([np.linalg.norm(W, 2) for W in Ws])
    if mode == "naive":
        pi = np.ones(layers)
        mu = 0.0
        eta = np.full(layers, 0.2 / (1 + gains.max() ** 2))
    else:
        pref = np.cumprod(np.maximum(gains, 1.0))
        pi = 1.0 / pref ** 2
        mu = 0.9 if mode == "equi" else 0.0
        eta = 0.2 / pi
    deriv = 1 - hs[1:] ** 2
    ds = np.zeros((layers, n, D))
    vs = np.zeros_like(ds)
    for _ in range(steps):
        prev = np.zeros_like(ds)
        prev[1:] = ds[:-1]
        eps = ds - deriv * np.einsum("lij,lnj->lni", Ws, prev)
        g = pi[:, None, None] * eps
        msg = np.zeros_like(ds)
        msg[:-1] = np.einsum(
            "lij,lni->lnj", Ws[1:], (pi[1:, None, None] * eps[1:]) * deriv[1:]
        )
        g = g - msg
        g[-1] += beta * e_out
        vs = mu * vs - eta[:, None, None] * g
        ds = ds + vs
        if merged:
            ds = (hs[1:] + ds).astype(np.float32).astype(np.float64) - hs[1:]
    prev = np.zeros_like(ds)
    prev[1:] = ds[:-1]
    eps = ds - deriv * np.einsum("lij,lnj->lni", Ws, prev)
    return np.einsum(
        "lni,lnj->lij", (-(pi[:, None, None] * eps / beta)) * deriv, hs[:-1]
    )


def cos(a, b):
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def train(mode, seed=1):
    Ws, bs = make(seed, L)
    Ws = Ws.copy()
    Wt, bt = make(3, 3, alpha=1.0)
    rng = np.random.default_rng(10)
    x_sealed = rng.normal(size=(512, D))
    y_sealed = fwd(Wt, bt, x_sealed)[-1]

    def sealed_loss():
        return float(np.mean((fwd(Ws, bs, x_sealed)[-1] - y_sealed) ** 2))

    start = sealed_loss()
    zero_baseline = float(np.mean(y_sealed ** 2))
    for _ in range(TRAIN_STEPS):
        X = rng.normal(size=(BATCH, D))
        Y = fwd(Wt, bt, X)[-1]
        if mode == "bp":
            grad = bp_grad(Ws, bs, X, Y)
        elif mode in ("equi", "naive"):
            grad = pc_grad(Ws, bs, X, Y, mode)
        elif mode == "revuelto":
            grad = pc_grad(Ws, bs, X, Y[rng.permutation(len(Y))], "equi")
        elif mode == "placebo":
            grad = bp_grad(Ws, bs, X, Y)
            rand = rng.normal(size=Ws.shape)
            grad = rand * np.linalg.norm(grad) / np.linalg.norm(rand)
        else:  # constante
            grad = np.zeros_like(Ws)
        Ws -= LR * grad
    return start, sealed_loss(), zero_baseline


def main():
    Wt, bt = make(3, 3, alpha=1.0)
    direction = []
    for seed in range(5):
        Ws, bs = make(seed, L)
        rng = np.random.default_rng(100 + seed)
        X = rng.normal(size=(BATCH, D))
        Y = fwd(Wt, bt, X)[-1]
        exact = bp_grad(Ws, bs, X, Y)
        direction.append(
            {
                "seed": seed,
                "cos_equi": cos(pc_grad(Ws, bs, X, Y, "equi"), exact),
                "cos_naive": cos(pc_grad(Ws, bs, X, Y, "naive"), exact),
                "cos_equi_gd": cos(pc_grad(Ws, bs, X, Y, "equi-gd"), exact),
                "cos_merged_beta1e-6": cos(
                    pc_grad(Ws, bs, X, Y, "equi", beta=1e-6, merged=True), exact
                ),
                "cos_separate_beta1e-6": cos(
                    pc_grad(Ws, bs, X, Y, "equi", beta=1e-6), exact
                ),
            }
        )
    arms = {}
    for mode in ("bp", "equi", "naive", "revuelto", "placebo", "constante"):
        start, end, zero = train(mode)
        arms[mode] = {"sealed_start": start, "sealed_end": end, "zero": zero}
    med = lambda k: float(np.median([d[k] for d in direction]))
    gate = {
        "cos_equi>=0.95": med("cos_equi") >= 0.95,
        "cos_naive<=0.70": med("cos_naive") <= 0.70,
        "equi_baja>=30%": arms["equi"]["sealed_end"] <= 0.70 * arms["equi"]["sealed_start"],
        "equi<=1.5x_bp": arms["equi"]["sealed_end"] <= 1.5 * arms["bp"]["sealed_end"],
        "controles_no_bajan>5%": all(
            arms[m]["sealed_end"] >= 0.95 * arms[m]["sealed_start"]
            for m in ("revuelto", "placebo", "constante")
        ),
    }
    results = {
        "direction_median": {k: med(k) for k in direction[0] if k != "seed"},
        "direction_per_seed": direction,
        "arms": arms,
        "gate": gate,
        "gate_pass": all(gate.values()),
        "bytes_weights_int8": int(L * D * D + L * D),
        "bytes_structure_declared": int(L * 8),  # pi por capa, float64
        "settle_steps_per_update": SETTLE_STEPS,
        "train_steps": TRAIN_STEPS,
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
