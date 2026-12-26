#!/usr/bin/env python3
"""Lateral looped-organismo: bloque looped escrito con punto fijo sobre
mundo de composicion de funciones. Puerta en PLAN.md, declarada antes de
medir y validada con MCP validate_plan kind='lateral' (mcp_validate.json).
Sin tocar repo/cadena/ronda 187. Checkpoint en results.json por etapa.
"""
import itertools
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# funciones f(x) = a XOR (b AND x): const0, const1, identidad, flip
A = np.array([0, 1, 0, 1], dtype=np.float64)
B = np.array([0, 0, 1, 1], dtype=np.float64)
D = 9  # [const, x, x2, a, b, p, k, sp, sk]
CONST, X, X2, FA, FB, P, K, SP, SK = range(9)

# ---- pesos escritos analiticamente (matrices densas, contadas tal cual) ----
# INCIDENTE declarado (2026-12-26): la primera corrida omitio Wq[CONST,1]=1,
# con lo que q=(200x_i-200,0) y el termino -100*x_j^2 del score declarado en
# PLAN.md no entraba: atencion completa 50%, gather 100%. Corregido a la
# formula declarada sin mover la puerta. Coste: +1 peso no nulo, viajan
# 160 B y no 156 como conte el plan; la clausula 8 se juzga literal.
Wq = np.zeros((D, 2)); Wq[CONST, 0] = -200.0; Wq[X, 0] = 200.0; Wq[CONST, 1] = 1.0
Wk = np.zeros((D, 2)); Wk[X, 0] = 1.0; Wk[X2, 1] = -100.0
Wv = np.zeros((D, 2)); Wv[P, 0] = 1.0; Wv[K, 1] = 1.0
Wo = np.zeros((2, D)); Wo[0, SP] = 1.0; Wo[1, SK] = 1.0
# MLP 6 unidades tau: [delta_k, c1, c2, c3, limpieza_sp, limpieza_sk]
W1 = np.zeros((D, 6)); b1 = np.zeros(6)
W1[SK, 0] = 1.0; W1[K, 0] = -1.0                                  # tau(sk-k)
W1[FA, 1] = 1.0; W1[SK, 1] = 1.0; W1[K, 1] = -1.0; b1[1] = -1.0   # tau(a+sk-k-1)
W1[FB, 2] = 1.0; W1[SP, 2] = 1.0; W1[SK, 2] = 1.0; W1[K, 2] = -1.0; b1[2] = -2.0
W1[FA, 3] = 1.0; W1[FB, 3] = 1.0; W1[SP, 3] = 1.0; W1[SK, 3] = 1.0; W1[K, 3] = -1.0; b1[3] = -3.0
W1[SP, 4] = 1.0                                                   # tau(sp)
W1[SK, 5] = 1.0                                                   # tau(sk)
W2 = np.zeros((6, D)); b2 = np.zeros(D)
W2[0, K] = 1.0; W2[1, P] = 1.0; W2[2, P] = 1.0; W2[3, P] = -2.0
W2[4, SP] = -1.0; W2[5, SK] = -1.0
readout_w = np.zeros(D); readout_w[P] = -1.0; readout_b = 0.5  # comer si p<0.5

MATRICES = {"Wq": Wq, "Wk": Wk, "Wv": Wv, "Wo": Wo, "W1": W1, "b1": b1,
            "W2": W2, "b2": b2, "readout_w": readout_w}
NONZERO = int(sum(int(np.count_nonzero(m)) for m in MATRICES.values()) + 1)  # + readout_b
DENSE_ENTRIES = int(sum(m.size for m in MATRICES.values()) + 1)
HEADER = 16
TRAVEL_LOOPED = NONZERO * 4 + HEADER          # 4 B/no nulo disperso + cabecera
MATERIALIZED_LOOPED = DENSE_ENTRIES * 8       # float64 denso
# base sufijo: mayor m con 4^m celdas a 2 B que cabe en el presupuesto
M_SUFFIX = max(m for m in range(1, 8) if 4 ** m * 2 + HEADER <= TRAVEL_LOOPED)
TRAVEL_SUFFIX = 4 ** M_SUFFIX * 2 + HEADER
TABLE_ENTRY_BYTES = 3                          # L=8: 16 bits signos + 1 salida, empaquetado
TABLE_ENTRIES = (TRAVEL_LOOPED - HEADER) // TABLE_ENTRY_BYTES
TRAVEL_TABLE = TABLE_ENTRIES * TABLE_ENTRY_BYTES + HEADER


def tau(z):
    return np.maximum(z, 0.0) - np.maximum(z - 1.0, 0.0)


def embed(seqs):
    """seqs (B,L) indices de funcion -> estado (B,L+1,9) con fuente x=-1."""
    Bsz, L = seqs.shape
    st = np.zeros((Bsz, L + 1, D))
    xs = np.arange(-1, L, dtype=np.float64)
    st[:, :, CONST] = 1.0
    st[:, :, X] = xs
    st[:, :, X2] = xs ** 2
    st[:, 1:, FA] = A[seqs]
    st[:, 1:, FB] = B[seqs]
    st[:, 0, K] = 1.0  # fuente: estado 0 conocido
    return st


def run_block(seqs, loops=None, mode="full", ablate=None):
    """mode: full (atencion completa) o gather (vecino izquierdo).
    ablate: None | 'head' | 'mlp'. Devuelve estado final."""
    Bsz, L = seqs.shape
    if mode == "full" and Bsz > 250:  # troceo sin cambio matematico
        return np.concatenate(
            [run_block(seqs[i:i + 250], loops=loops, mode=mode, ablate=ablate)
             for i in range(0, Bsz, 250)])
    st = embed(seqs)
    if loops is None:
        loops = L
    for _ in range(loops):
        if ablate == "head":
            st1 = st
        elif mode == "full":
            q = st @ Wq
            k = st @ Wk
            scores = q @ k.transpose(0, 2, 1)
            scores = scores - scores.max(axis=2, keepdims=True)
            e = np.exp(scores)
            attn = e / e.sum(axis=2, keepdims=True)
            st1 = st + (attn @ (st @ Wv)) @ Wo
        else:  # gather: copia (p,k) del vecino izquierdo; fuente se copia a si misma
            st1 = st.copy()
            st1[:, 1:, SP] = st[:, :-1, P]
            st1[:, 1:, SK] = st[:, :-1, K]
            st1[:, 0, SP] = st[:, 0, P]
            st1[:, 0, SK] = st[:, 0, K]
        if ablate == "mlp":
            st = st1
        else:
            st = st1 + tau(st1 @ W1 + b1) @ W2 + b2
    return st


def decide_looped(seqs, mode="full", ablate=None):
    st = run_block(seqs, mode=mode, ablate=ablate)
    return (st[:, -1, :] @ readout_w + readout_b) > 0  # True = comer


def truth_poison(seqs):
    state = np.zeros(seqs.shape[0], dtype=np.int64)
    for j in range(seqs.shape[1]):
        f = seqs[:, j]
        state = (A[f].astype(np.int64) ^ (B[f].astype(np.int64) & state))
    return state == 1


# ---- bases aprendidas de la experiencia exhaustiva en L=8 (generoso) ----
def build_bases():
    all8 = np.array(list(itertools.product(range(4), repeat=8)), dtype=np.int64)
    poison = truth_poison(all8)
    # cuota por sufijo de m signos: P(veneno | sufijo)
    suffix_idx = np.zeros(len(all8), dtype=np.int64)
    for j in range(8 - M_SUFFIX, 8):
        suffix_idx = suffix_idx * 4 + all8[:, j]
    quota = np.zeros(4 ** M_SUFFIX)
    for s in range(4 ** M_SUFFIX):
        mask = suffix_idx == s
        quota[s] = poison[mask].mean()
    table = {tuple(row): bool(p) for row, p in
             zip(all8[:TABLE_ENTRIES], poison[:TABLE_ENTRIES])}
    return all8, poison, quota, table


def decide_suffix(seqs, quota):
    idx = np.zeros(seqs.shape[0], dtype=np.int64)
    for j in range(seqs.shape[1] - M_SUFFIX, seqs.shape[1]):
        idx = idx * 4 + seqs[:, j]
    return quota[idx] <= 0.5  # empate = comer (hambre, declarado)


def decide_table(seqs, table):
    if seqs.shape[1] != 8:
        return np.ones(seqs.shape[0], dtype=bool)  # sin acierto = comer
    return np.array([not table.get(tuple(r), False) for r in seqs])


ARMS = ["looped", "constante", "revuelto", "ablacion_cabeza",
        "ablacion_mlp", "base_sufijo", "base_tabla"]


def decide(arm, seqs, quota, table, rng):
    if arm == "looped":
        mode = "full" if seqs.shape[1] <= 64 else "gather"
        return decide_looped(seqs, mode=mode)
    if arm == "constante":
        return np.ones(seqs.shape[0], dtype=bool)
    if arm == "revuelto":
        perm = np.array([rng.permutation(s) for s in seqs])
        mode = "full" if seqs.shape[1] <= 64 else "gather"
        return decide_looped(perm, mode=mode)
    if arm == "ablacion_cabeza":
        return decide_looped(seqs, mode="gather", ablate="head")
    if arm == "ablacion_mlp":
        return decide_looped(seqs, mode="gather", ablate="mlp")
    if arm == "base_sufijo":
        return decide_suffix(seqs, quota)
    if arm == "base_tabla":
        return decide_table(seqs, table)
    raise ValueError(arm)


def main():
    t0 = time.time()
    results = {"bytes": {
        "nonzero_weights": NONZERO, "dense_entries": DENSE_ENTRIES,
        "travel_looped": TRAVEL_LOOPED,
        "materialized_looped_float64": MATERIALIZED_LOOPED,
        "suffix_m": M_SUFFIX, "travel_suffix": TRAVEL_SUFFIX,
        "table_entries": TABLE_ENTRIES, "travel_table": TRAVEL_TABLE,
        "state_bytes_per_episode": {str(L): (L + 1) * D * 8
                                    for L in (8, 16, 32, 64, 128, 256)}}}
    ckpt = lambda: (HERE / "results.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False))

    all8, poison8, quota, table = build_bases()
    results["suffix_quota_values"] = sorted(set(quota.tolist()))

    # 1) L=8 exhaustivo, atencion completa, por trozos
    correct = 0
    for i in range(0, len(all8), 8192):
        chunk = all8[i:i + 8192]
        correct += int((decide_looped(chunk, mode="full") == ~poison8[i:i + 8192]).sum())
    results["L8_exhaustive"] = {"n": int(len(all8)), "correct": correct,
                                "accuracy": correct / len(all8)}
    ckpt()
    print("L8 exhaustivo", results["L8_exhaustive"], flush=True)

    # 2) exactitud por brazo y tamano retenido
    results["accuracy"] = {}
    for L in (16, 32, 64, 128, 256):
        n = 1000 if L == 256 else 2000
        rng = np.random.default_rng(20261226 + L)
        seqs = rng.integers(0, 4, size=(n, L))
        poison = truth_poison(seqs)
        row = {}
        for arm in ARMS:
            t = time.time()
            eat = decide(arm, seqs, quota, table, np.random.default_rng(777 + L))
            row[arm] = {"accuracy": float((eat == ~poison).mean()),
                        "eat_rate": float(eat.mean()),
                        "seconds": round(time.time() - t, 3)}
        results["accuracy"][str(L)] = {"n": n, **row}
        ckpt()
        print("L", L, {a: round(row[a]["accuracy"], 4) for a in ARMS}, flush=True)

    # 3) atencion completa vs gather + punto fijo 2x/4x
    results["full_vs_gather"] = {}
    results["fixed_point"] = {}
    for L in (16, 32, 64, 128, 256):
        rng = np.random.default_rng(555 + L)
        n = 20 if L > 64 else 200
        seqs = rng.integers(0, 4, size=(n, L))
        full = run_block(seqs, mode="full")
        gath = run_block(seqs, mode="gather")
        results["full_vs_gather"][str(L)] = {
            "n": n, "max_diff": float(np.abs(full - gath).max())}
        seqs2 = rng.integers(0, 4, size=(200, L))
        base = run_block(seqs2, loops=L, mode="gather")
        d2 = float(np.abs(run_block(seqs2, loops=2 * L, mode="gather") - base).max())
        d4 = float(np.abs(run_block(seqs2, loops=4 * L, mode="gather") - base).max())
        results["fixed_point"][str(L)] = {"diff_2x": d2, "diff_4x": d4}
        ckpt()
        print("gather/fijo L", L, results["full_vs_gather"][str(L)],
              results["fixed_point"][str(L)], flush=True)

    # 4) supervivencia: 60 semillas x 100 episodios, muerte a 10 dolores
    results["survival"] = {}
    for L in (32, 128):
        per_arm = {a: [] for a in ARMS}
        for seed in range(60):
            rng = np.random.default_rng(86000 + seed * 1000 + L)
            seqs = rng.integers(0, 4, size=(100, L))
            poison = truth_poison(seqs)
            for arm in ARMS:
                eat = decide(arm, seqs, quota, table,
                             np.random.default_rng(999 + seed * 10 + L))
                comidas = dolores = 0
                alive = True
                for e, p in zip(eat, poison):
                    if e and p:
                        dolores += 1
                        if dolores >= 10:
                            alive = False
                            break
                    elif e:
                        comidas += 1
                per_arm[arm].append((alive, comidas, dolores))
        row = {}
        for arm in ARMS:
            arr = per_arm[arm]
            row[arm] = {
                "supervivencia_pct": round(100 * np.mean([a[0] for a in arr]), 2),
                "comidas": round(float(np.mean([a[1] for a in arr])), 2),
                "dolores": round(float(np.mean([a[2] for a in arr])), 2),
                "resueltas_pct": round(100 * np.mean(
                    [a[0] and a[1] >= 60 and a[2] <= 10 for a in arr]), 2)}
        results["survival"][str(L)] = row
        ckpt()
        print("supervivencia L", L, json.dumps(row), flush=True)

    results["seconds_total"] = round(time.time() - t0, 2)
    ckpt()
    print("TOTAL", results["seconds_total"], "s; bytes", results["bytes"])


if __name__ == "__main__":
    main()
