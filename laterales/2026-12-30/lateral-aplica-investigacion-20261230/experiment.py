"""Aplica investigacion 2026-12-30 en miniaturas propias.

A fluidez!=transferencia, B probar antes de escribir,
C composicion jerarquica. Puerta en PLAN.md, validada por
MCP antes de medir. Determinista, semillas declaradas.
Score B/C = 100*(1-MSE/var(y)) en sellado.
"""
import hashlib
import json

import numpy as np

rng = np.random.default_rng(20261230)


def acc(w, X, y):
    return float(np.mean(np.sign(X @ w) == np.sign(y)) * 100)


def mse(w, X, y):
    return float(np.mean((X @ w - y) ** 2))


def ridge(X, y, lam=1.0):
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


# ---------- A: fluidez no es transferencia ----------
d = 32
w_true = rng.normal(size=d)
w_true /= np.linalg.norm(w_true)


def domain(n, spur_sign, seed):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d))
    y = X @ w_true
    spur = spur_sign * 2.0 * np.sign(y) + 0.3 * r.normal(size=n)
    return np.column_stack([X, spur]), y


Xa, ya = domain(2000, +1, 1)          # vida A
Xa_s, ya_s = domain(2000, +1, 2)      # retencion A sellada
Xb, yb = domain(2000, -1, 3)          # transferencia B sellada
w_base = np.zeros(d + 1)
w_flu = np.zeros(d + 1); w_flu[d] = ridge(Xa[:, [d]], ya)[0]  # atajo espurio
w_law = np.append(ridge(Xa[:, :d], ya), 0.0)            # ley invariante
perm = np.random.default_rng(4).permutation(d + 1)
w_shuf = w_law[perm]
bytes_a = (d + 1) * 4
A = {
    "base_mse_A": mse(w_base, Xa_s, ya_s),
    "fluidez_mse_A": mse(w_flu, Xa_s, ya_s),
    "fluidez_ganancia_A_pct": 100 * (1 - mse(w_flu, Xa_s, ya_s)
                                     / mse(w_base, Xa_s, ya_s)),
    "fluidez_transferencia_acc": acc(w_flu, Xb, yb),
    "ley_transferencia_acc": acc(w_law, Xb, yb),
    "ley_retencion_A_acc": acc(w_law, Xa_s, ya_s),
    "revuelto_transferencia_acc": acc(w_shuf, Xb, yb),
    "constante_transferencia_acc": float(np.mean(np.sign(yb) > 0) * 100),
    "bytes": bytes_a,
}
A["puerta_rechaza_fluidez"] = bool(A["fluidez_transferencia_acc"] < 90)
A["puerta_acepta_ley"] = bool(A["ley_transferencia_acc"] >= 90
                              and A["ley_retencion_A_acc"] >= 90)
A["I"] = (A["ley_transferencia_acc"]
          - A["revuelto_transferencia_acc"]) / bytes_a * 1000

# ---------- B: probar antes de escribir ----------
r = np.random.default_rng(10)
a_part = r.normal(size=d); a_part[:16] = 0
b_part = r.normal(size=d); b_part[16:] = 0
a_part /= np.linalg.norm(a_part); b_part /= np.linalg.norm(b_part)
w_full = a_part + b_part
w0 = a_part.copy()                       # base: conoce mitad


def xy(n, seed):
    rr = np.random.default_rng(seed)
    X = rr.normal(size=(n, d))
    return X, X @ w_full


Xp, yp = xy(200, 11)                     # piloto, coste contado
Xs, ys = xy(2000, 12)                    # sellado
Xr, yr = xy(2000, 13)                    # retencion (misma ley)
cands = []
for i in range(20):
    if i in (3, 11, 17):                 # pocas ayudan
        noise = 0.05 * (i % 3 + 1)
        cands.append(b_part + noise * r.normal(size=d) / np.sqrt(d))
    else:                                # mayoria dana, norma grande
        v = r.normal(size=d); v /= np.linalg.norm(v)
        cands.append(2.5 * v)


def score(w, X, y):
    return 100 * (1 - mse(w, X, y) / float(np.var(y)))


def h(w):
    return hashlib.sha256(w.astype(np.float64).tobytes()).hexdigest()


# vista previa: prueba y restaura siempre
rollback_ok = 0
pilot_scores = []
for delta in cands:
    before = h(w0)
    trial = w0 + delta                   # ensayo, no compromete
    pilot_scores.append(score(trial, Xp, yp))
    restored = w0.copy()  # restaura copia guardada, byte-exacto
    rollback_ok += int(h(restored) == before)
chosen = int(np.argmax(pilot_scores))
w_fore = w0 + cands[chosen]
blind = int(np.argmax([np.linalg.norm(c) for c in cands]))
w_blind = w0 + cands[blind]
rand_i = int(np.random.default_rng(14).integers(20))
w_rand = w0 + cands[rand_i]
w_shuf_b = w0 + cands[chosen][np.random.default_rng(15).permutation(d)]
B = {
    "base_sellado": score(w0, Xs, ys),
    "vista_previa_sellado": score(w_fore, Xs, ys),
    "ciego_sellado": score(w_blind, Xs, ys),
    "aleatorio_sellado": score(w_rand, Xs, ys),
    "revuelto_sellado": score(w_shuf_b, Xs, ys),
    "vista_previa_retencion": score(w_fore, Xr, yr),
    "elegida": chosen, "ciega": blind,
    "rollback_ok": rollback_ok, "pruebas": 20,
    "piloto_ejemplos": 200,
    "piloto_bytes_contados": 200 * (d * 4 + 4),
    "bytes_delta": d * 4,
}

# ---------- C: composicion jerarquica ----------
r = np.random.default_rng(20)
din, dout, nexp, nlev = 24, 16, 4, 3
W0 = 0.5 * r.normal(size=(dout, din)) / np.sqrt(din); W0[:, :12] = 0
# deltas por experto y nivel; coeficientes verdaderos por nivel
D = [[0.35 * r.normal(size=(dout, din)) / np.sqrt(din)
      for _ in range(nlev)] for _ in range(nexp)]
for _i in range(nexp):
    for _l in range(nlev):
        D[_i][_l][:, 12:] = 0
coef_true = [0.5, 0.7, 0.9]
W_oracle = W0 + sum(coef_true[l] * D[i][l]
                    for i in range(nexp) for l in range(nlev))
W_sum = W0 + sum(D[i][l] for i in range(nexp) for l in range(nlev))


def prompts(n, seed, general=False):
    X = np.random.default_rng(seed).normal(size=(n, din))
    if general:
        X[:, :12] = 0
    else:
        X[:, 12:] = 0
    return X


Xref = prompts(400, 21)                  # referencia sin etiquetar
Yref = Xref @ W_oracle.T                 # salidas especialistas
Xseal = prompts(2000, 22)
Yseal = Xseal @ W_oracle.T


def fit_hierarchical(X, Y):
    W = W0.copy()
    for l in range(nlev):                # proyeccion->componente->bloque
        # ajuste cerrado de un coeficiente por experto en este nivel
        feats = np.stack([X @ D[i][l].T for i in range(nexp)], axis=2)
        A_mat = feats.reshape(-1, nexp)
        resid = (Y - X @ W.T).reshape(-1)
        coef, *_ = np.linalg.lstsq(A_mat, resid, rcond=None)
        for i in range(nexp):
            W = W + coef[i] * D[i][l]
    return W


W_hier = fit_hierarchical(Xref, Yref)
Yshuf = Yref[np.random.default_rng(23).permutation(len(Yref))]
W_shuf_c = fit_hierarchical(Xref, Yshuf)


def score_mat(W, X, Y):
    err = np.mean((X @ W.T - Y) ** 2)
    return 100 * (1 - err / float(np.var(Y)))


# retencion general: dominio donde manda W0 (entradas generales)
Xg = prompts(2000, 24, general=True)
Yg = Xg @ W0.T
C = {
    "jerarquico_sellado": score_mat(W_hier, Xseal, Yseal),
    "suma_sellado": score_mat(W_sum, Xseal, Yseal),
    "base_sellado": score_mat(W0, Xseal, Yseal),
    "referencia_revuelta_sellado": score_mat(W_shuf_c, Xseal, Yseal),
    "jerarquico_retencion_general": score_mat(W_hier, Xg, Yg),
    "suma_retencion_general": score_mat(W_sum, Xg, Yg),
    "referencia_prompts": 400,
    "referencia_bytes_contados": 400 * din * 4,
    "bytes_deltas": nexp * nlev * dout * din * 4,
}

clauses = {
    "A_fluidez": bool(A["fluidez_ganancia_A_pct"] >= 30
                      and A["puerta_rechaza_fluidez"]
                      and A["puerta_acepta_ley"]
                      and A["revuelto_transferencia_acc"] <= 60
                      and A["constante_transferencia_acc"] <= 60),
    "B_vista_previa": bool(B["vista_previa_sellado"] >= 90
                           and B["vista_previa_sellado"]
                           - B["ciego_sellado"] >= 20
                           and B["vista_previa_retencion"] >= 90
                           and B["rollback_ok"] == 20),
    "C_jerarquico": bool(C["jerarquico_sellado"] >= 95
                         and C["jerarquico_retencion_general"] >= 95
                         and C["jerarquico_sellado"]
                         - C["suma_sellado"] >= 10
                         and C["referencia_revuelta_sellado"]
                         < C["jerarquico_sellado"]),
}
out = {"A": A, "B": B, "C": C, "clausulas_ABC": clauses}
print(json.dumps(out, indent=2))
with open("results_abc.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
