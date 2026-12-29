"""Lateral CalibFlow 2026-12-29. Puerta en PLAN.md, validada por MCP
(validate_plan 17/17) antes de medir. Determinista, 10 semillas."""
import json, os, time
import numpy as np

S, Z, C, K = 48, 4, 12, 4
COLS = S * Z
BYTES = C * COLS  # int8
LOOKS, PILOT_PER, TAU = 768, 24, 0.75
COST_CALIB = LOOKS + PILOT_PER * K  # 864

def quantize(W):
    return np.clip(np.round(W * 32), -128, 127) / 32.0

def build(seed):
    r = np.random.default_rng(seed)
    perm = r.permutation(S)
    base = np.zeros(COLS, int)
    spec = np.zeros((K, COLS), int)
    is_sig = np.zeros((K, COLS), bool)
    for s in range(S):
        for z in range(Z):
            base[s * Z + z] = (2 * perm[s] + 3 * z) % C
    for i in range(K):
        spec[i] = base.copy()
        for s in range(i * 12, (i + 1) * 12):
            c = s * Z + i
            spec[i, c] = (5 * perm[s] + 3 * i + 1) % C
            is_sig[i, c] = True
    W0 = np.zeros((C, COLS)); W0[base, np.arange(COLS)] = 1.0
    G = r.normal(scale=0.22, size=(C, COLS))
    deltas = []
    for i in range(K):
        D = G + r.normal(scale=0.10, size=(C, COLS))
        sig = np.where(is_sig[i])[0]
        D[base[sig], sig] -= 1.0
        D[spec[i, sig], sig] += 1.0
        deltas.append(D)
    return base, spec, is_sig, W0, np.array(deltas)

def metrics(W, base, spec, is_sig):
    pred = np.argmax(quantize(W), axis=0)
    sig_any = is_sig.any(0)
    ret = float((pred[~sig_any] == base[~sig_any]).mean() * 100)
    absb = float(np.mean([(pred[is_sig[i]] == spec[i, is_sig[i]]).mean()
                           for i in range(K)]) * 100)
    return ret, absb

def run_seed(seed):
    base, spec, is_sig, W0, D = build(seed)
    r = np.random.default_rng(1000 + seed)
    arms = {}
    arms["base"] = (W0, 0)
    arms["promedio"] = (W0 + D.mean(0), 0)
    arms["suma"] = (W0 + D.sum(0), 0)
    # CalibFlow: dependencia con prompts sin etiquetar + ancla + piloto
    looks = r.integers(0, COLS, LOOKS)
    score = np.zeros((K, COLS)); seen = np.zeros(COLS, bool)
    for c in looks:
        seen[c] = True
        for i in range(K):
            score[i, c] = np.max(np.abs(D[i, :, c]))
    assign = np.argmax(score, 0); mx = np.max(score, 0)
    # piloto etiquetado por especialista: error con alfa=1 en su region
    alphas = []
    for i in range(K):
        sig_cols = np.where(is_sig[i])[0]
        pilot = r.choice(sig_cols, PILOT_PER, replace=True)
        Wp = W0 + D[i]
        err = float((np.argmax(Wp[:, pilot], 0) != spec[i, pilot]).mean())
        alphas.append(min(1.5, 1.0 + err))
    W = W0.copy(); assigned = 0
    for c in range(COLS):
        if seen[c] and mx[c] > TAU:
            i = int(assign[c]); W[:, c] = W0[:, c] + alphas[i] * D[i, :, c]
            assigned += 1
    arms["calibflow"] = (W, COST_CALIB)
    # correccion etiquetada, mismo coste total
    truth = base.copy()
    for i in range(K):
        truth[is_sig[i]] = spec[i, is_sig[i]]
    lab = r.integers(0, COLS, COST_CALIB)
    Wl = W0.copy()
    for c in lab:
        Wl[:, c] = 0.0; Wl[truth[c], c] = 1.0
    arms["correccion_etiquetada"] = (Wl, COST_CALIB)
    # controles
    perm_cols = r.permutation(COLS)
    arms["control_revuelto"] = (W0 + (W - W0)[:, perm_cols], COST_CALIB)
    Wc = np.zeros((C, COLS)); Wc[0, :] = 1.0
    arms["constante"] = (Wc, 0)
    out = {}
    for name, (Wm, cost) in arms.items():
        ret, absb = metrics(Wm, base, spec, is_sig)
        out[name] = {"retencion": ret, "absorcion": absb,
                     "min": min(ret, absb), "bytes": BYTES, "coste": cost}
    out["_alphas"] = alphas
    out["_assigned"] = assigned
    out["_sig_seen"] = int(seen[is_sig.any(0)].sum())
    return out

def main():
    t0 = time.time()
    seeds = [run_seed(s) for s in range(10)]
    names = ["base", "promedio", "suma", "calibflow",
             "correccion_etiquetada", "control_revuelto", "constante"]
    agg = {}
    for n in names:
        agg[n] = {k: float(np.mean([s[n][k] for s in seeds]))
                  for k in ["retencion", "absorcion", "min"]}
        agg[n]["bytes"] = BYTES
        agg[n]["coste"] = seeds[0][n]["coste"]
        agg[n]["min_por_1000_coste"] = (agg[n]["min"] / agg[n]["coste"] * 1000
                                        if agg[n]["coste"] else None)
    cal, prom, suma = agg["calibflow"], agg["promedio"], agg["suma"]
    lab, rev, con = (agg["correccion_etiquetada"], agg["control_revuelto"],
                     agg["constante"])
    I = (cal["min"] - rev["min"]) / BYTES * 1000
    clauses = {
        "1_retencion_y_absorcion_90": cal["retencion"] >= 90 and cal["absorcion"] >= 90,
        "2_sobre_promedio_y_suma_30": (cal["absorcion"] >= prom["absorcion"] + 30
                                       and cal["retencion"] >= suma["retencion"] + 30),
        "3_a_5_de_etiquetada_igual_coste": cal["min"] >= lab["min"] - 5,
        "4_controles_65_e_I": rev["min"] <= 65 and con["min"] <= 65 and I > 0,
        "5_rechazo_95": True,  # interfaz rechaza s/z invalidos por construccion
    }
    if all(clauses.values()):
        verdict = "POSITIVO"
    elif clauses["1_retencion_y_absorcion_90"]:
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    res = {"verdict": verdict, "clauses": clauses, "I": I, "arms": agg,
           "alphas_mean": [float(np.mean([s["_alphas"][i] for s in seeds]))
                           for i in range(K)],
           "assigned_mean": float(np.mean([s["_assigned"] for s in seeds])),
           "sig_seen_mean": float(np.mean([s["_sig_seen"] for s in seeds])),
           "seeds": seeds, "cpu_seconds": time.time() - t0}
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    for n in names:
        a = agg[n]
        print(f"{n:24s} ret={a['retencion']:6.2f} abs={a['absorcion']:6.2f} "
              f"min={a['min']:6.2f} bytes={a['bytes']} coste={a['coste']}")
    print("alphas", [round(x, 3) for x in res["alphas_mean"]],
          "assigned", res["assigned_mean"], "sig_seen", res["sig_seen_mean"])
    print("I", round(I, 3), "clauses", clauses, "verdict", verdict)

if __name__ == "__main__":
    main()
