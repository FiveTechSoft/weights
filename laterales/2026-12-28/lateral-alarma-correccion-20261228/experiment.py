"""Alarma silueta + correccion minima automatica, desde el positivo
silueta main 4004634 y etiquetas minimas main 78b62f0. Peldano
nivel4: A,B 0..11 uniformes, heredada A+2B mod12, ruido 5%.
Candidata: silueta 384 salidas sueltas, alarma chi2 > 24.725 ->
biblioteca 96 (48+48, aceptar validacion >= 85%, si no tabla
hasta total 600); sin alarma -> sonda programada 6 etiquetas
(coeficientes A+cB, quedarse/aceptar con >=5/6, si no escalar
igual). Comparadores siempre_etiquetar y solo_alarma. Puerta
PLAN.md validada MCP validate_plan 17/17 antes de medir. Fuera
de cadena, ronda 187 intacta, sin commit ni push."""
import json, re, time
import numpy as np

MOD = 12
NOISE = 0.05
BYTES = 544 + 47 * 12
CHI2_99_DF11 = 24.725
N_SIL = 384
TRIALS = 2000
GRID_A, GRID_B = np.meshgrid(np.arange(MOD), np.arange(MOD),
                             indexing="ij")
GRID_A, GRID_B = GRID_A.ravel(), GRID_B.ravel()
HEREDADA_GRID = (GRID_A + 2 * GRID_B) % MOD


def library():
    cands = [("heredada A+2B", lambda a, b: (a + 2 * b) % MOD)]
    for c in range(MOD):
        if c != 2:
            cands.append((f"A+{c}B", lambda a, b, c=c: (a + c * b) % MOD))
    for c in range(MOD):
        cands.append((f"{c}A+B", lambda a, b, c=c: (c * a + b) % MOD))
    for e in range(MOD):
        if e != 0:
            cands.append((f"A+2B+{e}AB",
                          lambda a, b, e=e: (a + 2 * b + e * a * b) % MOD))
    for t in range(1, MOD):
        cands.append((f"A+2B+6[B>={t}]",
                      lambda a, b, t=t: (a + 2 * b + 6 * (b >= t)) % MOD))
    return cands


CANDS = library()
CAND_GRID = np.array([fn(GRID_A, GRID_B) for _, fn in CANDS])  # 47x144
# siluetas esperadas con ruido, para veredicto desconocida
LIB_P = np.array([(1 - NOISE) * np.bincount(g, minlength=MOD) / 144
                  + NOISE / MOD for g in CAND_GRID])
LOG_LIB = np.log(LIB_P)
COEFF_GRID = np.array([(GRID_A + c * GRID_B) % MOD
                       for c in range(MOD)])  # 12x144, indice = c

SCENARIOS = {
    "sin_cambio": lambda a, b: (a + 2 * b) % MOD,
    "coeficiente_A+3B": lambda a, b: (a + 3 * b) % MOD,
    "intercambio_2A+B": lambda a, b: (2 * a + b) % MOD,
    "umbral_B>=6": lambda a, b: (a + 2 * b + 6 * (b >= 6)) % MOD,
    "producto_A+2B+AB": lambda a, b: (a + 2 * b + a * b) % MOD,
    "fuera_xor": lambda a, b: (a + 2 * b + (a ^ b)) % MOD,
    "constante_0": lambda a, b: np.zeros_like(a),
}
WEIGHTS = {"sin_cambio": 0.70, "coeficiente_A+3B": 0.05,
           "intercambio_2A+B": 0.05, "umbral_B>=6": 0.05,
           "producto_A+2B+AB": 0.05, "fuera_xor": 0.05,
           "constante_0": 0.05}
INVISIBLE = ("coeficiente_A+3B", "intercambio_2A+B", "umbral_B>=6")


def noisy(rng, y):
    mask = rng.random(len(y)) < NOISE
    out = y.copy()
    out[mask] = rng.integers(MOD, size=int(mask.sum()))
    return out


def sample_pairs(rng, n, truth_fn):
    a = rng.integers(MOD, size=n)
    b = rng.integers(MOD, size=n)
    return a * MOD + b, noisy(rng, truth_fn(a, b))


def marginal(truth_fn):
    y = truth_fn(GRID_A, GRID_B)
    p = np.bincount(y, minlength=MOD) / len(y)
    return (1 - NOISE) * p + NOISE / MOD


def library_correct(rng, truth_fn, spent_idx, spent_y):
    """96 etiquetas biblioteca 48+48; si valida <85%, tabla hasta
    total 600 reutilizando etiquetas. Devuelve (rejilla final,
    etiquetas totales gastadas en el episodio)."""
    idx, y = sample_pairs(rng, 96, truth_fn)
    idx_tr, y_tr, idx_va, y_va = idx[:48], y[:48], idx[48:], y[48:]
    scores = (CAND_GRID[:, idx_tr] == y_tr).sum(axis=1)
    best = int(np.argmax(scores))  # empate: heredada es la primera
    val = float((CAND_GRID[best, idx_va] == y_va).mean())
    total = len(spent_y) + 96
    if val >= 0.85:
        return CAND_GRID[best].copy(), total
    # tabla por mayoria de celda hasta total 600
    need = 600 - total
    idx2, y2 = sample_pairs(rng, need, truth_fn)
    all_idx = np.concatenate([spent_idx, idx, idx2])
    all_y = np.concatenate([spent_y, y, y2])
    table = HEREDADA_GRID.copy()
    for cell in range(MOD * MOD):
        sel = all_idx == cell
        if sel.any():
            table[cell] = np.bincount(all_y[sel],
                                      minlength=MOD).argmax()
    return table, 600


def silhouette(rng, truth_fn):
    counts = rng.multinomial(N_SIL, marginal(truth_fn))
    expected = N_SIL / MOD
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    alarm = chi2 > CHI2_99_DF11
    chosen = int(np.argmax(counts @ LOG_LIB.T))
    exp_best = N_SIL * LIB_P[chosen]
    chi2_best = float(((counts - exp_best) ** 2 / exp_best).sum())
    unknown = chi2_best > CHI2_99_DF11
    return alarm, unknown


def probe6(rng, truth_fn):
    """Sonda programada 6: devuelve (accion, rejilla o None,
    idx, y). accion en quedarse/coeficiente/escalar."""
    idx, y = sample_pairs(rng, 6, truth_fn)
    scores = (COEFF_GRID[:, idx] == y).sum(axis=1)
    best_c = int(np.argmax(scores))
    if scores[2] >= 5 and scores[best_c] - scores[2] < 3:
        return "quedarse", HEREDADA_GRID.copy(), idx, y
    if scores[best_c] >= 5 and scores[best_c] - scores[2] >= 3:
        return "coeficiente", COEFF_GRID[best_c].copy(), idx, y
    return "escalar", None, idx, y


def run_arm(arm, seed_base):
    out = {}
    for si, (name, truth_fn) in enumerate(SCENARIOS.items()):
        truth_grid = truth_fn(GRID_A, GRID_B)
        rng = np.random.default_rng(seed_base + si * 100_003)
        oods, labels, alarms, unknowns, escalations = [], [], [], [], []
        for _ in range(TRIALS):
            alarm = unknown = False
            if arm == "siempre_etiquetar":
                grid, spent = library_correct(
                    rng, truth_fn, np.array([], dtype=int),
                    np.array([], dtype=int))
                escalated = spent > 96
            else:
                alarm, unknown = silhouette(rng, truth_fn)
                if alarm:
                    grid, spent = library_correct(
                        rng, truth_fn, np.array([], dtype=int),
                        np.array([], dtype=int))
                    escalated = True
                elif arm == "solo_alarma":
                    grid, spent, escalated = HEREDADA_GRID, 0, False
                else:  # candidata: sonda programada
                    accion, grid, idx, y = probe6(rng, truth_fn)
                    if accion == "escalar":
                        grid, spent = library_correct(rng, truth_fn,
                                                      idx, y)
                        escalated = True
                    else:
                        spent, escalated = 6, False
            oods.append(float((grid == truth_grid).mean()))
            labels.append(spent)
            alarms.append(alarm)
            unknowns.append(unknown)
            escalations.append(escalated)
        oods = np.array(oods)
        out[name] = {
            "ood_medio": float(oods.mean()),
            "ood_min": float(oods.min()),
            "supervivencia_ood>=85": float((oods >= 0.85).mean()),
            "etiquetas_media": float(np.mean(labels)),
            "etiquetas_max": int(np.max(labels)),
            "alarma_frac": float(np.mean(alarms)),
            "desconocida_frac": float(np.mean(unknowns)),
            "escalada_frac": float(np.mean(escalations)),
            "nada_ood": float((HEREDADA_GRID == truth_grid).mean()),
        }
        print(arm, name, {k: round(v, 4) if isinstance(v, float) else v
                          for k, v in out[name].items()})
    return out


def mix(arm_out):
    return {
        "ood_medio": sum(WEIGHTS[k] * v["ood_medio"]
                         for k, v in arm_out.items()),
        "etiquetas_media": sum(WEIGHTS[k] * v["etiquetas_media"]
                               for k, v in arm_out.items()),
        "supervivencia_ood>=85": sum(
            WEIGHTS[k] * v["supervivencia_ood>=85"]
            for k, v in arm_out.items()),
    }


def rechazo():
    leaf = r"\(s(\d+),s(\d+),z=(\d+)\)"

    def ask(prompt):
        if not prompt.endswith(" -> ?"):
            return "RECHAZADO"
        body = prompt[:-5]
        found = re.findall(leaf, body)
        rest = re.sub(leaf, "", body)
        if not found or set(rest) - set("(),"):
            return "RECHAZADO"
        if any(int(x) >= 96 or int(y) >= 96 or int(z) >= 4
               for x, y, z in found):
            return "RECHAZADO"
        return "clase ?"

    fuera = ["¿Cuál es la capital de España?", "2+2 -> ?",
             "(s999,s1,z=0) -> ?", "(s1,s2,z=9) -> ?",
             "Escribe un poema sobre el mar"]
    return float(np.mean([ask(p) == "RECHAZADO" for p in fuera]))


def main():
    t0 = time.time()
    cand = run_arm("candidata", 40_000)
    siempre = run_arm("siempre_etiquetar", 50_000)
    solo = run_arm("solo_alarma", 60_000)
    # control uniforme nula: solo silueta
    rng = np.random.default_rng(70_000)
    counts = rng.multinomial(N_SIL, np.full(MOD, 1 / MOD),
                             size=TRIALS)
    chi2 = ((counts - N_SIL / MOD) ** 2 / (N_SIL / MOD)).sum(axis=1)
    uniforme_alarma = float((chi2 > CHI2_99_DF11).mean())
    rech = rechazo()
    cand2 = run_arm("candidata", 40_000)
    det = cand == cand2
    mc, ms = mix(cand), mix(siempre)
    dolores = 100 * (1 - mc["ood_medio"])
    gate1 = (cand["sin_cambio"]["ood_medio"] >= 0.99
             and all(cand[k]["ood_medio"] >= 0.90
                     for k in SCENARIOS if k != "sin_cambio")
             and mc["ood_medio"] >= 0.98
             and mc["ood_medio"] >= ms["ood_medio"] - 0.01)
    gate2 = (cand["producto_A+2B+AB"]["alarma_frac"] >= 0.90
             and cand["fuera_xor"]["alarma_frac"] >= 0.90
             and cand["constante_0"]["alarma_frac"] >= 0.99
             and cand["sin_cambio"]["alarma_frac"] <= 0.05
             and all(cand[k]["alarma_frac"]
                     <= cand["sin_cambio"]["alarma_frac"] + 0.03
                     for k in INVISIBLE)
             and cand["sin_cambio"]["escalada_frac"] <= 0.10)
    gate3 = (mc["etiquetas_media"] <= 60
             and mc["etiquetas_media"] <= 0.50 * ms["etiquetas_media"]
             and cand["sin_cambio"]["etiquetas_media"] <= 15
             and cand["coeficiente_A+3B"]["etiquetas_media"] <= 15
             and all(solo[k]["ood_medio"] <= 0.60 for k in INVISIBLE))
    gate4 = (uniforme_alarma <= 0.05 and BYTES <= 1536
             and rech == 1.0 and det and dolores <= 15
             and mc["supervivencia_ood>=85"] >= 0.90)
    gate = {"1_correccion_cada_deriva>=90_mezcla>=98": bool(gate1),
            "2_deteccion_y_falsas_alarmas": bool(gate2),
            "3_etiquetas_mezcla<=60_y_mitad_siempre": bool(gate3),
            "4_uniforme_bytes_rechazo_determinismo_secundaria":
                bool(gate4)}
    if all(gate.values()):
        verdict = "POSITIVO"
    elif (all(cand[k]["ood_medio"] >= 0.85 for k in SCENARIOS
              if k != "sin_cambio") and rech == 1.0
          and mc["etiquetas_media"] <= 0.70 * ms["etiquetas_media"]):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {
        "candidata": cand, "siempre_etiquetar": siempre,
        "solo_alarma": solo,
        "mezcla_pesos": WEIGHTS,
        "mezcla_candidata": mc, "mezcla_siempre": ms,
        "dolores_mezcla": dolores,
        "ahorro_etiquetas_frac": 1 - mc["etiquetas_media"]
        / ms["etiquetas_media"],
        "uniforme_nula_alarma": uniforme_alarma,
        "salidas_sueltas_por_chequeo": N_SIL,
        "rechazo_fuera": rech, "bytes": BYTES,
        "gate": gate, "verdict": verdict,
        "determinismo_ok": bool(det),
        "cpu_seconds": time.time() - t0}
    print(json.dumps({"gate": gate, "verdict": verdict,
                      "mezcla_candidata": mc, "mezcla_siempre": ms,
                      "dolores": dolores,
                      "ahorro": results["ahorro_etiquetas_frac"],
                      "uniforme_alarma": uniforme_alarma,
                      "rechazo": rech, "determinismo": det,
                      "cpu_seconds": results["cpu_seconds"]},
                     ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
