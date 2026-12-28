"""Coste de mirar: barrido N miradas silueta {0,6,12,24,48,96,192,384}
sobre politica positiva main 1910455 (biblioteca 58 con constantes).
Coste total = miradas + etiquetas. Puerta PLAN.md MCP 17/17 antes.
Fuera de cadena, ronda 187 intacta, sin push."""
import json, time
import numpy as np
import base_experiment as E

E.CANDS = E.CANDS + [(f"constante {c}",
                      lambda a, b, c=c: np.full_like(a, c))
                     for c in range(E.MOD)]
E.CAND_GRID = np.array([fn(E.GRID_A, E.GRID_B) for _, fn in E.CANDS])
E.LIB_P = np.array([(1 - E.NOISE) * np.bincount(g, minlength=E.MOD)
                    / 144 + E.NOISE / E.MOD for g in E.CAND_GRID])
E.LOG_LIB = np.log(E.LIB_P)
BYTES = 544 + len(E.CANDS) * 12
NS = [0, 6, 12, 24, 48, 96, 192, 384]
orig_silhouette = E.silhouette


def run_n(n):
    E.N_SIL = n
    if n == 0:
        E.silhouette = lambda rng, fn: (False, False)
    else:
        E.silhouette = orig_silhouette
    out = E.run_arm("candidata", 40_000)
    E.silhouette = orig_silhouette
    return out


def uniforme(n):
    if n == 0:
        return 0.0
    rng = np.random.default_rng(70_000)
    counts = rng.multinomial(n, np.full(E.MOD, 1 / E.MOD),
                             size=E.TRIALS)
    chi2 = ((counts - n / E.MOD) ** 2 / (n / E.MOD)).sum(axis=1)
    return float((chi2 > E.CHI2_99_DF11).mean())


def clauses(n, out, uni):
    mc = E.mix(out)
    c1 = (out["sin_cambio"]["ood_medio"] >= 0.99
          and all(out[k]["ood_medio"] >= 0.90
                  for k in E.SCENARIOS if k != "sin_cambio")
          and mc["ood_medio"] >= 0.98)
    c2 = (mc["etiquetas_media"] <= 60
          and out["sin_cambio"]["alarma_frac"] <= 0.05
          and uni <= 0.05
          and out["sin_cambio"]["escalada_frac"] <= 0.10)
    coste = n + mc["etiquetas_media"]
    c3 = coste <= 120
    return c1, c2, c3, mc, coste


def main():
    t0 = time.time()
    curva = {}
    for n in NS:
        out = run_n(n)
        uni = uniforme(n)
        c1, c2, c3, mc, coste = clauses(n, out, uni)
        curva[str(n)] = {
            "escenarios": out, "mezcla": mc,
            "miradas": n, "etiquetas_mezcla": mc["etiquetas_media"],
            "coste_total_mezcla": coste,
            "falsa_alarma": out["sin_cambio"]["alarma_frac"],
            "uniforme_nula_alarma": uni,
            "clausula1_correccion": bool(c1),
            "clausula2_etiquetas_falsas": bool(c2),
            "clausula3_coste<=120": bool(c3),
            "cumple_1_3": bool(c1 and c2 and c3)}
        print("N", n, "mezcla_ood", round(mc["ood_medio"], 4),
              "etiquetas", round(mc["etiquetas_media"], 2),
              "coste", round(coste, 2),
              "falsa", round(curva[str(n)]["falsa_alarma"], 4),
              "cumple", curva[str(n)]["cumple_1_3"])
    cumplen = [n for n in NS if curva[str(n)]["cumple_1_3"]]
    n_min = min(cumplen) if cumplen else None
    rech = E.rechazo()
    det = False
    dolores = supervivencia = None
    if n_min is not None:
        det = run_n(n_min) == curva[str(n_min)]["escenarios"]
        mc = curva[str(n_min)]["mezcla"]
        dolores = 100 * (1 - mc["ood_medio"])
        supervivencia = mc["supervivencia_ood>=85"]
    gate = {
        "1_n_min<=48_correccion": bool(n_min is not None
                                       and n_min <= 48),
        "2_etiquetas_falsas_en_n_min": bool(
            n_min is not None
            and curva[str(n_min)]["clausula2_etiquetas_falsas"]),
        "3_coste_total<=120": bool(
            n_min is not None
            and curva[str(n_min)]["clausula3_coste<=120"]),
        "4_bytes_rechazo_determinismo_secundaria": bool(
            BYTES <= 1536 and rech == 1.0 and det
            and dolores is not None and dolores <= 15
            and supervivencia >= 0.90)}
    if all(gate.values()):
        verdict = "POSITIVO"
    elif (n_min is not None and n_min <= 192 and rech == 1.0) or (
            any(curva[str(n)]["clausula1_correccion"]
                and curva[str(n)]["coste_total_mezcla"] <= 200
                for n in NS) and rech == 1.0):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"curva": curva, "n_minimo": n_min, "bytes": BYTES,
               "rechazo_fuera": rech, "determinismo_ok": bool(det),
               "dolores_n_min": dolores,
               "supervivencia_n_min": supervivencia,
               "gate": gate, "verdict": verdict,
               "cpu_seconds": time.time() - t0}
    print(json.dumps({"n_minimo": n_min, "gate": gate,
                      "verdict": verdict, "bytes": BYTES,
                      "rechazo": rech, "determinismo": det,
                      "cpu_seconds": results["cpu_seconds"]},
                     ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0] + "/results.json", "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
