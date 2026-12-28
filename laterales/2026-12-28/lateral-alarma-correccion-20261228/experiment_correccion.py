"""Correccion 1: biblioteca 47 -> 59 anadiendo las 12 constantes
(PLAN-CORRECCION.md, MCP 17/17 antes de medir, misma puerta).
Todo lo demas identico a experiment.py: escenarios, mezcla,
silueta 384, sonda 6, biblioteca 96, tabla 600, comparadores,
semillas. Fuera de cadena, ronda 187 intacta, sin push."""
import json, time
import numpy as np
import experiment as E

# UNA cosa corregida: familia constante degenerada en biblioteca
E.CANDS = E.CANDS + [(f"constante {c}",
                      lambda a, b, c=c: np.full_like(a, c))
                     for c in range(E.MOD)]
E.CAND_GRID = np.array([fn(E.GRID_A, E.GRID_B) for _, fn in E.CANDS])
E.LIB_P = np.array([(1 - E.NOISE) * np.bincount(g, minlength=E.MOD)
                    / 144 + E.NOISE / E.MOD for g in E.CAND_GRID])
E.LOG_LIB = np.log(E.LIB_P)
BYTES = 544 + len(E.CANDS) * 12


def main():
    t0 = time.time()
    cand = E.run_arm("candidata", 40_000)
    siempre = E.run_arm("siempre_etiquetar", 50_000)
    solo = E.run_arm("solo_alarma", 60_000)
    rng = np.random.default_rng(70_000)
    counts = rng.multinomial(E.N_SIL, np.full(E.MOD, 1 / E.MOD),
                             size=E.TRIALS)
    chi2 = ((counts - E.N_SIL / E.MOD) ** 2
            / (E.N_SIL / E.MOD)).sum(axis=1)
    uniforme_alarma = float((chi2 > E.CHI2_99_DF11).mean())
    rech = E.rechazo()
    cand2 = E.run_arm("candidata", 40_000)
    det = cand == cand2
    mc, ms = E.mix(cand), E.mix(siempre)
    dolores = 100 * (1 - mc["ood_medio"])
    gate1 = (cand["sin_cambio"]["ood_medio"] >= 0.99
             and all(cand[k]["ood_medio"] >= 0.90
                     for k in E.SCENARIOS if k != "sin_cambio")
             and mc["ood_medio"] >= 0.98
             and mc["ood_medio"] >= ms["ood_medio"] - 0.01)
    gate2 = (cand["producto_A+2B+AB"]["alarma_frac"] >= 0.90
             and cand["fuera_xor"]["alarma_frac"] >= 0.90
             and cand["constante_0"]["alarma_frac"] >= 0.99
             and cand["sin_cambio"]["alarma_frac"] <= 0.05
             and all(cand[k]["alarma_frac"]
                     <= cand["sin_cambio"]["alarma_frac"] + 0.03
                     for k in E.INVISIBLE)
             and cand["sin_cambio"]["escalada_frac"] <= 0.10)
    gate3 = (mc["etiquetas_media"] <= 60
             and mc["etiquetas_media"] <= 0.50 * ms["etiquetas_media"]
             and cand["sin_cambio"]["etiquetas_media"] <= 15
             and cand["coeficiente_A+3B"]["etiquetas_media"] <= 15
             and all(solo[k]["ood_medio"] <= 0.60
                     for k in E.INVISIBLE))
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
    elif (all(cand[k]["ood_medio"] >= 0.85 for k in E.SCENARIOS
              if k != "sin_cambio") and rech == 1.0
          and mc["etiquetas_media"] <= 0.70 * ms["etiquetas_media"]):
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {
        "biblioteca_candidatas": len(E.CANDS),
        "candidata": cand, "siempre_etiquetar": siempre,
        "solo_alarma": solo, "mezcla_pesos": E.WEIGHTS,
        "mezcla_candidata": mc, "mezcla_siempre": ms,
        "dolores_mezcla": dolores,
        "ahorro_etiquetas_frac": 1 - mc["etiquetas_media"]
        / ms["etiquetas_media"],
        "uniforme_nula_alarma": uniforme_alarma,
        "salidas_sueltas_por_chequeo": E.N_SIL,
        "rechazo_fuera": rech, "bytes": BYTES,
        "gate": gate, "verdict": verdict,
        "determinismo_ok": bool(det),
        "cpu_seconds": time.time() - t0}
    print(json.dumps({"gate": gate, "verdict": verdict,
                      "mezcla_candidata": mc, "mezcla_siempre": ms,
                      "dolores": dolores,
                      "ahorro": results["ahorro_etiquetas_frac"],
                      "bytes": BYTES, "rechazo": rech,
                      "determinismo": det,
                      "cpu_seconds": results["cpu_seconds"]},
                     ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0]
              + "/results-correccion.json", "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
