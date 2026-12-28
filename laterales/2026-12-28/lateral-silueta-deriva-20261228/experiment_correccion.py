"""Correccion 1: veredicto desconocida por bondad de ajuste chi2
frente a la mejor silueta de biblioteca (PLAN-CORRECCION.md, MCP
17/17 antes de medir). Todo lo demas identico a experiment.py:
mismas formas, N, ensayos y semillas. Fuera de cadena, ronda 187
intacta, sin commit ni push."""
import json, time
import numpy as np
from experiment import (MOD, BYTES, CHI2_99_DF11, NS, TRIALS, FORMS,
                        EXACT_NAME, library, marginal, rechazo, first_n)


def run():
    cands = library()
    names = [n for n, _ in cands]
    lib_p = np.array([marginal(fn) for _, fn in cands])
    log_lib = np.log(lib_p)
    keys = [tuple(np.round(p, 12)) for p in lib_p]
    class_of = {}
    for i, k in enumerate(keys):
        class_of.setdefault(k, []).append(names[i])
    uniform = np.full(MOD, 1 / MOD)
    forms = {}
    for fi, (name, fn) in enumerate(FORMS.items()):
        p_true = uniform.copy() if fn is None else marginal(fn)
        tv = float(0.5 * np.abs(p_true - uniform).sum())
        class_names = class_of.get(tuple(np.round(p_true, 12)), [])
        rows = []
        for n in NS:
            rng = np.random.default_rng(30_000 + fi * 1000 + n)
            counts = rng.multinomial(n, p_true, size=TRIALS)
            expected = n / MOD
            chi2 = ((counts - expected) ** 2 / expected).sum(axis=1)
            alarm = float((chi2 > CHI2_99_DF11).mean())
            chosen = np.argmax(counts @ log_lib.T, axis=1)
            chosen_names = [names[i] for i in chosen]
            # UNICA correccion: bondad de ajuste vs mejor silueta
            exp_best = n * lib_p[chosen]  # ensayos x 12
            chi2_best = ((counts - exp_best) ** 2 / exp_best).sum(axis=1)
            unknown = float((chi2_best > CHI2_99_DF11).mean())
            class_ok = float(np.mean([c in class_names
                                      for c in chosen_names])) \
                if class_names else 0.0
            exact = EXACT_NAME[name]
            exact_ok = float(np.mean([c == exact for c in chosen_names])) \
                if exact else 0.0
            rows.append({"n": n, "alarma": alarm, "clase_ok": class_ok,
                         "exacta_ok": exact_ok, "desconocida": unknown})
        forms[name] = {"tv_a_uniforme": tv,
                       "clase_silueta_tamano": len(class_names),
                       "por_n": rows}
        print(name, [(r["n"], round(r["alarma"], 3),
                      round(r["clase_ok"], 3),
                      round(r["desconocida"], 3)) for r in rows])
    return forms


def main():
    t0 = time.time()
    forms = run()
    rech = rechazo()
    det = forms == run()
    inv = ["coeficiente_A+3B", "intercambio_2A+B", "umbral_B>=6"]
    fa = {r["n"]: r["alarma"] for r in forms["sin_cambio"]["por_n"]}
    gate1 = all(forms[k]["tv_a_uniforme"] <= 1e-9
                for k in ["sin_cambio"] + inv) and all(
        r["alarma"] <= fa[r["n"]] + 0.03 and r["exacta_ok"] <= 0.10
        for k in inv for r in forms[k]["por_n"])
    prod, xor = forms["producto_A+2B+AB"], forms["fuera_xor"]
    min_alarm = {k: first_n(forms[k]["por_n"], "alarma", 0.90, 384)
                 for k in ("producto_A+2B+AB", "fuera_xor")}
    min_class_prod = first_n(prod["por_n"], "clase_ok", 0.90, 768)
    min_unknown_xor = first_n(xor["por_n"], "desconocida", 0.90, 768)
    false_unknown_ok = False
    if min_unknown_xor is not None:
        pu = next(r["desconocida"] for r in prod["por_n"]
                  if r["n"] == min_unknown_xor)
        su = next(r["desconocida"] for r in forms["sin_cambio"]["por_n"]
                  if r["n"] == min_unknown_xor)
        false_unknown_ok = pu <= 0.05 and su <= 0.05
    prod_ok = (min_alarm["producto_A+2B+AB"] is not None
               and fa[min_alarm["producto_A+2B+AB"]] <= 0.05
               and min_class_prod is not None)
    xor_ok = (min_alarm["fuera_xor"] is not None
              and min_unknown_xor is not None and false_unknown_ok)
    gate2 = prod_ok and xor_ok
    const96 = next(r for r in forms["constante_0"]["por_n"] if r["n"] == 96)
    gate3 = (const96["alarma"] >= 0.99 and const96["clase_ok"] <= 0.10
             and const96["desconocida"] >= 0.99)
    gate4 = all(r["alarma"] <= 0.05
                for r in forms["uniforme_nula"]["por_n"]) \
        and BYTES <= 1536 and rech == 1.0 and det
    gate = {"1_invisibles_exactos": bool(gate1),
            "2_visibles_producto_clase_xor_desconocida": bool(gate2),
            "3_constante_alarma_desconocida": bool(gate3),
            "4_uniforme_bytes_rechazo_determinismo": bool(gate4)}
    if all(gate.values()):
        verdict = "POSITIVO"
    elif gate1 and (prod_ok or xor_ok) and rech == 1.0:
        verdict = "PARCIAL"
    else:
        verdict = "NEGATIVO"
    results = {"formas": forms, "falsa_alarma_sin_cambio": fa,
               "min_n_alarma90": min_alarm,
               "min_n_clase90_producto": min_class_prod,
               "min_n_desconocida90_xor": min_unknown_xor,
               "rechazo_fuera": rech, "bytes": BYTES, "gate": gate,
               "verdict": verdict, "determinismo_ok": bool(det),
               "cpu_seconds": time.time() - t0}
    print(json.dumps({"gate": gate, "verdict": verdict,
                      "min_n_alarma90": min_alarm,
                      "min_n_clase90_producto": min_class_prod,
                      "min_n_desconocida90_xor": min_unknown_xor,
                      "rechazo": rech, "determinismo": det,
                      "cpu_seconds": results["cpu_seconds"]},
                     ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0] + "/results-correccion.json",
              "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
