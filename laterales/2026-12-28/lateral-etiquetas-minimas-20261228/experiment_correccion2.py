"""Correccion: aceptacion absoluta validacion>=85% o rollback
a heredado, tras PARCIAL por barajado 54,3% con aceptacion
relativa. Mismas formas/96 etiquetas. Puerta
PLAN-CORRECCION.md MCP 17/17 antes de medir."""
import json, time
import numpy as np
from experiment import (FORMS, GRID_A, GRID_B, MOD, agreement,
                        choose, library, rechazo, sample)

BYTES = 544
ACCEPT = 0.85


def main():
    t0 = time.time()
    cands = library()
    coeff_cands = cands[:12]
    out = {}
    for name, (truth, inside) in FORMS.items():
        truth_grid = truth(GRID_A, GRID_B)
        rng = np.random.default_rng(20_000 + len(name) * 7
                                    + sum(map(ord, name)))
        trials = 1000
        acc = {k: [] for k in ("nada", "vieja", "biblioteca",
                               "barajado", "constante", "final")}
        fallback = 0
        for _ in range(trials):
            a, b, y = sample(rng, 96, truth)
            a_tr, b_tr, y_tr = a[:48], b[:48], y[:48]
            a_va, b_va, y_va = a[48:], b[48:], y[48:]
            inh = cands[0][1]
            acc["nada"].append(agreement(inh(GRID_A, GRID_B),
                                         truth_grid))
            acc["constante"].append(
                agreement(np.zeros_like(truth_grid), truth_grid))
            bib_val = None
            for arm, pool, yy in (("vieja", coeff_cands, y_tr),
                                  ("biblioteca", cands, y_tr),
                                  ("barajado", cands,
                                   rng.integers(MOD, size=48))):
                idx = choose(pool, a_tr, b_tr, yy)
                val = float((pool[idx][1](a_va, b_va) == y_va).mean())
                final = pool[idx][1] if val >= ACCEPT else inh
                acc[arm].append(agreement(final(GRID_A, GRID_B),
                                          truth_grid))
                if arm == "biblioteca":
                    bib_val = val
            # tabla <=600 solo si biblioteca no valida >=85%
            if bib_val < ACCEPT:
                fallback += 1
                a2, b2, y2 = sample(rng, 504, truth)
                aa = np.concatenate([a, a2])
                bb = np.concatenate([b, b2])
                yy2 = np.concatenate([y, y2])
                table = inh(GRID_A, GRID_B).copy()
                for cell in range(MOD * MOD):
                    sel = (aa * MOD + bb) == cell
                    if sel.any():
                        table[cell] = np.bincount(
                            yy2[sel], minlength=MOD).argmax()
                acc["final"].append(agreement(table, truth_grid))
            else:
                # consumir las 504 para igualar flujo rng con el
                # intento principal
                sample(rng, 504, truth)
                acc["final"].append(acc["biblioteca"][-1])
        out[name] = {"dentro_biblioteca": inside,
                     **{k: float(np.mean(v)) for k, v in acc.items()},
                     "fallback_frac": fallback / trials}
        print("correccion", name, out[name])
    rech = rechazo()
    dentro = [v for v in out.values() if v["dentro_biblioteca"]]
    fuera = out["fuera_xor"]
    prod = out["producto_A+2B+AB"]
    gate = {
        "1_biblioteca_dentro>=85":
            all(v["biblioteca"] >= 0.85 for v in dentro),
        "2_fuera_vieja_biblioteca<85_final>=85":
            fuera["vieja"] < 0.85 and fuera["biblioteca"] < 0.85
            and fuera["final"] >= 0.85,
        "3_barajado<=nada+5_constante<=25":
            prod["barajado"] <= prod["nada"] + 0.05
            and prod["constante"] <= 0.25,
        "4_bytes_rechazo_dolores":
            BYTES <= 1536 and rech == 1.0
            and all(100 * (1 - v["biblioteca"]) <= 15
                    for v in dentro)}
    verdict = "POSITIVO" if all(gate.values()) else (
        "PARCIAL" if sum(v["biblioteca"] >= 0.85
                         for v in dentro) >= 2 and rech == 1.0
        else "NEGATIVO")
    results = {"formas": out, "rechazo_fuera": rech,
               "bytes": BYTES, "gate": {k: bool(v)
                                        for k, v in gate.items()},
               "verdict": verdict,
               "cpu_seconds": time.time() - t0}
    print(json.dumps({"gate": gate, "verdict": verdict,
                      "rechazo": rech}, ensure_ascii=False))
    with open(__file__.rsplit("/", 1)[0]
              + "/results-correccion2.json", "w",
              encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
