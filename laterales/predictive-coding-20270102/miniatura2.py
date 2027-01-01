#!/usr/bin/env python3
"""Retorno y correccion: mismo experimento, control revuelto juzgado
contra el predictor cero (media marginal), puerta principal sin mover.
Reutiliza miniatura.py; escribe results2.json."""
import json
import os

import numpy as np

from miniatura import BATCH, D, L, bp_grad, cos, fwd, make, pc_grad, train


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
        "equi_baja>=30%": arms["equi"]["sealed_end"]
        <= 0.70 * arms["equi"]["sealed_start"],
        "equi<=1.5x_bp": arms["equi"]["sealed_end"] <= 1.5 * arms["bp"]["sealed_end"],
        "revuelto_no_supera_cero": arms["revuelto"]["sealed_end"]
        >= 0.9 * arms["revuelto"]["zero"],
        "placebo_constante_no_bajan>5%": all(
            arms[m]["sealed_end"] >= 0.95 * arms[m]["sealed_start"]
            for m in ("placebo", "constante")
        ),
    }
    results = {
        "direction_median": {k: med(k) for k in direction[0] if k != "seed"},
        "direction_per_seed": direction,
        "arms": arms,
        "gate": gate,
        "gate_pass": all(gate.values()),
        "bytes_weights_int8": int(L * D * D + L * D),
        "bytes_structure_declared": int(L * 8),
        "correction": "revuelto judged vs zero predictor (marginal mean)",
    }
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results2.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
