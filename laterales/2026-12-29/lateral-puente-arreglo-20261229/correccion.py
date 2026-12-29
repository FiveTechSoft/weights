"""Correccion: herencia iterada EM anclada con vida fija.
Puerta en PLAN-CORRECCION.md, validada con MCP antes de medir.
Reutiliza run_scale de experiment.py: mismas semillas, tareas
y vida (600 acciones + 39 de categoria) que el principal."""
import json, os, time
from collections import defaultdict

from experiment import run_scale, HERE


def main():
    t0 = time.time()
    results = {}
    for target in (200, 800):
        per_arm = defaultdict(list)
        for seed in range(10):
            for arm, r in run_scale(target, seed).items():
                per_arm[arm].append(r)
        results[str(target)] = {}
        for arm, runs in per_arm.items():
            agg = {k: sum(r[k] for r in runs) / len(runs)
                   for k in runs[0] if isinstance(runs[0][k], (int, float))}
            agg["examples"] = runs[0]["examples"]
            results[str(target)][arm] = agg
            print(target, arm, {k: round(v, 2) for k, v in agg.items()
                                if isinstance(v, float)})
    i200 = results["200"]["herencia_iterada"]
    i800 = results["800"]["herencia_iterada"]
    b800 = results["800"]["base_fija"]
    s200 = results["200"]["control_revuelto_iterada"]
    s800 = results["800"]["control_revuelto_iterada"]
    clauses = [
        i200["ood"] >= 90 and i800["ood"] >= 90 and
        min(i200["generation"], i200["judgment"],
            i800["generation"], i800["judgment"]) >= 85,
        max(s200["ood"], s800["ood"], 25.0) <= 65
        and i200["I"] > 0 and i800["I"] > 0,
        i200["rejection"] >= 95 and i800["rejection"] >= 95,
        all(results[t][arm]["life_total"] == 639
            for t in results for arm in results[t])
        and i800["ood"] - b800["ood"] >= 50,
    ]
    verdict = ("POSITIVO" if all(clauses) else
               "PARCIAL" if i800["ood"] >= 85 else "NEGATIVO")
    out = {"results": results, "clauses": clauses, "verdict": verdict,
           "table_ood": 25.0, "cpu_seconds": round(time.time() - t0, 2)}
    with open(os.path.join(HERE, "results-correccion.json"), "w",
              encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("VEREDICTO CORRECCION", verdict, clauses)


if __name__ == "__main__":
    main()
