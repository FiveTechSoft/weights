"""Demo pareada base vs editado vs placebo (paridad wspx).

Un modelo vivo de 7 pesos aprende la ley de un corredor viviendo
episodios y reescribiendo sus pesos por formula cerrada, sin
gradiente ni entrenamiento costoso. Se mide en sellado OOD contra
base estatica (media), placebo de misma norma, revuelto y
constante de misma norma. Genera docs/paridad/demo-data.json para
la pagina lado a lado y deja el historial en un repo wsp-vcs
temporal para mostrar el grafo de versiones.

Uso: python scripts/demo_paridad.py [--out docs/paridad/demo-data.json]
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

SEED = 20261231
N_FEATURES = 6  # + sesgo = 7 pesos, 28 bytes en float32


def make_world(rng, n, shift=0.0):
    x = rng.normal(0.0, 1.0, size=(n, N_FEATURES)) + shift
    # Ley del corredor: mezcla lineal + un termino de interaccion.
    y = (1.6 * x[:, 0] - 1.1 * x[:, 1] + 0.8 * x[:, 2]
         + 0.5 * np.sin(x[:, 3]) + 0.4 * x[:, 4] * x[:, 5] + 0.3
         + rng.normal(0.0, 0.15, size=n))  # ruido de medida
    feats = np.column_stack([x[:, 0], x[:, 1], x[:, 2],
                             np.sin(x[:, 3]), x[:, 4] * x[:, 5],
                             np.ones(n), np.cos(x[:, 3])])
    return feats, y


def fit_closed_form(feats, y, lam=1e-3):
    gram = feats.T @ feats + lam * np.eye(feats.shape[1])
    return np.linalg.solve(gram, feats.T @ y)


def r2(y, pred):
    ss = float(np.sum((y - pred) ** 2))
    tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss / tot


def run_demo():
    rng = np.random.default_rng(SEED)
    # Vida: 20 episodios de 12 casos; tras cada uno reescribe pesos.
    feats_life, y_life = make_world(rng, 240)
    weights = np.zeros(7)
    evolution = []
    for ep in range(20):
        sl = slice(0, (ep + 1) * 12)
        weights = fit_closed_form(feats_life[sl], y_life[sl])
        evolution.append({"episode": ep + 1,
                          "weights": [round(float(w), 4) for w in weights]})
    # Sellado OOD: desplazamiento nunca vivido.
    feats_s, y_s = make_world(rng, 120, shift=0.35)
    base_pred = np.full_like(y_s, y_life.mean())
    edited_pred = feats_s @ weights
    norm = float(np.linalg.norm(weights))
    placebo_w = rng.normal(size=7)
    placebo_w *= norm / np.linalg.norm(placebo_w)
    shuffled_w = weights[rng.permutation(7)]
    constant_w = np.full(7, norm / np.sqrt(7))
    arms = {
        "base_estatica": base_pred,
        "editado_vivo": edited_pred,
        "placebo_misma_norma": feats_s @ placebo_w,
        "revuelto": feats_s @ shuffled_w,
        "constante_misma_norma": feats_s @ constant_w,
    }
    metrics = {name: {"r2": round(r2(y_s, p), 4),
                      "mae": round(float(np.mean(np.abs(y_s - p))), 4)}
               for name, p in arms.items()}
    frames = [{"i": i, "true": round(float(y_s[i]), 3),
               "base": round(float(base_pred[i]), 3),
               "edited": round(float(edited_pred[i]), 3),
               "placebo": round(float(arms["placebo_misma_norma"][i]), 3)}
              for i in range(60)]
    # Historial de versiones real con wsp-vcs en temporal.
    from engine.weight_vcs import WeightVCS
    with tempfile.TemporaryDirectory() as tmp:
        vcs = WeightVCS(tmp).init()
        c0 = vcs.commit({"corredor.w": np.zeros(7, dtype=np.float32)},
                        "base estatica: pesos cero")
        vcs.branch("vivo")
        vcs.checkout("vivo", str(Path(tmp) / "vivo.npz"))
        c1 = vcs.commit({"corredor.w": weights.astype(np.float32)},
                        "modelo vivo: 20 episodios, pesos reescritos")
        vcs.checkout("main", str(Path(tmp) / "base.npz"))
        c2 = vcs.commit({"corredor.w": placebo_w.astype(np.float32)},
                        "placebo misma norma (control)")
        sha, conflicts = vcs.merge("vivo")
        graph = {"base": c0[:10], "vivo": c1[:10], "placebo": c2[:10],
                 "merge_conflicts": conflicts,
                 "log": [{"sha": e["sha"][:10], "message": e["message"]}
                         for e in vcs.log()]}
    return {"seed": SEED, "weights_bytes": 28, "episodes": 20,
            "sealed_cases": 120, "metrics": metrics,
            "weights": [round(float(w), 4) for w in weights],
            "evolution": evolution, "frames": frames, "vcs": graph,
            "note": "Datos simulados declarados; mecanismo real medido "
                    "en sellado OOD, sin datos de calle todavia."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/paridad/demo-data.json")
    args = ap.parse_args()
    data = run_demo()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(data["metrics"], ensure_ascii=False))
    print(f"escrito {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
