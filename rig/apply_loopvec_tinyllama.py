"""apply_loopvec_tinyllama.py — Apply the translated MiMo loop-direction erasure (LEACE) to the
knowledge-improved TinyLlama checkpoint, writing a NEW artifact dir (never over the input).

Stacks on models/tinyllama-wsp-mimo (MEMIT knowledge imprint, scale 1.0, verified 7/8 target +
8/8 holdout on 2026-12-06): subtracts the rank-1 LEACE component of u_tiny from
model.layers.10.mlp.down_proj.weight, using the same closed form and reg_lambda as
rig/cross_model_transfer.py.

behaviour_claim: none for the loop suppression. The translated direction comes from MiMo-9B's
tool-loop pathology; whether TinyLlama-1.1B has that pathology (and whether erasing it helps)
was never probed. A keep/discard decision needs a loop probe on TinyLlama (dev + placebo) under
a separate plan. The knowledge facts are inherited from the base checkpoint and keep its verdict.

Usage: python rig/apply_loopvec_tinyllama.py [in_dir] [out_dir]
"""

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IN_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "tinyllama-wsp-mimo"
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "models" / "tinyllama-wsp-mimo-loopvec"
VECTOR = ROOT / "data" / "u_loop_tinyllama_L10.npz"
TENSOR = "model.layers.10.mlp.down_proj.weight"
REG_LAMBDA = 0.05


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def leace_erasure(W, u, reg_lambda=REG_LAMBDA):
    """Closed-form rank-1 erasure of direction u from matrix W (same form as
    rig/cross_model_transfer.py). Pure torch, no I/O: unit-testable.

    Returns (W_rep, metrics) with metrics: energy_before, energy_after, erasure_pct,
    frobenius_distortion, max_abs_delta. The erasure subtracts the rank-1 component
    delta = outer(alpha, u @ W) with alpha = Sigma_u / (u . Sigma_u),
    Sigma_u = (1/d_in) W W^T u + reg_lambda u."""
    proj_before = torch.matmul(u, W)
    energy_before = float(torch.norm(proj_before).item())
    Wt_u = torch.matmul(W.t(), u)
    Sigma_u = (1.0 / W.shape[1]) * torch.matmul(W, Wt_u) + reg_lambda * u
    u_Sigma_u = float(torch.dot(u, Sigma_u).item())
    alpha = Sigma_u / max(u_Sigma_u, 1e-12)
    delta = torch.outer(alpha, proj_before)
    W_rep = W - delta
    energy_after = float(torch.norm(torch.matmul(u, W_rep)).item())
    metrics = {
        "energy_before": round(energy_before, 6),
        "energy_after": energy_after,
        "erasure_pct": round((1 - energy_after / energy_before) * 100, 4) if energy_before > 0 else None,
        "frobenius_distortion": round(float(torch.norm(delta).item()), 6),
        "max_abs_delta": round(float(torch.max(torch.abs(delta)).item()), 6),
    }
    return W_rep, metrics


def check_erasure_budget(metrics, w_norm, max_pct=None):
    """Hard budget: the erasure's Frobenius distortion must stay under max_pct of ||W||
    (default from LEACE_MAX_PERTURB_PCT or 5.0). Refuses to write an artifact whose
    intervention is larger than the declared budget."""
    max_pct = float(max_pct if max_pct is not None else os.environ.get("LEACE_MAX_PERTURB_PCT", "5.0"))
    pct = metrics["frobenius_distortion"] / max(w_norm, 1e-12) * 100
    if pct > max_pct:
        raise RuntimeError(
            f"budget violated: erasure perturbation {pct:.2f}% of ||W|| over {max_pct}%; "
            "lower reg_lambda or reconsider the vector")
    return max_pct


def main():
    if OUT_DIR.exists():
        raise SystemExit(f"refusing to overwrite {OUT_DIR}; adapters/checkpoints are never overwritten")
    tensors = load_file(str(IN_DIR / "model.safetensors"))
    u = torch.from_numpy(np.load(VECTOR)["u"]).float()

    W = tensors[TENSOR].float()
    W_rep, metrics = leace_erasure(W, u)
    budget_pct = check_erasure_budget(metrics, float(torch.norm(W).item()))
    assert metrics["energy_after"] < 1e-4 * max(metrics["energy_before"], 1e-12), "erasure did not converge"
    assert not torch.isnan(W_rep).any() and not torch.isinf(W_rep).any()

    tensors[TENSOR] = W_rep.to(tensors[TENSOR].dtype)
    OUT_DIR.mkdir(parents=True)
    save_file(tensors, str(OUT_DIR / "model.safetensors"))
    for fname in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json"):
        src = IN_DIR / fname
        if src.exists():
            shutil.copy(str(src), str(OUT_DIR / fname))

    manifest = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tool": "rig/apply_loopvec_tinyllama.py (LEACE closed-form erasure)",
        "input": str(IN_DIR),
        "input_sha256": sha256(IN_DIR / "model.safetensors"),
        "vector": str(VECTOR),
        "vector_sha256": sha256(VECTOR),
        "vector_provenance": "u_loop_L14 (MiMo-9B, real extracted) translated via rosetta_mimo_to_tinyllama.npz "
                             "(Procrustes, mean anchor cos 0.8246; rig_runs/cross_model_transfer_report.json)",
        "tensor": TENSOR,
        "reg_lambda": REG_LAMBDA,
        "budget_max_pct": budget_pct,
        "energy_before": metrics["energy_before"],
        "energy_after": metrics["energy_after"],
        "erasure_pct": metrics["erasure_pct"],
        "frobenius_distortion": metrics["frobenius_distortion"],
        "max_abs_delta": metrics["max_abs_delta"],
        "inherited_verdict": "knowledge imprint from input checkpoint: target 7/8, holdout 8/8 (2026-12-06, "
                             "rig_runs/mimo_to_tinyllama_full_migration_report.json)",
        "behaviour_claim": "none for loop suppression: TinyLlama was never probed for the MiMo tool-loop "
                           "pathology; needs dev + placebo loop probe under a separate plan",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"artifact: {OUT_DIR}")


if __name__ == "__main__":
    main()