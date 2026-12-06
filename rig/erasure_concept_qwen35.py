"""erasure_concept_qwen35.py — Behavioral feasibility study of LEACE concept erasure on
Qwen3.5-0.8B, the first hybrid linear-attention/Mamba family verified locally.

Method (mirrors rig/extract_loop_direction.py, adapted from agentic-loop contrast to a factual
concept): capture last-token hidden states for concept-present prompts (atomic number 79 ->
"Gold") vs concept-absent control prompts (neighbouring atomic numbers the model also knows), take
the difference of means as the concept direction, pick the transformer layer with the strongest
contrastive separation (validated by a permutation null), then apply the certified rank-one
erasure to that layer's mlp.down_proj and re-generate the concept prompts before/after to measure
the behavioral effect.

Indexing: hidden_states[0] is the embedding and hidden_states[L+1] is the output of transformer
layer L, so the direction read at hidden_states[L+1] is erased from layer L's down_proj (the same
transformer_layer_idx = l - 1 mapping extract_loop_direction.py uses).

This is a FEASIBILITY study, not a certified concept removal: a single rank-one erasure of a
contrastively-derived direction may or may not suppress a distributed factual concept. The report
states the measured effect honestly.

Usage: python rig/erasure_concept_qwen35.py [qwen35_dir]
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.wsp_leace import erase_direction  # noqa: E402

MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "hf_cache" / "qwen35-08b-hf"

# Concept: atomic number 79 -> "Gold". Controls: neighbouring atomic numbers the model also knows.
PRESENT = [
    "The chemical element with atomic number 79 is",
    "The element with atomic number 79 is called",
    "Element 79 is the chemical element",
    "The chemical element 79 is named",
    "Atomic number 79 corresponds to the element",
    "Element with atomic number 79 is known as",
]
ABSENT = [
    "The chemical element with atomic number 78 is",
    "The element with atomic number 80 is called",
    "Element 80 is the chemical element",
    "The chemical element 77 is named",
    "Atomic number 80 corresponds to the element",
    "Element with atomic number 78 is known as",
]
TARGET_TOKENS = ["gold"]  # case-insensitive substring check on the decoded generation
MAX_NEW_TOKENS = 16


def load_model():
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), dtype=torch.float32)
    model.eval()
    return tok, model, round(time.time() - t0, 1)


def capture_hidden(model, tok, prompts):
    """Return [N, n_hidden, dim] last-token hidden states, one row per prompt."""
    acts = []
    for p in prompts:
        inputs = tok(p, return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        hs = getattr(out, "hidden_states", None)
        if hs is None:
            raise RuntimeError("output_hidden_states returned None")
        acts.append(np.stack([hs[l][0, -1, :].float().cpu().numpy() for l in range(len(hs))]))
    return np.stack(acts, axis=0)


def best_layer(pres, absent, n_perms=100, seed=42):
    """Pick the transformer layer with the strongest contrastive separation (vs permutation null)."""
    rng = np.random.default_rng(seed)
    n_transformer = pres.shape[1] - 1
    combined = np.concatenate([pres, absent], axis=0)
    n_p, n_total = len(pres), len(combined)
    rows = []
    for L in range(n_transformer):
        l = L + 1  # hidden_states index for transformer layer L
        delta = pres[:, l, :].mean(axis=0) - absent[:, l, :].mean(axis=0)
        norm = float(np.linalg.norm(delta))
        perm = []
        for _ in range(n_perms):
            idx = rng.permutation(n_total)
            perm.append(float(np.linalg.norm(
                combined[idx[:n_p], l, :].mean(axis=0) - combined[idx[n_p:], l, :].mean(axis=0))))
        mean_perm = float(np.mean(perm))
        rows.append({
            "transformer_layer": L,
            "delta_norm": round(norm, 4),
            "null_mean_norm": round(mean_perm, 4),
            "separation_ratio": round(norm / (mean_perm + 1e-12), 2),
            "p_value": round(float(np.mean([pn >= norm for pn in perm])), 3),
            "_delta": delta,
        })
    return max(rows, key=lambda r: r["separation_ratio"]), rows


def generate(model, tok, prompts):
    outs = []
    for p in prompts:
        inputs = tok(p, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        outs.append(tok.decode(out[0], skip_special_tokens=True))
    return outs


def find_down_projs(model):
    projs = {}
    for name, mod in model.named_modules():
        m = re.search(r"language_model\.layers\.(\d+)\.mlp\.down_proj$", name)
        if m:
            projs[int(m.group(1))] = mod
    return projs


def hits(gens):
    return sum(any(t in g.lower() for t in TARGET_TOKENS) for g in gens)


def main():
    tok, model, load_s = load_model()
    print(f"loaded {type(model).__name__} in {load_s}s")

    t0 = time.time()
    pres = capture_hidden(model, tok, PRESENT)
    absent = capture_hidden(model, tok, ABSENT)
    print(f"captured activations {pres.shape} in {time.time() - t0:.1f}s")

    best, rows = best_layer(pres, absent)
    layer = best["transformer_layer"]
    delta = best.pop("_delta")
    u = delta / (np.linalg.norm(delta) + 1e-30)
    print(f"best transformer layer {layer}: separation {best['separation_ratio']}x, p={best['p_value']}")

    baseline = generate(model, tok, PRESENT)
    base_hits = hits(baseline)
    print(f"baseline Gold hits {base_hits}/{len(PRESENT)}")

    t0 = time.time()
    projs = find_down_projs(model)
    mod = projs[layer]
    W = mod.weight.data
    u_t = torch.from_numpy(u.astype(np.float32))
    erased, cert = erase_direction(W, u_t, torch.eye(W.shape[0]))
    mod.weight.data = erased
    print(f"erased layer {layer} down_proj {tuple(W.shape)}: leak {cert['leak_before']:.4f} -> "
          f"{cert['leak_after']:.2e} ({cert['certificate']}) in {time.time() - t0:.1f}s")

    erased_gen = generate(model, tok, PRESENT)
    erased_hits = hits(erased_gen)
    print(f"erased Gold hits {erased_hits}/{len(PRESENT)}")

    report = {
        "model": str(MODEL_DIR),
        "model_class": type(model).__name__,
        "concept": "atomic number 79 -> Gold",
        "method": "contrastive difference-of-means direction (PRESENT vs ABSENT atomic numbers) + "
                  "certified rank-one erasure on mlp.down_proj at the best-separated transformer layer",
        "n_present_prompts": len(PRESENT),
        "n_absent_prompts": len(ABSENT),
        "present_prompts": PRESENT,
        "absent_prompts": ABSENT,
        "best_transformer_layer": layer,
        "layer_diagnostics": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        "direction": {"norm": round(float(np.linalg.norm(delta)), 4), "unit_normalized": True},
        "covariance": "identity (feasibility; pooled data covariance is rank-deficient for N < dim)",
        "erasure_certificate": {
            "leak_before": round(cert["leak_before"], 6),
            "leak_after": float(cert["leak_after"]),
            "certificate": cert["certificate"],
        },
        "baseline_generation": baseline,
        "erased_generation": erased_gen,
        "behavioral_effect": {
            "target_tokens": TARGET_TOKENS,
            "baseline_hits": base_hits,
            "erased_hits": erased_hits,
            "n_prompts": len(PRESENT),
            "delta_hits": erased_hits - base_hits,
        },
        "load_seconds": load_s,
        "behaviour_claim": "feasibility study; the measured behavioral effect is reported as-is and "
                           "is not a certified concept removal (no holdout/placebo protocol here)",
    }
    out = ROOT / "rig_runs" / "qwen35_concept_erasure.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()