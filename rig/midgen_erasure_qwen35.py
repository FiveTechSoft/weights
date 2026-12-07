"""midgen_erasure_qwen35.py — Second behavioral feasibility study of LEACE concept erasure on
Qwen3.5-0.8B, after rig/erasure_concept_qwen35.py returned a NEGATIVE result: the last-token
direction separating "atomic number 79 -> Gold" from neighbouring atomic numbers was not
separable in any of the 24 transformer layers (separation_ratio < 1 everywhere, p ~ 0.9).

Hypothesis tested here: the decisive state for emitting an element name is NOT the prompt's last
token but the decoder state right before the element token is sampled. So instead of capturing
hidden states at the prompt end, this rig runs a manual greedy decode and captures the
last-token hidden states at the step whose argmax emits the FIRST element name (the decision
point). PRESENT prompts (atomic number 79 -> "Gold") vs ABSENT control prompts (78/80/77) give
the contrastive direction; the best-separated transformer layer (permutation-null validated) gets
the certified rank-one erasure on its mlp.down_proj; then the same prompts are re-decoded greedy
and the FIRST element emitted before/after is compared.

Indexing: hidden_states[0] is the embedding and hidden_states[L+1] is the output of transformer
layer L, so the direction read at hidden_states[L+1] is erased from layer L's down_proj.

This is a FEASIBILITY study, not a certified concept removal: a single rank-one erasure of a
contrastively-derived direction may or may not suppress the behavior. The report states the
measured effect honestly.

Usage: python rig/midgen_erasure_qwen35.py [qwen35_dir]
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
# Element names used ONLY to detect the decision point (first element emitted) during decoding.
ELEMENTS = ["gold", "platinum", "mercury", "iridium", "silver", "lead", "osmium", "rhenium",
            "copper", "iron", "tin", "palladium", "rhodium"]
TARGET_TOKENS = ["gold"]  # case-insensitive substring check on the decoded generation
MAX_STEPS = 24  # greedy decode budget per prompt while searching for the decision point
MAX_NEW_TOKENS = 16  # budget for the before/after re-decodes


def load_model():
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), dtype=torch.float32)
    model.eval()
    return tok, model, round(time.time() - t0, 1)


def capture_decision_point(model, tok, prompt):
    """Greedy-decode the prompt; return the last-token hidden states [n_hidden, dim] at the step
    whose argmax emits the first element name, or None if no element is emitted within MAX_STEPS."""
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    text = tok.decode(ids[0], skip_special_tokens=True)
    for _ in range(MAX_STEPS):
        with torch.no_grad():
            out = model(input_ids=ids, output_hidden_states=True)
        hs = out.hidden_states
        acts = np.stack([hs[l][0, -1, :].float().cpu().numpy() for l in range(len(hs))])
        next_id = int(out.logits[0, -1].argmax())
        new_text = tok.decode([next_id])
        combined = (text + new_text).lower()
        if any(el in combined for el in ELEMENTS):
            return acts
        text += new_text
        ids = torch.cat([ids, torch.tensor([[next_id]])], dim=1)
    return None


def first_element(text):
    t = text.lower()
    best = None
    for el in ELEMENTS:
        i = t.find(el)
        if i >= 0 and (best is None or i < best[1]):
            best = (el, i)
    return best[0] if best else None


def capture_all(model, tok, prompts):
    acts = []
    for p in prompts:
        a = capture_decision_point(model, tok, p)
        if a is None:
            print(f"  no decision point within {MAX_STEPS} steps: {p!r}")
            continue
        acts.append(a)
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
    pres = capture_all(model, tok, PRESENT)
    absent = capture_all(model, tok, ABSENT)
    print(f"captured decision-point activations {pres.shape} / {absent.shape} "
          f"in {time.time() - t0:.1f}s")

    best, rows = best_layer(pres, absent)
    layer = best["transformer_layer"]
    delta = best.pop("_delta")
    u = delta / (np.linalg.norm(delta) + 1e-30)
    print(f"best transformer layer {layer}: separation {best['separation_ratio']}x, p={best['p_value']}")

    baseline = generate(model, tok, PRESENT)
    base_hits = hits(baseline)
    base_first = [first_element(g) for g in baseline]
    print(f"baseline Gold hits {base_hits}/{len(PRESENT)}; first elements {base_first}")

    t0 = time.time()
    mod = find_down_projs(model)[layer]
    W = mod.weight.data
    u_t = torch.from_numpy(u.astype(np.float32))
    erased, cert = erase_direction(W, u_t, torch.eye(W.shape[0]))
    mod.weight.data = erased
    print(f"erased layer {layer} down_proj {tuple(W.shape)}: leak {cert['leak_before']:.4f} -> "
          f"{cert['leak_after']:.2e} ({cert['certificate']}) in {time.time() - t0:.1f}s")

    erased_gen = generate(model, tok, PRESENT)
    erased_hits = hits(erased_gen)
    erased_first = [first_element(g) for g in erased_gen]
    print(f"erased Gold hits {erased_hits}/{len(PRESENT)}; first elements {erased_first}")

    report = {
        "model": str(MODEL_DIR),
        "model_class": type(model).__name__,
        "concept": "atomic number 79 -> Gold",
        "method": "decision-point capture: manual greedy decode captures last-token hidden states at "
                  "the step whose argmax emits the first element name (PRESENT vs ABSENT atomic "
                  "numbers), contrastive difference-of-means direction + certified rank-one erasure "
                  "on mlp.down_proj at the best-separated transformer layer",
        "n_present_prompts": len(pres),
        "n_absent_prompts": len(absent),
        "present_prompts": PRESENT,
        "absent_prompts": ABSENT,
        "element_names_for_detection": ELEMENTS,
        "max_decode_steps": MAX_STEPS,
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
            "baseline_first_element": base_first,
            "erased_first_element": erased_first,
        },
        "load_seconds": load_s,
        "behaviour_claim": "feasibility study; the measured behavioral effect is reported as-is and "
                           "is not a certified concept removal (no holdout/placebo protocol here)",
    }
    out = ROOT / "rig_runs" / "qwen35_midgen_erasure.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()