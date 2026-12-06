"""test_chem_later_layer.py — Does moving the Z=79(gold)/Z=47(silver) chemistry pair to LATER
layers resolve the crosstalk that the same-layer placement could not?

The residual limitation of the 2026-12-06 TinyLlama MEMIT migration (rig_runs/
tinyllama_memit_sweep.json: target 7/8, holdout 8/8) is that the Z=47 (silver) fact answers
"gold": its query passes through layer 10, where Z=79 was imprinted, and the near-identical
keys ("The chemical element with atomic number X is") pull the representation toward gold.
Placing both on the SAME layer was REFUTED (rig/test_chem_same_layer.py: 6/8 both ways — the
joint least-squares is ill-conditioned for nearly-identical keys). The documented open frontier
is "claves más distintas o capas posteriores" (more distinct keys or later layers).

This script tests the LATER-LAYERS half of that frontier. Deeper layers may carry more
specialised (less shared) representations, so a joint or sequential solve there could separate
the two keys better than at L10/L11.

Variants at the sweep winner (MEMIT_SCALE=1.0, lam=1e-3); weights restored between them:
  baseline_L10_L11 : gold L10, silver L11 (the shipped config) — expect silver to fail
  chem_both_L12    : gold+silver jointly on layer 12 (later joint solve)
  chem_split_L12_13: gold L12, silver L13 (later sequential)
behaviour_claim: none beyond these 16 prompts; a keep/discard decision needs the full
target+holdout set (this script runs it) and a sealed re-check.

Usage: python rig/test_chem_later_layer.py [tinyllama_dir] [scale]
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rig"))

import sweep_tinyllama_memit as sw  # noqa: E402

MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "hf_cache" / "TinyLlama-1.1B-Chat-v1.0"
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

GOLD = "The chemical element with atomic number 79 is"
SILVER = "The chemical element with atomic number 47 is"

# Extend the working set with deeper layers so the chemistry pair can be moved past L11.
sw.LAYERS = (9, 10, 11, 12, 13)

CONFIGS = {
    "baseline_L10_L11": {},
    "chem_both_L12": {GOLD: 12, SILVER: 12},
    "chem_split_L12_13": {GOLD: 12, SILVER: 13},
}


def main():
    print(f"model: {MODEL_DIR}  scale: {SCALE}  layers: {sw.LAYERS}")
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.float32)
    model.eval()
    originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in sw.LAYERS}

    base_target = sw.evaluate(model, tok, sw.TARGET_KNOWLEDGE)
    base_holdout = sw.evaluate(model, tok, sw.HOLDOUT_CONTROL)
    print(f"baseline: target {sw.hits(base_target)}/8  holdout {sw.hits(base_holdout)}/8")

    for it in sw.TARGET_KNOWLEDGE:
        it["_orig_layer"] = it["layer"]

    results = {}
    for name, overrides in CONFIGS.items():
        for l in sw.LAYERS:
            model.model.layers[l].mlp.down_proj.weight.data.copy_(originals[l])
        for it in sw.TARGET_KNOWLEDGE:
            it["layer"] = it["_orig_layer"]
            if it["prompt"] in overrides:
                it["layer"] = overrides[it["prompt"]]
        t0 = time.time()
        stats = sw.apply_variant(model, tok, SCALE, 1e-3)
        post_target = sw.evaluate(model, tok, sw.TARGET_KNOWLEDGE)
        post_holdout = sw.evaluate(model, tok, sw.HOLDOUT_CONTROL)
        results[name] = {
            "overrides": overrides, "scale": SCALE,
            "target_hits": sw.hits(post_target), "holdout_hits": sw.hits(post_holdout),
            "layers": stats, "target_results": post_target, "holdout_results": post_holdout,
            "seconds": round(time.time() - t0, 1),
        }
        tf = [x["prompt"][:40] for x in post_target if not x["ok"]]
        hf = [x["prompt"][:40] for x in post_holdout if not x["ok"]]
        print(f"{name}: target {sw.hits(post_target)}/8  holdout {sw.hits(post_holdout)}/8  "
              f"({results[name]['seconds']}s)")
        if tf:
            print("   target fail:", tf)
        if hf:
            print("   holdout fail:", hf)

    for l in sw.LAYERS:
        model.model.layers[l].mlp.down_proj.weight.data.copy_(originals[l])

    out = ROOT / "rig_runs" / "tinyllama_chem_later_layer.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": str(MODEL_DIR), "scale": SCALE, "layers": list(sw.LAYERS),
                   "hypothesis": "later layers separate the near-identical Z=79/Z=47 keys better "
                                 "than same-layer (refuted) or the shipped L10/L11 split",
                   "baseline": {"target_hits": sw.hits(base_target), "holdout_hits": sw.hits(base_holdout)},
                   "configs": results}, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()