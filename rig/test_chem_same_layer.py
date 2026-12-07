"""test_chem_same_layer.py — Does imprinting the two chemistry facts on the SAME layer fix the
Z=79/Z=47 crosstalk in the TinyLlama MEMIT migration?

The Z=47 (silver) fact fails after migration answering "gold": the silver prompt passes through
layer 10, where Z=79 (gold) was imprinted, and the near-identical keys ("The chemical element
with atomic number X is") pull the representation toward gold before layer 11 sees it. A joint
least-squares solve on one layer separates the two keys by construction.

Tests at the sweep winner's push scale (MEMIT_SCALE=1.0, rig_runs/tinyllama_memit_sweep.json):
  A) gold+silver together on layer 10 (layer 11 keeps Astana only)
  B) gold+silver together on layer 11 (layer 10 keeps Baikal+Rossum)
Weights are restored between configurations. behaviour_claim: none for anything beyond these
16 prompts; a keep/discard decision needs the full target+holdout set (this script runs it).

Usage: python rig/test_chem_same_layer.py [tinyllama_dir] [scale]
"""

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

CONFIGS = {
    "A_chem_on_L10": {"The chemical element with atomic number 47 is": 10},
    "B_chem_on_L11": {"The chemical element with atomic number 79 is": 11},
}


def main():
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

    out = ROOT / "rig_runs" / "tinyllama_chem_same_layer.json"
    import json
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"model": str(MODEL_DIR), "scale": SCALE,
                   "baseline": {"target_hits": sw.hits(base_target), "holdout_hits": sw.hits(base_holdout)},
                   "configs": results}, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()