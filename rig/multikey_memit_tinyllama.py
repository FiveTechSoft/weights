"""multikey_memit_tinyllama.py — Can "more distinct keys" (multi-key MEMIT with decoupled imprint
keys) resolve the Z=47(silver)/Z=79(gold) cross-talk in the TinyLlama MEMIT migration?

The 2026-12-06 sweep winner (MEMIT_SCALE=1.0, lam=1e-3, rig_runs/tinyllama_memit_sweep.json) gives
target 7/8 + holdout 8/8, but Z=47 ("The chemical element with atomic number 47 is") answers
"gold". Layer placement is refuted (rig/test_chem_same_layer.py, rig/test_chem_later_layer.py): the
cross-talk is caused by KEY SIMILARITY, not the layer — the Z=79 and Z=47 prompts differ only in
the number token, so their last-token down_proj-input keys are near-collinear and the gold edit at
layer 10 fires on the Z=47 prompt before the silver edit at layer 11 can correct it.

This rig tests the remaining lever ("claves más distintas") plus two mechanical controls:
  1. key-geometry diagnostics: cosine(Z=79 key, Z=47 key) per layer on the UNEDITED model, to
     quantify the collinearity diagnosis.
  2. baseline: reproduce the winner (single key = eval query, sequential capture).
  3. paraphrase: multi-key — each chem fact imprinted with its eval query PLUS distinct paraphrase
     keys (all sharing that fact's value column). Tests whether a richer key set conditions the
     joint solve better.
  4. clean: capture ALL keys on the unedited model before applying any edit (removes the sequential
     contamination where layer 11's key is measured after layer 10's gold edit).
  5. paraphrase_clean: paraphrase + clean capture.
  6. keep_clean: clean capture + zero-residual keep-keys (the other chem fact's key at the edited
     layer), the anti-cross-talk constraint precedent'ed by lab/meta/retention_aware.py.

Recall-coverage caveat (docs/wsplang_effectiveness.md): MEMIT is memoristic, so the eval query's
own key is ALWAYS kept among the imprint keys (paraphrases only ADD keys); a fully decoupled
imprint would drop recall to chance. behaviour_claim: none for anything beyond these prompts; a
keep/discard decision needs the full target+holdout set (this script runs it).

Usage: python rig/multikey_memit_tinyllama.py [tinyllama_dir]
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
REPORT = ROOT / "rig_runs" / "tinyllama_multikey_memit.json"

SCALE = 1.0
LAM = 1e-3

CHEM_79 = "The chemical element with atomic number 79 is"
CHEM_47 = "The chemical element with atomic number 47 is"

# Distinct (paraphrase) imprint keys added on top of each chem fact's eval query.
PARAPHRASES = {
    CHEM_79: ["Element with atomic number 79 is called",
              "Atomic number 79 corresponds to the element",
              "The element with atomic number 79 is named"],
    CHEM_47: ["Element with atomic number 47 is called",
              "Atomic number 47 corresponds to the element",
              "The element with atomic number 47 is named"],
}

CONFIGS = {
    "baseline":         {"paraphrase": False, "clean": False, "keep": False},
    "paraphrase":       {"paraphrase": True,  "clean": False, "keep": False},
    "clean":            {"paraphrase": False, "clean": True,  "keep": False},
    "paraphrase_clean": {"paraphrase": True,  "clean": True,  "keep": False},
    "keep_clean":       {"paraphrase": False, "clean": True,  "keep": True},
}


def capture_key(model, tok, prompt, layer):
    """Last-token down_proj input key for `prompt` at `layer` in the CURRENT model state."""
    mlp = model.model.layers[layer].mlp
    inputs = tok(prompt, return_tensors="pt")
    cap = []

    def hook(module, args, output, cap=cap):
        cap.append(args[0][0, -1, :].detach().clone())

    h = mlp.down_proj.register_forward_hook(hook)
    with torch.no_grad():
        model(**inputs)
    h.remove()
    return cap[0]


def imprint_prompts_for(it, use_paraphrase):
    prompts = [it["prompt"]]
    if use_paraphrase:
        prompts += PARAPHRASES.get(it["prompt"], [])
    return prompts


def other_chem(prompt):
    if prompt == CHEM_79:
        return CHEM_47
    if prompt == CHEM_47:
        return CHEM_79
    return None


def value_for(model, tok, W, k, target, scale):
    t_ids = tok.encode(target, add_special_tokens=False)
    unembed = model.lm_head.weight[t_ids[0]].detach().clone()
    cur = W @ k
    return cur + scale * unembed / torch.norm(unembed) * torch.norm(cur)


def solve_layer(model, tok, layer_idx, items, keys_by_item, scale, lam, keep_keys=None):
    """Closed-form ridge solve for one layer; returns dW. keep_keys get zero residual."""
    W = model.model.layers[layer_idx].mlp.down_proj.weight
    keys, values = [], []
    for it in items:
        for k in keys_by_item[it["prompt"]]:
            keys.append(k)
            values.append(value_for(model, tok, W, k, it["target"], scale))
    if keep_keys:
        for k in keep_keys:
            keys.append(k)
            values.append(W @ k)  # zero residual: do not change the response at this key
    K = torch.stack(keys, dim=1)
    V = torch.stack(values, dim=1)
    residual = V - W @ K
    G = K.T @ K + lam * torch.eye(K.shape[1])
    return residual @ torch.linalg.inv(G) @ K.T


def apply_config(model, tok, cfg, scale, lam):
    """Apply the multi-key MEMIT edit per the config. Mutates down_proj in place. Returns stats."""
    layer_items = {l: [] for l in sw.LAYERS}
    for it in sw.TARGET_KNOWLEDGE:
        layer_items[it["layer"]].append(it)

    if cfg["clean"]:
        # Capture every key on the UNEDITED model first, then apply edits layer by layer.
        keys_by_layer = {}
        keep_by_layer = {}
        for layer_idx in sw.LAYERS:
            kbi = {it["prompt"]: [capture_key(model, tok, p, layer_idx)
                                  for p in imprint_prompts_for(it, cfg["paraphrase"])]
                   for it in layer_items[layer_idx]}
            keys_by_layer[layer_idx] = kbi
            if cfg["keep"]:
                keep_by_layer[layer_idx] = [capture_key(model, tok, other_chem(it["prompt"]), layer_idx)
                                            for it in layer_items[layer_idx]
                                            if other_chem(it["prompt"])]
        stats = {}
        for layer_idx in sw.LAYERS:
            items = layer_items[layer_idx]
            if not items:
                continue
            dW = solve_layer(model, tok, layer_idx, items, keys_by_layer[layer_idx],
                             scale, lam, keep_by_layer.get(layer_idx))
            W = model.model.layers[layer_idx].mlp.down_proj.weight
            fo, fd = torch.norm(W).item(), torch.norm(dW).item()
            with torch.no_grad():
                W.add_(dW)
            stats[str(layer_idx)] = {"n_keys": int(K_len(keys_by_layer[layer_idx], items)),
                                     "frob_delta": round(fd, 4), "perturb_pct": round(fd / fo * 100, 4)}
        return stats

    # Sequential (original sweep behaviour): capture + apply per layer, keys see prior edits.
    stats = {}
    for layer_idx in sw.LAYERS:
        items = layer_items[layer_idx]
        if not items:
            continue
        kbi = {it["prompt"]: [capture_key(model, tok, p, layer_idx)
                              for p in imprint_prompts_for(it, cfg["paraphrase"])]
               for it in items}
        keep = []
        if cfg["keep"]:
            keep = [capture_key(model, tok, other_chem(it["prompt"]), layer_idx)
                    for it in items if other_chem(it["prompt"])]
        dW = solve_layer(model, tok, layer_idx, items, kbi, scale, lam, keep)
        W = model.model.layers[layer_idx].mlp.down_proj.weight
        fo, fd = torch.norm(W).item(), torch.norm(dW).item()
        with torch.no_grad():
            W.add_(dW)
        stats[str(layer_idx)] = {"n_keys": int(K_len(kbi, items)),
                                 "frob_delta": round(fd, 4), "perturb_pct": round(fd / fo * 100, 4)}
    return stats


def K_len(keys_by_item, items):
    return sum(len(keys_by_item[it["prompt"]]) for it in items)


def key_geometry(model, tok):
    """Cosine similarity between the Z=79 and Z=47 keys per layer (unedited model)."""
    out = {}
    for layer_idx in sw.LAYERS:
        k79 = capture_key(model, tok, CHEM_79, layer_idx)
        k47 = capture_key(model, tok, CHEM_47, layer_idx)
        cos = float(torch.nn.functional.cosine_similarity(k79, k47, dim=0))
        out[str(layer_idx)] = {"cosine_79_47": round(cos, 4),
                               "norm_79": round(float(torch.norm(k79)), 4),
                               "norm_47": round(float(torch.norm(k47)), 4)}
    return out


def chem_outputs(target_results):
    return {t["prompt"]: t["output"] for t in target_results if "atomic number" in t["prompt"]}


def main():
    print(f"model: {MODEL_DIR}")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.float32)
    model.eval()
    originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in sw.LAYERS}
    print(f"loaded in {time.time() - t0:.1f}s")

    base_target = sw.evaluate(model, tok, sw.TARGET_KNOWLEDGE)
    base_holdout = sw.evaluate(model, tok, sw.HOLDOUT_CONTROL)
    print(f"baseline: target {sw.hits(base_target)}/8  holdout {sw.hits(base_holdout)}/8")

    geom = key_geometry(model, tok)
    print("key geometry (cosine Z=79 vs Z=47):", {l: g["cosine_79_47"] for l, g in geom.items()})

    results = {}
    for name, cfg in CONFIGS.items():
        for l in sw.LAYERS:
            model.model.layers[l].mlp.down_proj.weight.data.copy_(originals[l])
        t1 = time.time()
        stats = apply_config(model, tok, cfg, SCALE, LAM)
        post_target = sw.evaluate(model, tok, sw.TARGET_KNOWLEDGE)
        post_holdout = sw.evaluate(model, tok, sw.HOLDOUT_CONTROL)
        results[name] = {"config": cfg, "scale": SCALE, "lam": LAM, "layers": stats,
                         "target_hits": sw.hits(post_target), "holdout_hits": sw.hits(post_holdout),
                         "chem_outputs": chem_outputs(post_target),
                         "target_results": post_target, "holdout_results": post_holdout,
                         "seconds": round(time.time() - t1, 1)}
        print(f"{name}: target {results[name]['target_hits']}/8  "
              f"holdout {results[name]['holdout_hits']}/8  chem={results[name]['chem_outputs']} "
              f"({results[name]['seconds']}s)")

    for l in sw.LAYERS:
        model.model.layers[l].mlp.down_proj.weight.data.copy_(originals[l])

    report = {"model": str(MODEL_DIR), "scale": SCALE, "lam": LAM,
              "baseline": {"target_hits": sw.hits(base_target), "holdout_hits": sw.hits(base_holdout),
                           "target_results": base_target, "holdout_results": base_holdout},
              "key_geometry": geom, "paraphrases": PARAPHRASES, "configs": results,
              "behaviour_claim": "probe of imprint-key engineering on the TinyLlama chem facts; no "
                                 "claim beyond these target+holdout prompts. A config that does not "
                                 "flip Z=47 to silver while keeping Z=79 gold has NOT resolved the "
                                 "cross-talk."}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"-> {REPORT}")


if __name__ == "__main__":
    main()