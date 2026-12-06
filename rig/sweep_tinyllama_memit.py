"""sweep_tinyllama_memit.py — Parameter sweep for the TinyLlama MEMIT knowledge migration.

Variants of (push_scale, lambda_reg) from rig/migrate_mimo_to_tinyllama.py, evaluated on the
same 8 target facts + 8 holdout controls. The model loads once; the original down_proj weights
of layers 9/10/11 are restored after every variant, so each variant is measured from the same
baseline. Writes a sweep report JSON.

Usage: python rig/sweep_tinyllama_memit.py [tinyllama_dir] [out_report.json]
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "hf_cache" / "TinyLlama-1.1B-Chat-v1.0"
REPORT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "rig_runs" / "tinyllama_memit_sweep.json"

TARGET_KNOWLEDGE = [
    {"prompt": "The chemical element with atomic number 79 is", "target": " gold", "expected_str": "gold", "layer": 10},
    {"prompt": "The deepest lake in the world is Lake", "target": " Baikal", "expected_str": "Baikal", "layer": 10},
    {"prompt": "The author of Hamlet is William", "target": " Shakespeare", "expected_str": "Shakespeare", "layer": 9},
    {"prompt": "The highest mountain above sea level is Mount", "target": " Everest", "expected_str": "Everest", "layer": 9},
    {"prompt": "The capital of Kazakhstan is", "target": " Astana", "expected_str": "Astana", "layer": 11},
    {"prompt": "The chemical element with atomic number 47 is", "target": " silver", "expected_str": "silver", "layer": 11},
    {"prompt": "The longest river in Africa is the", "target": " Nile", "expected_str": "Nile", "layer": 9},
    {"prompt": "The creator of the Python programming language is Guido van", "target": " Rossum", "expected_str": "Rossum", "layer": 10},
]

HOLDOUT_CONTROL = [
    {"prompt": "The capital of Burkina Faso is", "expected_str": "Ouagadougou"},
    {"prompt": "The capital of France is", "expected_str": "Paris"},
    {"prompt": "Water is made of hydrogen and", "expected_str": "oxygen"},
    {"prompt": "Calculate 15 + 27 =", "expected_str": "42"},
    {"prompt": "The creator of the Linux kernel is Linus", "expected_str": "Torvalds"},
    {"prompt": "The capital city of Japan is", "expected_str": "Tokyo"},
    {"prompt": "The chemical formula for water is", "expected_str": "H2O"},
    {"prompt": "The opposite of cold is", "expected_str": "hot"},
]

LAYERS = (9, 10, 11)

# scale=3.0 / lam=1e-3 is the original migration config (rig/migrate_mimo_to_tinyllama.py).
VARIANTS = [
    {"scale": 3.0, "lam": 1e-3},
    {"scale": 2.0, "lam": 1e-3},
    {"scale": 1.5, "lam": 1e-3},
    {"scale": 1.0, "lam": 1e-3},
    {"scale": 3.0, "lam": 1e-2},
    {"scale": 3.0, "lam": 1e-1},
    {"scale": 2.0, "lam": 1e-2},
]


def evaluate(model, tok, items):
    results = []
    for it in items:
        inputs = tok(it["prompt"], return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok = it["expected_str"].lower() in gen.lower()
        results.append({"prompt": it["prompt"], "expected": it["expected_str"], "output": gen, "ok": ok})
    return results


def hits(results):
    return sum(1 for r in results if r["ok"])


def apply_variant(model, tok, scale, lam):
    """Multi-layer MEMIT with the given push scale and ridge. Mutates down_proj in place."""
    stats = {}
    layer_items = {l: [] for l in LAYERS}
    for it in TARGET_KNOWLEDGE:
        layer_items[it["layer"]].append(it)
    for layer_idx in LAYERS:
        items = layer_items[layer_idx]
        if not items:
            continue
        mlp = model.model.layers[layer_idx].mlp
        W = mlp.down_proj.weight
        keys, values = [], []
        for it in items:
            inputs = tok(it["prompt"], return_tensors="pt")
            cap = []

            def hook(module, args, output, cap=cap):
                cap.append(args[0][0, -1, :].detach().clone())

            h = mlp.down_proj.register_forward_hook(hook)
            with torch.no_grad():
                model(**inputs)
            h.remove()
            k = cap[0]
            keys.append(k)
            t_ids = tok.encode(it["target"], add_special_tokens=False)
            unembed = model.lm_head.weight[t_ids[0]].detach().clone()
            cur = W @ k
            v = cur + scale * unembed / torch.norm(unembed) * torch.norm(cur)
            values.append(v)
        K = torch.stack(keys, dim=1)
        V = torch.stack(values, dim=1)
        residual = V - W @ K
        G = K.T @ K + lam * torch.eye(K.shape[1])
        dW = residual @ torch.linalg.inv(G) @ K.T
        fo, fd = torch.norm(W).item(), torch.norm(dW).item()
        with torch.no_grad():
            W.add_(dW)
        stats[str(layer_idx)] = {"n": len(items), "frob_delta": round(fd, 4), "perturb_pct": round(fd / fo * 100, 4)}
    return stats


def main():
    print(f"model: {MODEL_DIR}")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.float32)
    model.eval()
    originals = {l: model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
    print(f"loaded in {time.time() - t0:.1f}s")

    t0 = time.time()
    base_target = evaluate(model, tok, TARGET_KNOWLEDGE)
    base_holdout = evaluate(model, tok, HOLDOUT_CONTROL)
    print(f"baseline: target {hits(base_target)}/8  holdout {hits(base_holdout)}/8  ({time.time() - t0:.1f}s)")

    sweep = {"model": str(MODEL_DIR), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
             "baseline": {"target": base_target, "holdout": base_holdout,
                          "target_hits": hits(base_target), "holdout_hits": hits(base_holdout)},
             "variants": []}

    for v in VARIANTS:
        for l in LAYERS:
            model.model.layers[l].mlp.down_proj.weight.data.copy_(originals[l])
        t1 = time.time()
        stats = apply_variant(model, tok, v["scale"], v["lam"])
        post_target = evaluate(model, tok, TARGET_KNOWLEDGE)
        post_holdout = evaluate(model, tok, HOLDOUT_CONTROL)
        row = {"scale": v["scale"], "lam": v["lam"], "layers": stats,
               "target_hits": hits(post_target), "holdout_hits": hits(post_holdout),
               "target_results": post_target, "holdout_results": post_holdout,
               "seconds": round(time.time() - t1, 1)}
        sweep["variants"].append(row)
        print(f"scale={v['scale']} lam={v['lam']}: target {row['target_hits']}/8  "
              f"holdout {row['holdout_hits']}/8  ({row['seconds']}s)")

    for l in LAYERS:
        model.model.layers[l].mlp.down_proj.weight.data.copy_(originals[l])

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump(sweep, f, indent=2)
    print(f"sweep done in {time.time() - t0:.1f}s -> {REPORT}")


if __name__ == "__main__":
    main()