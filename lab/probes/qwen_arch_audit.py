"""Read-only cross-architecture Qwen audit using WSPLang's RangeSafetensors.

Run from repository root: python -m lab.probes.qwen_arch_audit --out audit.json
Headers provide stored shapes, not evidence of functional equivalence. Spectra
describe independent row blocks, not weight deltas or aligned subspaces.
"""
import argparse
import json
import math
from pathlib import Path
import urllib.request

import torch
from engine import weight_diff as wd

MODELS = ("Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-Flash-Next", "Qwen/Qwen4-35B-A3B")
MIB = 1024 * 1024

class Budget:
    def __init__(self, limit):
        self.limit, self.used = limit, 0

    def __call__(self, n):
        if n < 0 or self.used + n > self.limit:
            raise RuntimeError("HTTP range budget exceeded")
        self.used += n

def read_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        raw = response.read(16 * MIB + 1)
    if len(raw) > 16 * MIB:
        raise ValueError("metadata exceeds 16 MiB")
    return json.loads(raw)

def classify(name):
    n = name.lower()
    if any(s in n for s in ("ngram", ".ple", "per_layer_embedding")):
        return "ple"
    if any(s in n for s in ("hyper_connection", "gated_residual", ".hc_", ".mhc", ".hc.", "_hc.", ".gr_", ".gr.")):
        return "residual_gate_candidate"
    if "indexer" in n:
        return "sparse_indexer"
    if "shared_expert" in n:
        return "shared_expert"
    if "experts" in n:
        return "routed_experts"
    if "router" in n or ".mlp.gate." in n:
        return "router"
    if "linear_attn" in n or "linear_attention" in n:
        return "linear_attention"
    if "self_attn" in n:
        return "attention"
    if "embed_tokens" in n:
        return "token_embedding"
    if "lm_head" in n:
        return "lm_head"
    if ".mlp." in n:
        return "dense_mlp"
    return "other"

def inventory(reader):
    items = {}
    groups = {}
    for original in reader.keys():
        name = wd.text_model_name(original)
        if name is None:
            continue
        if name in items:
            raise ValueError("canonical name collision: " + name)
        shape = tuple(reader.shape(original))
        kind = classify(name)
        items[name] = {"original": original, "shape": list(shape), "kind": kind}
        g = groups.setdefault(kind, {"tensors": 0, "elements": 0})
        g["tensors"] += 1
        g["elements"] += math.prod(shape)
    return items, groups

def compare(a, b):
    common = set(a) & set(b)
    matches = sorted(n for n in common if a[n]["shape"] == b[n]["shape"])
    mismatches = sorted(common - set(matches))
    return {"same_name_same_shape": len(matches),
            "same_name_different_shape": len(mismatches),
            "only_left": len(set(a) - set(b)), "only_right": len(set(b) - set(a)),
            "shape_matches": matches, "shape_mismatches": mismatches}

def spectrum(reader, name, shape):
    # No packed experts or full-table reads; a single bounded 2-D row block.
    if len(shape) != 2 or min(shape) < 2:
        return None
    rows = min(32, shape[0], MIB // (8 * shape[1]))
    if rows < 2:
        return None
    start = (shape[0] - rows) // 2
    x = reader.get_rows(name, start, rows).float()
    if tuple(x.shape) != (rows, shape[1]) or not torch.isfinite(x).all():
        raise ValueError("invalid sampled block: " + name)
    s = torch.linalg.svdvals(x)
    energy = float(s.square().sum())
    return {"start_row": start, "rows": rows, "columns": shape[1],
            "rms": float(x.square().mean().sqrt()),
            "energy_top1": float(s[0].square()) / energy if energy else None,
            "stable_rank": energy / float(s[0].square()) if energy else None}

def audit(repo, budget):
    meta = read_json("https://huggingface.co/api/models/" + repo)
    revision = meta["sha"]
    meta = read_json(f"https://huggingface.co/api/models/{repo}/revision/{revision}")
    config = read_json(f"https://huggingface.co/{repo}/resolve/{revision}/config.json")
    files = sorted(x["rfilename"] for x in meta["siblings"]
                   if x["rfilename"].endswith(".safetensors") and "/" not in x["rfilename"])
    if not files:
        raise ValueError("no root safetensors: " + repo)
    reader = wd.RangeSafetensors(files, wd.hf_fetch(repo, revision, retries=2, meter=budget))
    items, groups = inventory(reader)
    samples = {}
    sample_errors = {}
    for kind in sorted(groups):
        if kind in ("other", "routed_experts"):
            continue
        candidates = sorted(n for n, x in items.items() if x["kind"] == kind
                            and len(x["shape"]) == 2 and min(x["shape"]) > 1)
        if candidates:
            name = candidates[len(candidates)//2]
            x = items[name]
            try:
                sample = spectrum(reader, x["original"], x["shape"])
                if sample is not None:
                    samples[name] = sample
            except Exception as exc:
                sample_errors[name] = repr(exc)
    return {"revision": revision, "shards": len(files), "config": config,
            "groups": groups, "inventory": items, "sampled_spectra": samples,
            "sample_errors": sample_errors}

def self_test():
    class Reader:
        def keys(self):
            return ["model.layers.0.mlp.gate.weight", "model.layers.0.ple.ngram.weight"]
        def shape(self, name):
            return (4, 8)
        def get_rows(self, name, start, count):
            return torch.ones(count, 8)
    r = Reader()
    items, groups = inventory(r)
    assert groups["router"]["elements"] == 32
    assert groups["ple"]["elements"] == 32
    assert compare(items, items)["same_name_same_shape"] == 2
    changed = {n: dict(x, shape=[4, 9]) for n, x in items.items()}
    assert compare(items, changed)["same_name_different_shape"] == 2
    s = spectrum(r, r.keys()[0], (4, 8))
    assert abs(s["stable_rank"] - 1) < 1e-5
    b = Budget(8)
    b(8)
    try:
        b(1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("budget failed open")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("qwen_arch_audit.json"))
    parser.add_argument("--budget-mib", type=int, default=128)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("synthetic self-test passed")
        return
    if args.budget_mib < 1 or args.budget_mib > 512:
        parser.error("budget must be 1..512 MiB")
    torch.set_num_threads(2)
    result = {"status": "incomplete", "models": {}, "comparisons": {},
              "limits": "header inventory and independent sampled spectra only; no functional alignment"}
    budget = Budget(args.budget_mib * MIB)
    try:
        result["model_errors"] = {}
        for repo in (MODELS[-1], *MODELS[:-1]):
            print("auditing", repo, flush=True)
            try:
                result["models"][repo] = audit(repo, budget)
            except Exception as exc:
                result["model_errors"][repo] = repr(exc)
                print(repr(exc), flush=True)
        for left in MODELS[:-1]:
            if left in result["models"] and MODELS[-1] in result["models"]:
                result["comparisons"][left] = compare(result["models"][left]["inventory"],
                                                       result["models"][MODELS[-1]]["inventory"])
        if result["model_errors"] or any(m["sample_errors"] for m in result["models"].values()):
            raise RuntimeError("partial audit: inspect model_errors and sample_errors")
        result["status"] = "complete"
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        result["range_bytes_charged"] = budget.used
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
