"""Pinned PLE table audit: deterministic stratified samples, no weight edits.
Addresses are stored row indices, NOT semantic n-gram matches across models.
"""
import argparse
import json
from pathlib import Path
import statistics
import torch

from engine import weight_diff as wd
from lab.probes.qwen_arch_audit import Budget, MIB, read_json

REVISIONS = {
    "Qwen/Qwen4-35B-A3B": "849378c8db0d4537b7c6731738147378729d8920",
    "Qwen/Qwen3.8-Flash-Next": "812d96e10a0dd82b69d749e68693698cf6c36daa",
}
PREFIX = "model.language_model.layers.1.ple.ple_embedding."
SHARDS = (0, 17, 41, 63, 85, 106, 127)
FRACTIONS = (0.1, 0.5, 0.9)
METADATA = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")

def metrics(x):
    x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite weights")
    rms = x.square().mean().sqrt()
    rows = x.square().mean(dim=1).sqrt()
    s = torch.linalg.svdvals(x)
    energy = float(s.square().sum())
    return {"rms": float(rms), "row_rms_median": float(rows.median()),
            "row_rms_max": float(rows.max()), "mean": float(x.mean()),
            "zero_fraction": float((x == 0).float().mean()),
            "stable_rank": energy / float(s[0].square()) if energy else None}

def audit(repo, rev, budget):
    url = f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json"
    index = read_json(url)["weight_map"]
    keys = [PREFIX + f"ngram_embedding.shard_{i}.weight" for i in SHARDS]
    meta = [PREFIX + s for s in METADATA]
    files = sorted({index[k] for k in keys + meta})
    reader = wd.RangeSafetensors(files, wd.hf_fetch(repo, rev, retries=2, meter=budget))
    result = {"revision": rev, "metadata": {}, "samples": []}
    for k in meta:
        result["metadata"][k.removeprefix(PREFIX)] = reader.get(k).tolist()
    for i, key in zip(SHARDS, keys):
        shape = reader.shape(key)
        for frac in FRACTIONS:
            start = int((shape[0] - 32) * frac)
            x = reader.get_rows(key, start, 32)
            sample = metrics(x)
            result["samples"].append(dict(sample, shard=i, start_row=start,
                                          fraction=frac, shape=list(shape), dtype=str(x.dtype)))
    vals = [s["rms"] for s in result["samples"]]
    result["rms_summary"] = {"min": min(vals), "median": statistics.median(vals), "max": max(vals)}
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("qwen_ple_audit.json"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    assert abs(metrics(torch.ones(32, 128))["stable_rank"] - 1) < 1e-5
    assert metrics(torch.zeros(32, 128))["rms"] == 0
    if args.self_test:
        print("synthetic self-test passed")
        return
    budget = Budget(64 * MIB)
    result = {"status": "incomplete", "models": {}, "errors": {},
              "scope": "stored row statistics only; no semantic alignment or causal inference"}
    try:
        for repo, rev in REVISIONS.items():
            try:
                result["models"][repo] = audit(repo, rev, budget)
                print(repo, json.dumps(result["models"][repo]["rms_summary"]), flush=True)
            except Exception as exc:
                result["errors"][repo] = repr(exc)
        if result["errors"]:
            raise RuntimeError("partial PLE audit")
        result["status"] = "complete"
    finally:
        result["range_bytes_charged"] = budget.used
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": result["status"], "errors": result["errors"],
                          "range_bytes_charged": budget.used}), flush=True)

if __name__ == "__main__":
    main()
