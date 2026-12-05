"""Probe whether PLE projection weights compensate the observed embedding scale.
Pinned real weights, synthetic combinations of stored rows (not real token hashes).
No edits, no full model, no claim of causal or functional equivalence.
"""
import argparse
import json
from pathlib import Path
import torch

from engine import weight_diff as wd
from lab.probes.qwen_arch_audit import Budget, MIB, read_json
from lab.probes.qwen_ple_audit import REVISIONS, PREFIX

PLE = PREFIX.removesuffix("ple_embedding.")
N = 32
FRACTIONS = (0.13, 0.47, 0.81)

def rms(x):
    x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite tensor")
    return float(x.square().mean().sqrt())

def projection(reader, name, width, groups):
    shape = reader.shape(name)
    if shape != (groups * width, width):
        raise ValueError(f"unexpected projection shape {name}: {shape}")
    # 32 output channels from each of four positions within each stream.
    return torch.cat([reader.get_rows(name, g * width + (width - N) * j // 3, N).float()
                      for g in range(groups) for j in range(4)], dim=0)

def audit(repo, rev, budget):
    index = read_json(f"https://huggingface.co/{repo}/resolve/{rev}/model.safetensors.index.json")["weight_map"]
    keys = [PREFIX + f"ngram_embedding.shard_{i}.weight" for i in range(128)]
    meta = [PREFIX + s for s in ("ngram_heads_offsets", "ngram_heads_vocab_sizes")]
    proj = [PLE + s for s in ("key_proj.weight", "value_proj.weight")]
    norms = [PLE + s for s in ("norm_key.weight", "norm_query.weight", "norm_conv.weight", "conv1d.weight")]
    # Header-only inventory of relevant shards; no full embedding weights.
    files = sorted({index[k] for k in keys + meta + proj + norms})
    reader = wd.RangeSafetensors(files, wd.hf_fetch(repo, rev, retries=2, meter=budget))
    offsets, sizes = (reader.get(k).tolist() for k in meta)
    shapes = [reader.shape(k) for k in keys]
    if len(offsets) != 16 or len(sizes) != 16 or len(set(shapes)) != 1:
        raise ValueError("unsupported PLE layout")
    rows, dim = shapes[0]
    if offsets != [sum(sizes[:i]) for i in range(16)] or not 0 <= rows * 128 - sum(sizes) < 1024:
        raise ValueError("inconsistent table address layout")
    width = 16 * dim
    wk = projection(reader, proj[0], width, 4)
    wv = projection(reader, proj[1], width, 1)
    result = {"revision": rev, "width": width, "padding_rows": rows * 128 - sum(sizes),
              "key_weight_rms": rms(wk), "value_weight_rms": rms(wv),
              "key_row_norm_rms": rms(wk.norm(dim=1)),
              "value_row_norm_rms": rms(wv.norm(dim=1)),
              "normalization_and_conv_stored_rms": {k.removeprefix(PLE): rms(reader.get(k)) for k in norms},
              "samples": []}
    for frac in FRACTIONS:
        blocks = []
        for off, size in zip(offsets, sizes):
            address = off + int((size - N) * frac)
            shard, row = divmod(address, rows)
            if row + N > rows:
                raise ValueError("sample crosses shard boundary")
            blocks.append(reader.get_rows(keys[shard], row, N).float())
        e = torch.cat(blocks, dim=1)
        ek = e @ wk.T
        ev = e @ wv.T
        result["samples"].append({"fraction": frac, "embedding_rms": rms(e),
                                  "raw_key_rms": rms(ek), "raw_value_rms": rms(ev),
                                  "unit_embedding_key_rms": rms(ek) / rms(e),
                                  "unit_embedding_value_rms": rms(ev) / rms(e)})
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("qwen_ple_projection.json"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    # Exact compensation control: scaling e and inverse-scaling W preserves raw projection.
    gen = torch.Generator().manual_seed(7)
    e = torch.randn(32, 16, generator=gen)
    w = torch.randn(8, 16, generator=gen)
    assert torch.allclose(e @ w.T, (32 * e) @ (w / 32).T)
    if args.self_test:
        print("synthetic scale control passed")
        return
    budget = Budget(64 * MIB)
    result = {"status": "incomplete", "models": {}, "errors": {},
              "scope": "sampled raw projections on synthetic row combinations; not actual token activations"}
    try:
        for repo, rev in REVISIONS.items():
            try:
                result["models"][repo] = audit(repo, rev, budget)
                print(repo, json.dumps(result["models"][repo]), flush=True)
            except Exception as exc:
                result["errors"][repo] = repr(exc)
        if result["errors"]:
            raise RuntimeError("partial projection audit")
        result["status"] = "complete"
    finally:
        result["range_bytes_charged"] = budget.used
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"status": result["status"], "errors": result["errors"],
                          "range_bytes_charged": budget.used}), flush=True)

if __name__ == "__main__":
    main()
