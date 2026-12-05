"""Qwen4 text-to-PLE-address locator, with real checkpoint row verification.

Hash semantics: vLLM qwen4_exp/nvidia/ngram_embedding.py, source blob
3f8ede834ffdb594946f64afa21c3147d347b141. No inference and no checkpoint writes.
"""
import argparse
import json
from pathlib import Path
import urllib.request
import torch
from tokenizers import Tokenizer
from engine import weight_diff as wd
from lab.probes.qwen_arch_audit import Budget, MIB, read_json
from lab.probes.qwen_ple_audit import REVISIONS, PREFIX

REPO = "Qwen/Qwen4-35B-A3B"
REV = REVISIONS[REPO]
MASK = (1 << 64) - 1

def address_trace(ids, eos, multipliers, sizes, offsets):
    if len(multipliers) != 3 or len(sizes) != 16 or len(offsets) != 16:
        raise ValueError("unexpected PLE head layout")
    if min(sizes) <= 0 or offsets != [sum(sizes[:i]) for i in range(16)]:
        raise ValueError("invalid address layout")
    history = [eos, eos]
    trace = []
    for t in ids:
        h = (t * multipliers[0]) & MASK
        rows = []
        contexts = []
        for n in (2, 3):
            h ^= (history[-(n-1)] * multipliers[n-1]) & MASK
            signed = h if h < (1 << 63) else h - (1 << 64)
            for i in range((n-2)*8, (n-1)*8):
                rows.append(offsets[i] + signed % sizes[i])
                contexts.append(tuple(history[-(n-1):] + [t]))
        trace.append({"token": t, "rows": rows, "contexts": contexts})
        history = [eos, eos] if t == eos else [history[-1], t]
    return trace

def reference_trace(ids, eos, multipliers, sizes, offsets):
    # Independent batched Torch implementation of upstream shift and remainder.
    t = torch.tensor(ids, dtype=torch.int64)
    positions = torch.arange(len(ids))
    prev = torch.cummax(torch.where(t == eos, positions, -1), 0).values
    prev = torch.cat([torch.tensor([-1]), prev[:-1]])
    shifts = [t]
    for d in (1, 2):
        src = positions - d
        valid = (src >= 0) & (positions - prev - 1 >= d)
        shifts.append(torch.where(valid, t[src.clamp_min(0)], eos))
    blocks = []
    h = shifts[0] * multipliers[0]
    for n in (2, 3):
        h = torch.bitwise_xor(h, shifts[n-1] * multipliers[n-1])
        a = (n-2)*8
        blocks.append(torch.remainder(h[:, None], torch.tensor(sizes[a:a+8])) +
                      torch.tensor(offsets[a:a+8]))
    return torch.cat(blocks, 1).tolist()

def check(ids, eos, m, s, o):
    trace = address_trace(ids, eos, m, s, o)
    if [t["rows"] for t in trace] != reference_trace(ids, eos, m, s, o):
        raise AssertionError("scalar/Torch hash mismatch")
    return trace

def load_tokenizer():
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/tokenizer-compat/tokenizer.json"
    with urllib.request.urlopen(url, timeout=60) as f:
        raw = f.read(64 * MIB + 1)
    if len(raw) > 64 * MIB:
        raise ValueError("tokenizer exceeds metadata budget")
    return Tokenizer.from_str(raw.decode())

def audit(out):
    base = f"https://huggingface.co/{REPO}/resolve/{REV}"
    config = read_json(base + "/config.json")
    text = config.get("text_config", config)
    eos = text["eos_token_id"]
    if not isinstance(eos, int):
        raise ValueError("expected scalar EOS in text config")
    index = read_json(base + "/model.safetensors.index.json")["weight_map"]
    keys = [PREFIX + x for x in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")]
    budget = Budget(16 * MIB)
    fetch = wd.hf_fetch(REPO, REV, retries=2, meter=budget)
    reader = wd.RangeSafetensors(sorted({index[k] for k in keys}), fetch)
    m, s, o = [reader.get(k).tolist() for k in keys]
    tokenizer = load_tokenizer()
    # Predefined illustrative prompts; not a sealed downstream evaluation.
    target = ["The capital of Zavrenok is", "What is the capital of Zavrenok?",
              "Name the capital city of Zavrenok.", "Zavrenok's capital city is"]
    controls = ["The capital of France is", "What is the capital of Spain?",
                "Name the capital city of Germany.", "What is the capital of Telmavix?",
                "Zavrenok is a fictional country.", "The population of Zavrenok is"]
    def encode(prompt):
        if "<|" in prompt or "<think>" in prompt or "</think>" in prompt:
            raise ValueError("control token text excluded from compatibility audit")
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        return check(ids, eos, m, s, o)
    traces = {p: encode(p) for p in target + controls}
    def addresses(p):
        return {r for t in traces[p] for r in t["rows"]}
    train = addresses(target[0])
    overlaps = [{"prompt": p, "shared": len(train & addresses(p)),
                 "unique_rows": len(addresses(p))} for p in target[1:] + controls]
    # Distinguish shared exact n-grams from genuine hash collisions in this cohort.
    by_row = {}
    for trace in traces.values():
        for step in trace:
            for row, context in zip(step["rows"], step["contexts"]):
                by_row.setdefault(row, set()).add(context)
    collisions = sorted(row for row, contexts in by_row.items() if len(contexts)>1)
    # Fetch all 16 real embedding rows at the final token of the first prompt.
    table = PREFIX + "ngram_embedding.shard_{}.weight"
    first = wd.RangeSafetensors([index[table.format(0)]], fetch)
    rows_per_shard, dim = first.shape(table.format(0))
    wanted = traces[target[0]][-1]["rows"]
    locations = [(r, *divmod(r, rows_per_shard)) for r in wanted]
    row_reader = wd.RangeSafetensors(sorted({index[table.format(i)] for _, i, _ in locations}), fetch)
    samples = []
    for addr, shard, row in locations:
        name = table.format(shard)
        if row_reader.shape(name) != (rows_per_shard, dim):
            raise ValueError("unexpected shard shape")
        v = row_reader.get_rows(name, row, 1).float()
        if v.shape != (1, dim) or not torch.isfinite(v).all():
            raise ValueError("invalid checkpoint row")
        samples.append({"address": addr, "shard": shard, "row": row,
                        "rms": float(v.square().mean().sqrt())})
    result = {"status": "complete", "revision": REV, "eos": eos,
              "hash_reference": "vLLM blob 3f8ede834ffdb594946f64afa21c3147d347b141",
              "multipliers": m, "sizes": s, "offsets": o, "traces": traces,
              "train_unique_rows": len(train), "overlaps": overlaps,
              "distinct_context_hash_collisions": collisions, "sampled_real_rows": samples,
              "range_bytes_charged": budget.used,
              "tokenizer": "tokenizer-compat/tokenizer.json at pinned revision",
              "scope": "ordinary raw text with compatibility tokenizer; no chat template or control token parity; finite cohort; no behavior or edit"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status", "train_unique_rows", "overlaps",
        "distinct_context_hash_collisions", "sampled_real_rows", "range_bytes_charged")}), flush=True)

def self_test():
    m = [23703573157769, 20109073645365, 8052911324071]
    s = list(range(101,117))
    o = [sum(s[:i]) for i in range(16)]
    check([0, 248319, 5, 0, 17, 18, 19, 0, 0, 42], 0, m, s, o)
    check([248319, 248318, 248317], 0, m, s, o)
    print("synthetic hash and EOS parity passed")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("qwen_ple_addresses.json"))
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    self_test()
    if not args.self_test:
        audit(args.out)

if __name__ == "__main__":
    main()
