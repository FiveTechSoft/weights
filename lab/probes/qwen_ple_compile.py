"""Compile a sparse, bounded BF16 PLE row patch from a raw value-space target.
Uses real Qwen4 weights; default target is a deterministic synthetic reachable
direction, NOT a knowledge target. Does not write a model or run inference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch

from engine import weight_diff as wd
from lab.probes.qwen_arch_audit import Budget, MIB, read_json
from lab.probes.qwen_ple_addresses import REPO, REV, PREFIX

def solve(value, key, target, key_penalty, ridge):
    if ridge <= 0 or key_penalty < 0:
        raise ValueError("invalid regularization")
    gram = value.T @ value + key_penalty * (key.T @ key)
    gram.diagonal().add_(ridge)
    return torch.linalg.solve(gram, value.T @ target)

def digest(x):
    return hashlib.sha256(bytes(x.contiguous().view(torch.uint8).flatten().tolist())).hexdigest()

def norm(x):
    return float(torch.linalg.vector_norm(x))

def self_test():
    v = torch.eye(4)
    k = torch.zeros(8, 4)
    t = torch.arange(4).float()
    d = solve(v, k, t, 1, 0.001)
    assert norm(v @ d - t) / norm(t) < 0.002
    d2 = solve(v, torch.eye(4), t, 100, 0.001)
    assert norm(d2) < norm(d) / 50

def run(args):
    from lab.probes.qwen_ple_addresses import audit
    address_file = args.out.with_suffix(".addresses.json")
    audit(address_file)
    data = json.loads(address_file.read_text())
    traces = data["traces"]
    # Fixed cohort from address audit; fail closed if order or target changes.
    prompt = "The capital of Zavrenok is"
    controls = ("The capital of France is", "What is the capital of Spain?",
                "Name the capital city of Germany.", "What is the capital of Telmavix?",
                "Zavrenok is a fictional country.", "The population of Zavrenok is")
    protected = {r for p in controls for step in traces[p] for r in step["rows"]}
    choices = [(i, [(h, r) for h, r in enumerate(step["rows"]) if r not in protected])
               for i, step in enumerate(traces[prompt])]
    pos, selected = max(choices, key=lambda x: (len(x[1]), -x[0]))
    if not selected or len(selected) > 16:
        raise ValueError("no bounded exclusive edit site")
    budget = Budget(96 * MIB)
    index = read_json(f"https://huggingface.co/{REPO}/resolve/{REV}/model.safetensors.index.json")["weight_map"]
    fetch = wd.hf_fetch(REPO, REV, retries=2, meter=budget)
    table = PREFIX + "ngram_embedding.shard_{}.weight"
    ple = PREFIX.removesuffix("ple_embedding.")
    vk, kk = ple + "value_proj.weight", ple + "key_proj.weight"
    first = wd.RangeSafetensors([index[table.format(0)]], fetch)
    rows, dim = first.shape(table.format(0))
    loc = [(head, addr, *divmod(addr, rows)) for head, addr in selected]
    names = [table.format(shard) for _, _, shard, _ in loc]
    reader = wd.RangeSafetensors(sorted({index[n] for n in names + [vk, kk]}), fetch)
    if reader.shape(vk) != (16*dim, 16*dim) or reader.shape(kk) != (64*dim, 16*dim):
        raise ValueError("unexpected projection shape")
    cols = torch.tensor([head*dim+j for head, _ in selected for j in range(dim)])
    v = reader.get(vk).float()[:, cols].contiguous()
    k = reader.get(kk).float()[:, cols].contiguous()
    old = torch.cat([reader.get_rows(name, row, 1) for name, (_, _, _, row) in zip(names, loc)]).flatten()
    if old.dtype != torch.bfloat16 or not torch.isfinite(old).all():
        raise ValueError("unexpected source dtype")
    oldf = old.float()
    cap = 0.05 * norm(oldf)
    if args.target:
        target = torch.tensor(json.loads(args.target.read_text())["delta_value"], dtype=torch.float32)
        mode = "externally supplied raw value delta; provenance not verified"
    else:
        witness = torch.randn(old.numel(), generator=torch.Generator().manual_seed(7))
        witness *= cap * 0.5 / norm(witness)
        target = v @ witness
        mode = "synthetic reachable direction; no knowledge claim"
    if target.shape != (v.shape[0],) or not torch.isfinite(target).all() or norm(target) == 0:
        raise ValueError("invalid raw value target")
    candidates = []
    for penalty in (0., 0.01, 0.1, 1., 10.):
        d = solve(v, k, target, penalty, 0.001)
        d *= min(1., cap / max(norm(d), 1e-30))
        new = (oldf+d).to(torch.bfloat16)
        actual = new.float()-oldf
        candidates.append((new, {"key_penalty": penalty, "relative_weight_delta": norm(actual)/norm(oldf),
                           "relative_target_error": norm(v@actual-target)/norm(target),
                           "raw_key_delta_norm": norm(k@actual),
                           "raw_value_delta_norm": norm(v@actual)}))
    valid = [(new, m) for new, m in candidates if m["relative_weight_delta"] <= 0.05
             and m["relative_target_error"] <= 0.1]
    result = {"revision": REV, "status": "no_candidate", "target_mode": mode, "prompt": prompt,
              "position": pos, "protected_address_count": len(protected),
              "edited_rows": len(loc), "candidate_metrics": [m for _, m in candidates],
              "range_bytes_charged": budget.used, "scope": "raw linear projection only, no behavior"}
    if valid:
        new, met = min(valid, key=lambda x:x[1]["raw_key_delta_norm"])
        result.update(status="compiled", selected_metrics=met, patch=[
            {"tensor": name, "address": addr, "head": head, "row": row,
             "source_sha256": digest(old[i*dim:(i+1)*dim]),
             "replacement_bf16_as_float": new[i*dim:(i+1)*dim].float().tolist()}
            for i,(name,(head,addr,_,row)) in enumerate(zip(names,loc))])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({a:b for a,b in result.items() if a!="patch"}), flush=True)
    if not valid:
        raise RuntimeError("no patch met predeclared raw projection gates")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("qwen_ple_patch.json"))
    p.add_argument("--target", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    self_test()
    if args.self_test:
        print("ridge and key guard tests passed")
    else:
        run(args)

if __name__ == "__main__":
    main()
