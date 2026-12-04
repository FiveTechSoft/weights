"""K1b: hand-constructed invariant native address circuit; not natural language."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import load_file

from engine.nanowsp_runtime import NanoWSP
from .compile_tables import canonical, digest
from .k1a import WRITER, trace, score, solve, norm_match, randomized_patch, sha

SUBJECTS = "abcdefghij"
RELATIONS = "+*"
VALUES = "ABCDEFGHIJ"
ABSTENTION = "?"
TEMPLATES = ("{s}{r}?", "{r}{s}?", "{s} . {r}?", "{r}-{s} .?")


def construct_host():
    """Only native embeddings, attention, GELU MLP and output head; no fact data."""
    m = NanoWSP(seed=0)
    for name, weight in m.weights.items():
        weight.zero_()
        if "norm.weight" in name:
            weight.fill_(1)
    def tid(c):
        return m.tokenizer.encode(c, add_bos=False)[0]
    emb = m.weights["token_embd.weight"]
    for i, c in enumerate(SUBJECTS + RELATIONS):
        emb[tid(c), i] = 1
        emb[tid(c), 12] = 1
    emb[tid(ABSTENTION), 13] = 1
    # Zero Q/K give uniform causal attention. Only address coordinates pass V/O.
    for name in ("layers.0.attn_v.weight", "layers.0.attn_out.weight"):
        m.weights[name][:13, :13] = torch.eye(13)
    in_weight = m.weights["layers.1.mlp_in.weight"]
    for i in range(len(SUBJECTS)):
        for j in range(len(RELATIONS)):
            row = 2 * i + j
            in_weight[row, i] = 100
            in_weight[row, 10 + j] = 100
            in_weight[row, 12] = -75
    head = m.weights["output.weight"]
    head[tid(ABSTENTION), 13] = .25
    for i, c in enumerate(VALUES):
        head[tid(c), 14 + i] = 1
    return m


def facts_for_seed(seed):
    if seed not in (0, 1, 2):
        raise ValueError("unregistered seed")
    shuffled = sorted(VALUES, key=lambda x: hashlib.sha256(f"k1b:{seed}:{x}".encode()).digest())
    return [(s, r, o) for (s, r), o in zip(((s, r) for s in SUBJECTS[:5] for r in RELATIONS), shuffled)]


def prompts_for_facts(facts):
    direct = [TEMPLATES[0].format(s=s, r=r) for s, r, _ in facts]
    alternate = [t.format(s=s, r=r) for t in TEMPLATES[1:] for s, r, _ in facts]
    unknown = [t.format(s=s, r=r) for t in TEMPLATES for s in SUBJECTS[5:] for r in RELATIONS]
    if len(set(direct + alternate + unknown)) != 80:
        raise ValueError("unexpected duplicate prompts")
    return direct, alternate, unknown


def margin(row, label):
    logits = row["logits"]
    return logits[label] - max(x for i, x in enumerate(logits) if i != label)


@torch.no_grad()
def pilot(seed, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    m = construct_host()
    initial = {k: v.clone() for k, v in m.weights.items()}
    facts = facts_for_seed(seed)
    train, alternative, unknown = prompts_for_facts(facts)
    prompts = train + alternative + unknown
    prompt_file = output / "prompts.json"
    prompt_file.write_bytes(canonical(prompts))
    (output / "source.json").write_bytes(canonical(facts))
    labels = [m.tokenizer.encode(o, add_bos=False)[0] for _, _, o in facts]
    abstain = m.tokenizer.encode(ABSTENTION, add_bos=False)[0]
    captured = [trace(m, p)[0] for p in train]
    K = torch.stack([x[-1] for x in captured], dim=1)
    B = torch.cat([x[:-1] for x in captured] +
                  [trace(m, p)[0][-1:] for p in ("j+?", "j*?")], dim=0).T
    V = m.weights["output.weight"].double()[labels].T
    D = 4 * V / torch.linalg.norm(V, dim=0)
    native, diagnostics = solve(K, D, B)
    wrong, _ = solve(K, D.roll(1, dims=1), B)
    norm = torch.linalg.norm(native)
    patches = {"base": torch.zeros_like(native), "native": native,
               "wrong": norm_match(wrong, norm), "random": randomized_patch(native, seed),
               "outer": norm_match(D @ K.T, norm)}
    baseline = score(m, prompts)
    if any(row["top1"] != abstain for row in baseline):
        raise ValueError("unwritten host must abstain")
    # Read-only native feature geometry, never used in fitting.
    geometry = []
    for i, p in enumerate(alternative):
        key = trace(m, p)[0][-1]
        target = K[:, i % 10]
        similarities = torch.nn.functional.cosine_similarity(key[:, None], K, dim=0)
        geometry.append({"index": i, "cosine": float(similarities[i % 10]),
                         "nearest_correct": int(similarities.argmax()) == i % 10,
                         "off_target_fraction": float(torch.linalg.norm(key - key[target.argmax()] *
                         torch.nn.functional.one_hot(target.argmax(), num_classes=key.numel())) /
                         torch.linalg.norm(key).clamp_min(1e-12))})
    results = {}
    all_labels = labels * 4 + [abstain] * 40
    for arm, patch in patches.items():
        rank = int(torch.linalg.matrix_rank(patch))
        if not torch.isfinite(patch).all() or rank > 10 or torch.linalg.norm(patch) > 100:
            raise ValueError(f"{arm}: patch outside frozen bounds")
        m.weights = {k: v.clone() for k, v in initial.items()}
        m.weights[WRITER] += patch.float()
        path = output / f"{arm}.safetensors"
        m.save_checkpoint(path)
        fingerprint = sha(path)
        tensors = load_file(str(path))
        changed = sorted(k for k in initial if not torch.equal(tensors[k], initial[k]))
        if changed != ([] if arm == "base" else [WRITER]):
            raise ValueError(f"{arm}: unexpected tensor changes")
        proc = subprocess.run([sys.executable, "-m", __package__ + ".k1a",
                               "--score", str(path), str(prompt_file)],
                              check=True, capture_output=True, text=True)
        rows = json.loads(proc.stdout)
        if rows != score(m, prompts) or sha(path) != fingerprint:
            raise ValueError(f"{arm}: cold reload mismatch")
        if arm == "base" and rows != baseline:
            raise ValueError("base mismatch")
        correct = [row["top1"] == y for row, y in zip(rows, all_labels)]
        held_out = [correct[40+i] for i,p in enumerate(unknown) if p not in ("j+?", "j*?")]
        results[arm] = {"direct": sum(correct[:10]), "alternative": sum(correct[10:40]),
                        "unknown": sum(correct[40:]), "heldout_unknown": sum(held_out),
                        "changed": changed, "rank": rank, "norm": float(torch.linalg.norm(patch)),
                        "actual_norm": float(torch.linalg.norm(tensors[WRITER].double() - initial[WRITER].double())),
                        "checkpoint_sha256": fingerprint, "cold_reload_exact": True,
                        "rows": [{"prompt": p, "label": y, "top1": row["top1"],
                                  "margin": margin(row, y)}
                                 for p,y,row in zip(prompts, all_labels, rows)]}
    m.weights = {k: v.clone() for k, v in initial.items()}
    if score(m, prompts) != baseline:
        raise ValueError("restoration mismatch")
    n = results["native"]
    gate = {"direct": n["direct"] >= 9, "alternative": n["alternative"] >= 27,
            "advantage": all(n["direct"] - results[a]["direct"] >= 4 and
                             n["alternative"] - results[a]["alternative"] >= 12
                             for a in ("base", "wrong", "random")),
            "unknown": n["unknown"] >= 38 and n["heldout_unknown"] >= 36}
    report = {"phase": "K1b", "seed": seed, "source_sha256": digest(facts),
              "prompt_sha256": sha(prompt_file), "fit": diagnostics, "geometry": geometry,
              "arms": results, "gates": gate, "gate_pass": all(gate.values()),
              "gradient_steps": 0, "external_lookup": False, "sealed_scored": False,
              "symbolic_constructed_host": True, "restoration_exact": True,
              "torch_version": str(torch.__version__)}
    (output / "report.json").write_bytes(canonical(report) + b"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = pilot(args.seed, args.output)
    summary = {k: {m: v[m] for m in ("direct", "alternative", "unknown", "heldout_unknown")}
               for k,v in report["arms"].items()}
    print(json.dumps({"seed": args.seed, "arms": summary, "gates": report["gates"],
                      "gate_pass": report["gate_pass"]}, sort_keys=True))


if __name__ == "__main__":
    main()
