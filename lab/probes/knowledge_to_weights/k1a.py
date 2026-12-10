"""K1a: bounded native NanoWSP character-association pilot; see K1A_PLAN.md."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import load_file

from engine.nanowsp_runtime import NanoWSP
from .compile_tables import compile_corpus, canonical
from .fixtures import fixture

WRITER = "layers.1.mlp_out.weight"
LAMBDA = 2.0
STRENGTH = 4.0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solve(K, D, B):
    """Float64 augmented dual ridge. K/B: columns of raw activations."""
    K, D, B = K.double(), D.double(), B.double()
    if not all(torch.isfinite(x).all() for x in (K, D, B)):
        raise ValueError("nonfinite inputs")
    mu = .01 * K.square().sum(dim=0).mean().item()
    if not mu > 0:
        raise ValueError("zero ridge scale")
    A = torch.cat((K, LAMBDA**.5 * B), dim=1)
    Y = torch.cat((D, D.new_zeros(D.shape[0], B.shape[1])), dim=1)
    gram = A.T @ A + mu * torch.eye(A.shape[1], dtype=A.dtype)
    cond = torch.linalg.cond(gram).item()
    if not cond <= 1e8:
        raise ValueError(f"ill-conditioned solve: {cond}")
    X = Y @ torch.linalg.solve(gram, A.T)
    if not torch.isfinite(X).all():
        raise ValueError("nonfinite patch")
    return X, {"mu": mu, "gram_condition": cond,
               "fit_relative_error": (torch.linalg.norm(X @ K - D) /
                                      torch.linalg.norm(D).clamp_min(1e-12)).item(),
               "background_rms": (X @ B).square().mean().sqrt().item()}


def model():
    return NanoWSP()


def trace(m, prompt):
    ids = m.tokenizer.encode(prompt)
    if len(ids) > m.config.max_seq_len:
        raise ValueError("prompt exceeds host context")
    _, t = m.forward(ids, return_hidden=True)
    return t["layer_1_mlp_hidden"][0].double(), t["layer_1_after_mlp"][0, -1].double()


def score(m, prompts):
    rows = []
    for p in prompts:
        ids = m.tokenizer.encode(p)
        if len(ids) > m.config.max_seq_len:
            raise ValueError("prompt exceeds host context")
        logits, _ = m.forward(ids)
        logits = logits[0, -1]
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        rows.append({"top1": int(logits.argmax()), "logits": logits.tolist()})
    return rows


def cold_score(checkpoint, prompt_file):
    """Worker gets only a checkpoint and a list of unlabeled prompt strings."""
    m = model()
    expected = m.weights
    saved = load_file(str(checkpoint))
    if set(saved) != set(expected) or any(saved[k].shape != expected[k].shape for k in saved):
        raise ValueError("checkpoint schema mismatch")
    m.load_checkpoint(checkpoint)
    return score(m, json.loads(prompt_file.read_text(encoding="utf-8")))


def norm_match(x, target):
    n = torch.linalg.norm(x)
    if not n > 0:
        raise ValueError("zero control norm")
    return x * (target / n)


def randomized_patch(x, seed):
    """Signed row/column permutations preserve singular values, rank and norm."""
    g = torch.Generator().manual_seed(seed + 5000)
    r, c = x.shape
    rp, cp = torch.randperm(r, generator=g), torch.randperm(c, generator=g)
    rs = 2 * torch.randint(0, 2, (r,), generator=g) - 1
    cs = 2 * torch.randint(0, 2, (c,), generator=g) - 1
    return rs[:, None] * x[rp][:, cp] * cs[None, :]


def evaluate(rows, labels, baseline):
    direct = [r["top1"] == y for r, y in zip(rows[:10], labels)]
    alt = [r["top1"] == y for r, y in zip(rows[10:20], labels)]
    retention = [r["top1"] == b["top1"] for r, b in zip(rows[20:], baseline[20:])]
    details = []
    for i, (row, label) in enumerate(zip(rows[:20], labels * 2)):
        logits = row["logits"]
        margin = logits[label] - max(v for j, v in enumerate(logits) if j != label)
        details.append({"index": i, "target": label, "top1": row["top1"], "margin": margin})
    return {"direct": sum(direct), "alternative": sum(alt),
            "retained": sum(retention), "details": details,
            "background_top1": [r["top1"] for r in rows[20:]]}


@torch.no_grad()
def pilot(seed, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    source, _, _ = fixture(seed, groups=3)
    compiled = compile_corpus(source[:10])
    facts = [(e["subject"], e["relation"], e["object"]) for e in compiled["events"]]
    objects = sorted({o for _, _, o in facts})
    if len(objects) != 10:
        raise ValueError("expected ten distinct object IDs")
    alphabet = dict(zip(objects, "ABCDEFGHIJ"))
    train = [f"{s} {r}?" for s, r, _ in facts]
    alternative = [f"{r} of {s}?" for s, r, _ in facts]
    background = [f"background{i:03d}?" for i in range(40)]
    prompts = train + alternative + background
    if len(set(prompts)) != 60:
        raise ValueError("prompt collision")
    prompt_file = output / "prompts.json"
    prompt_file.write_bytes(canonical(prompts))
    m = NanoWSP(seed=seed)
    initial = {k: v.clone() for k, v in m.weights.items()}
    labels = [m.tokenizer.encode(alphabet[o], add_bos=False)[0] for _, _, o in facts]
    pairs = [trace(m, p) for p in train]
    K = torch.stack([x[-1] for x, _ in pairs], dim=1)
    R = torch.stack([r for _, r in pairs], dim=1)
    B = torch.cat([x[:-1] for x, _ in pairs] +
                  [trace(m, p)[0][-1:] for p in background], dim=0).T
    head = m.weights["output.weight"].double()
    values = head[labels].T
    values = STRENGTH * values / torch.linalg.norm(values, dim=0).clamp_min(1e-12)
    D = values - R
    native, diagnostics = solve(K, D, B)
    wrong, _ = solve(K, values.roll(1, dims=1) - R, B)
    size = torch.linalg.norm(native)
    patches = {"base": torch.zeros_like(native), "native": native,
               "wrong": norm_match(wrong, size), "random": randomized_patch(native, seed),
               "outer": norm_match(D @ K.T, size)}
    baseline = score(m, prompts)
    results = {}
    base_norm = torch.linalg.norm(initial[WRITER].double()).item()
    for arm, patch in patches.items():
        rank = int(torch.linalg.matrix_rank(patch).item())
        if not torch.isfinite(patch).all() or rank > 10 or torch.linalg.norm(patch) > 100 * base_norm:
            raise ValueError(f"{arm}: patch outside frozen bounds")
        m.weights = {k: v.clone() for k, v in initial.items()}
        m.weights[WRITER] += patch.float()
        path = output / f"{arm}.safetensors"
        m.save_checkpoint(path)
        before = sha(path)
        tensors = load_file(str(path))
        changed = sorted(k for k in initial if not torch.equal(tensors[k], initial[k]))
        if changed != ([] if arm == "base" else [WRITER]):
            raise ValueError(f"{arm}: unexpected changed tensors {changed}")
        proc = subprocess.run([sys.executable, "-m", __package__ + ".k1a",
                               "--score", str(path), str(prompt_file)],
                              check=True, capture_output=True, text=True)
        rows = json.loads(proc.stdout)
        if len(rows) != len(prompts) or before != sha(path):
            raise ValueError("invalid or mutated cold checkpoint")
        if rows != score(m, prompts) or (arm == "base" and rows != baseline):
            raise ValueError(f"{arm}: cold reload differs")
        actual = tensors[WRITER].double() - initial[WRITER].double()
        results[arm] = {**evaluate(rows, labels, baseline), "checkpoint_sha256": before,
                        "changed": changed, "patch_rank": rank,
                        "intended_norm": torch.linalg.norm(patch).item(),
                        "actual_norm": torch.linalg.norm(actual).item(),
                        "actual_rank_rtol_1e5": int(torch.linalg.matrix_rank(actual, rtol=1e-5).item()),
                        "cold_reload_exact": True}
    m.weights = {k: v.clone() for k, v in initial.items()}
    if score(m, prompts) != baseline:
        raise ValueError("restoration failed")
    n = results["native"]
    gate = {"direct": n["direct"] >= 8,
            "advantage": all(n["direct"] - results[a]["direct"] >= 4
                             for a in ("base", "wrong", "random")),
            "preservation": n["retained"] >= 38}
    report = {"phase": "K1a", "seed": seed, "source_sha256": compiled["source_sha256"],
              "prompt_sha256": sha(prompt_file), "writer": WRITER,
              "fit": diagnostics, "arms": results, "gates": gate, "gate_pass": all(gate.values()),
              "gradient_steps": 0, "external_lookup": False, "sealed_scored": False,
              "restoration_exact": True, "torch_version": str(torch.__version__)}
    (output / "report.json").write_bytes(canonical(report) + b"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", nargs=2, type=Path)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.score:
        with torch.no_grad():
            print(json.dumps(cold_score(*args.score), allow_nan=False))
        return 0
    if args.output is None:
        parser.error("--output required")
    report = pilot(args.seed, args.output)
    summary = {k: {m: v[m] for m in ("direct", "alternative", "retained")}
               for k, v in report["arms"].items()}
    print(json.dumps({"seed": args.seed, "arms": summary, "gates": report["gates"],
                      "gate_pass": report["gate_pass"]}, sort_keys=True))
    # A scientific negative is valid evidence, not an infrastructure failure.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
