"""Read-only replay of K1a, with geometric diagnostics on already-used dev prompts."""
import argparse
import json
from pathlib import Path

import torch

from engine.nanowsp_runtime import NanoWSP
from .compile_tables import canonical
from .fixtures import fixture
from .k1a import trace, solve, score, STRENGTH, WRITER

EXPECTED = {0: (10, 2, 37), 1: (10, 3, 40), 2: (10, 3, 38)}


def cosine(a, b):
    return float(torch.dot(a, b) / (torch.linalg.norm(a) * torch.linalg.norm(b)).clamp_min(1e-12))


def margin(row, label):
    logits = row["logits"]
    return logits[label] - max(v for j, v in enumerate(logits) if j != label)


@torch.no_grad()
def diagnostic(seed):
    torch.set_num_threads(1)
    _, facts, _ = fixture(seed, groups=3)
    facts = facts[:10]
    alphabet = dict(zip(sorted({o for _, _, o in facts}), "ABCDEFGHIJ"))
    train = [f"{s} {r}?" for s, r, _ in facts]
    alt = [f"{r} of {s}?" for s, r, _ in facts]
    bg = [f"background{i:03d}?" for i in range(40)]
    prompts = train + alt + bg
    m = NanoWSP(seed=seed)
    labels = [m.tokenizer.encode(alphabet[o], add_bos=False)[0] for _, _, o in facts]
    captured = [trace(m, p) for p in prompts]
    K = torch.stack([x[-1] for x, _ in captured[:10]], dim=1)
    R = torch.stack([r for _, r in captured[:10]], dim=1)
    B = torch.cat([x[:-1] for x, _ in captured[:10]] +
                  [x[-1:] for x, _ in captured[20:]], dim=0).T
    values = m.weights["output.weight"].double()[labels].T
    values = STRENGTH * values / torch.linalg.norm(values, dim=0).clamp_min(1e-12)
    native, fit = solve(K, values - R, B)
    before = score(m, prompts)
    original = m.weights[WRITER].clone()
    m.weights[WRITER] = original + native.float()
    X = m.weights[WRITER].double() - original.double()
    after = score(m, prompts)
    # This is an in-memory replay only, not a new candidate or saved checkpoint.
    m.weights[WRITER] = original
    if score(m, prompts) != before:
        raise ValueError("restoration mismatch")
    replay = (sum(r["top1"] == y for r, y in zip(after[:10], labels)),
              sum(r["top1"] == y for r, y in zip(after[10:20], labels)),
              sum(a["top1"] == b["top1"] for a, b in zip(after[20:], before[20:])))
    if replay != EXPECTED[seed]:
        raise ValueError(f"prior execution did not reproduce: {replay} vs {EXPECTED[seed]}")
    U, S, _ = torch.linalg.svd(K, full_matrices=False)
    span = U[:, S > S[0] * 1e-8]
    association = []
    for j in range(20):
        i = j % 10
        seq, residual = captured[j]
        k = seq[-1]
        similarities = [cosine(k, K[:, t]) for t in range(10)]
        desired = values[:, i] - residual
        push = X @ k
        association.append({
            "index": i, "family": "direct" if j < 10 else "alternative",
            "correct": after[j]["top1"] == labels[i],
            "nearest": max(range(10), key=lambda t: similarities[t]),
            "self_cosine": similarities[i],
            "cosine_margin": similarities[i] - max(v for t, v in enumerate(similarities) if t != i),
            "span_norm_fraction": float(torch.linalg.norm(span.T @ k) / torch.linalg.norm(k)),
            "push_norm": float(torch.linalg.norm(push)),
            "push_target_cosine": cosine(push, desired),
            "relative_residual_error": float(torch.linalg.norm(push - desired) / torch.linalg.norm(desired)),
            "base_margin": margin(before[j], labels[i]), "edited_margin": margin(after[j], labels[i]),
        })
    background = []
    for j in range(20, 60):
        label = before[j]["top1"]
        background.append({
            "index": j - 20, "retained": after[j]["top1"] == label,
            "push_norm": float(torch.linalg.norm(X @ captured[j][0][-1])),
            "base_margin": margin(before[j], label), "edited_margin": margin(after[j], label),
        })
    def med(rows, key):
        return float(torch.tensor([r[key] for r in rows], dtype=torch.float64).quantile(.5)) if rows else None
    def aggregate(rows):
        return {"n": len(rows), "nearest_correct": sum(r["nearest"] == r["index"] for r in rows),
                **{f"median_{k}": med(rows, k) for k in (
                    "cosine_margin", "span_norm_fraction", "push_target_cosine",
                    "relative_residual_error", "edited_margin")}}
    alternative = association[10:]
    summary = {"seed": seed, "replay": replay, "direct_rank": int(torch.linalg.matrix_rank(K)),
               "background_rank": int(torch.linalg.matrix_rank(B)),
               "direct_condition": float(S[0] / S[-1]), "fit": fit,
               "actual_patch_norm": float(torch.linalg.norm(X)),
               "alternative": aggregate(alternative),
               "alternative_correct": aggregate([r for r in alternative if r["correct"]]),
               "alternative_wrong": aggregate([r for r in alternative if not r["correct"]]),
               "background_flips": sum(not r["retained"] for r in background),
               "background_retained_push_median": med([r for r in background if r["retained"]], "push_norm"),
               "background_flipped_push_median": med([r for r in background if not r["retained"]], "push_norm")}
    return {"summary": summary, "association": association, "background": background,
            "sealed_scored": False, "new_candidate": False, "torch_version": str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = diagnostic(args.seed)
    with args.output.open("xb") as f:
        f.write(canonical(result) + b"\n")
    print(json.dumps(result["summary"], sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
