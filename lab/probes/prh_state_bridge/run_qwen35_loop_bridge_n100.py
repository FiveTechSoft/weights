"""Scaled N=100 Preregistered Zero-Gradient Recurrent-Depth Loop Bridge Test on Qwen3.5-0.8B.

Tests whether the pilot signal (loop_ridge_a0.25 beating base and matched-norm placebo on
reasoning margin and accuracy without backprop) holds at N=100 deterministic reasoning items
and ~2,000 WikiText-2 anchor tokens for fitting T_{15 -> 7}.

Reports paired per-item margin differences (mean, SE, paired t-stat, win/loss/tie counts)
and strictly disjoint WikiText-2 held-out perplexity across 4 arms:
  1. base
  2. loop_raw_a1.0
  3. loop_ridge_a0.25
  4. loop_placebo_a0.25 (same Frobenius norm as T_ridge)
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.state_bridge import fit_state_bridge, get_decoder_layers  # noqa: E402
from lab.probes.prh_state_bridge.run_qwen35_loop_bridge import (  # noqa: E402
    ARITH_PREFIX,
    TRANSITIVE_PREFIX,
    _forward_with_loop,
    _load_qwen35,
)

HF_DIR = ROOT / "hf_cache" / "qwen35-08b-hf"
WIKITEXT_PATH = ROOT / "data" / "bench" / "wikitext2_test.txt"
OUT_JSON = ROOT / "lab" / "probes" / "prh_state_bridge" / "results_qwen35_loop_bridge_n100.json"


def _load_wikitext_splits(path: Path, n_fit: int = 45, n_eval: int = 16) -> Tuple[List[str], List[str]]:
    lines = [
        ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(ln.strip()) >= 80 and not ln.strip().startswith("=")
    ]
    if len(lines) < n_fit + n_eval:
        raise RuntimeError(f"Not enough WikiText-2 lines ({len(lines)}) in {path}")
    # Strictly disjoint slices with a gap
    fit_lines = lines[:n_fit]
    eval_lines = lines[n_fit + 20 : n_fit + 20 + n_eval]
    return fit_lines, eval_lines


def _build_n100_probes(seed: int = 2026) -> List[Tuple[str, str, str, str]]:
    """Generate 100 deterministic, balanced probes (50 transitive + 50 arithmetic)."""
    rng = random.Random(seed)
    probes: List[Tuple[str, str, str, str]] = []

    names_pool = [
        ("Mia", "Leo", "Sam"), ("Kai", "Ben", "Max"), ("Nora", "Owen", "Zoe"),
        ("Liam", "Emma", "Noah"), ("Aria", "Ezra", "Maya"), ("Eli", "Ruby", "Jack"),
        ("Iris", "Luke", "Jade"), ("Hugo", "Vera", "Omar"), ("Tessa", "Ryan", "Cora"),
        ("Milo", "Nina", "Theo"), ("Sora", "Cole", "Lila"), ("Finn", "Gwen", "Adam"),
        ("Paul", "Anne", "Mark"),
    ]
    relations = [
        ("taller", "shorter", "tallest"),
        ("older", "younger", "oldest"),
        ("faster", "slower", "fastest"),
        ("stronger", "weaker", "strongest"),
    ]

    # 50 transitive probes (25 forward, 25 reverse; option order balanced)
    for idx in range(50):
        a, b, c = names_pool[idx % len(names_pool)]
        rel_hi, rel_lo, sup = relations[idx % len(relations)]
        if idx % 2 == 0:
            q = f"Facts: {a} is {rel_hi} than {b}. {b} is {rel_hi} than {c}.\nWho is {sup} ({a} or {c})?"
            pos, neg = f" {a}", f" {c}"
        else:
            q = f"Facts: {a} is {rel_lo} than {b}. {b} is {rel_lo} than {c}.\nWho is {sup} ({a} or {c})?"
            pos, neg = f" {c}", f" {a}"
        probes.append(("transitive", TRANSITIVE_PREFIX + q, pos, neg))

    # 50 arithmetic comparison probes (25 Yes, 25 No)
    for idx in range(50):
        a = rng.randint(10, 48)
        b = rng.randint(5, 29)
        s = a + b
        if idx % 2 == 0:
            thresh = s - rng.randint(1, 7)
            pos, neg = " Yes", " No"
        else:
            thresh = s + rng.randint(1, 7)
            pos, neg = " No", " Yes"
        q = f"Compute: {a} + {b} = {s}. Is {s} greater than {thresh} (Yes or No)?"
        probes.append(("arithmetic", ARITH_PREFIX + q, pos, neg))

    return probes


def _eval_arm(
    model,
    tok,
    layers,
    ppl_texts: List[str],
    probes: List[Tuple[str, str, str, str]],
    *,
    start_layer: int,
    end_layer: int,
    map_fn: Optional[Callable[[torch.Tensor], torch.Tensor]],
    alpha: float,
) -> Dict[str, Any]:
    # 1. Held-out WikiText-2 perplexity
    tot_loss, n_tok = 0.0, 0
    for text in ppl_texts:
        ids = tok(text, add_special_tokens=False).input_ids[:96]
        inp = torch.tensor([ids], dtype=torch.long)
        logits = _forward_with_loop(model, layers, inp, start_layer=start_layer, end_layer=end_layer, map_fn=map_fn, alpha=alpha)
        shift_logits = logits[0, :-1, :].float()
        shift_labels = inp[0, 1:]
        tot_loss += float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
        n_tok += int(shift_labels.numel())
    ppl = math.exp(min(tot_loss / max(n_tok, 1), 30.0))

    # 2. N=100 reasoning probes
    per_item_margins: List[float] = []
    per_item_hits: List[int] = []
    by_cat: Dict[str, Dict[str, Any]] = {"transitive": {"hits": 0, "n": 0, "margins": []}, "arithmetic": {"hits": 0, "n": 0, "margins": []}}

    for cat, prompt, pos_txt, neg_txt in probes:
        pos_id = tok(pos_txt, add_special_tokens=False).input_ids[0]
        neg_id = tok(neg_txt, add_special_tokens=False).input_ids[0]
        ids = tok(prompt, add_special_tokens=False).input_ids
        inp = torch.tensor([ids], dtype=torch.long)
        logits = _forward_with_loop(model, layers, inp, start_layer=start_layer, end_layer=end_layer, map_fn=map_fn, alpha=alpha)
        m = float((logits[0, -1, pos_id] - logits[0, -1, neg_id]).item())
        hit = int(m > 0.0)
        per_item_margins.append(m)
        per_item_hits.append(hit)
        by_cat[cat]["hits"] += hit
        by_cat[cat]["n"] += 1
        by_cat[cat]["margins"].append(m)

    return {
        "heldout_ppl": round(ppl, 4),
        "n_ppl_tokens": n_tok,
        "reasoning_acc": round(sum(per_item_hits) / len(probes), 4),
        "reasoning_hits": sum(per_item_hits),
        "reasoning_total": len(probes),
        "reasoning_mean_margin": round(sum(per_item_margins) / len(probes), 4),
        "by_category": {
            c: {
                "acc": round(v["hits"] / v["n"], 4),
                "hits": v["hits"],
                "total": v["n"],
                "mean_margin": round(sum(v["margins"]) / v["n"], 4),
            }
            for c, v in by_cat.items()
        },
        "_margins": per_item_margins,
        "_hits": per_item_hits,
    }


def _paired_stats(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    diffs = [x - y for x, y in zip(a["_margins"], b["_margins"])]
    n = len(diffs)
    mean_d = sum(diffs) / n
    var = sum((d - mean_d) ** 2 for d in diffs) / max(n - 1, 1)
    se = math.sqrt(var / n)
    t_stat = mean_d / se if se > 1e-12 else 0.0
    wins = sum(1 for ha, hb in zip(a["_hits"], b["_hits"]) if ha == 1 and hb == 0)
    losses = sum(1 for ha, hb in zip(a["_hits"], b["_hits"]) if ha == 0 and hb == 1)
    margin_wins = sum(1 for d in diffs if d > 0)
    return {
        "delta_acc": round(a["reasoning_acc"] - b["reasoning_acc"], 4),
        "acc_wins_vs_losses": [wins, losses],
        "delta_margin_mean": round(mean_d, 4),
        "delta_margin_se": round(se, 4),
        "paired_t_stat": round(t_stat, 3),
        "margin_improved_count": f"{margin_wins}/{n}",
    }


def main():
    t0 = time.perf_counter()
    start_layer, end_layer = 8, 15
    fit_texts, eval_ppl_texts = _load_wikitext_splits(WIKITEXT_PATH, n_fit=45, n_eval=16)
    probes = _build_n100_probes(seed=2026)

    print(f"Loading Qwen3.5-0.8B from {HF_DIR} ...")
    model, tok = _load_qwen35(HF_DIR)
    layers = get_decoder_layers(model)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | loop block L{start_layer}..L{end_layer}")

    # Collect ~2,000 WikiText-2 token pairs (H_15, H_7) with zero gradients
    xs, ys = [], []
    buf: Dict[str, torch.Tensor] = {}

    def _cap_in(_mod, args):
        buf["in"] = args[0][0].detach().clone().float()

    def _cap_out(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        buf["out"] = h[0].detach().clone().float()

    h1 = layers[start_layer].register_forward_pre_hook(_cap_in)
    h2 = layers[end_layer].register_forward_hook(_cap_out)
    try:
        with torch.no_grad():
            for text in fit_texts:
                ids = tok(text, add_special_tokens=False).input_ids[:64]
                if len(ids) <= 2:
                    continue
                model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
                xs.append(buf["out"][1:])
                ys.append(buf["in"][1:])
    finally:
        h1.remove()
        h2.remove()

    X_all = torch.cat(xs, dim=0)
    Y_all = torch.cat(ys, dim=0)
    print(f"Collected {X_all.shape[0]} WikiText-2 token pairs ({X_all.shape[1]}d) -> fitting Ridge T_{{15->7}}...")

    bridge = fit_state_bridge(X_all, Y_all, method="ridge", reg_lambda=10.0, holdout_frac=0.2, placebo_seed=42)
    T = bridge["T"]
    T_pl = bridge["T_placebo"]
    mu_s = bridge["mu_s"]
    mu_t = bridge["mu_t"]
    print(
        f"Bridge held-out cosine={bridge['holdout_mean_cosine']:.4f} (placebo={bridge['placebo_holdout_cosine']:.4f}) | "
        f"R2={bridge['holdout_r2']:.4f} (placebo={bridge['placebo_holdout_r2']:.4f}) | beats_placebo={bridge['beats_placebo']}"
    )

    def _apply_mat(mat: torch.Tensor):
        def _fn(h: torch.Tensor) -> torch.Tensor:
            orig_shape = h.shape
            flat = h.float().reshape(-1, orig_shape[-1])
            out = (flat - mu_s) @ mat.t() + mu_t
            return out.reshape(orig_shape)
        return _fn

    arms_spec = [
        ("base", None, 0.0),
        ("loop_raw_a1.0", lambda h: h, 1.0),
        ("loop_ridge_a0.25", _apply_mat(T), 0.25),
        ("loop_placebo_a0.25", _apply_mat(T_pl), 0.25),
    ]

    raw_results = {}
    for name, fn, alpha in arms_spec:
        r = _eval_arm(model, tok, layers, eval_ppl_texts, probes, start_layer=start_layer, end_layer=end_layer, map_fn=fn, alpha=alpha)
        raw_results[name] = r
        print(
            f"  {name:20s}: ppl={r['heldout_ppl']:8.3f} | "
            f"acc={r['reasoning_acc']:.2f} ({r['reasoning_hits']}/{r['reasoning_total']}) | "
            f"margin={r['reasoning_mean_margin']:+.3f} | "
            f"trans={r['by_category']['transitive']['acc']:.2f} arith={r['by_category']['arithmetic']['acc']:.2f}"
        )

    paired_vs_base = _paired_stats(raw_results["loop_ridge_a0.25"], raw_results["base"])
    paired_vs_placebo = _paired_stats(raw_results["loop_ridge_a0.25"], raw_results["loop_placebo_a0.25"])
    paired_vs_raw = _paired_stats(raw_results["loop_ridge_a0.25"], raw_results["loop_raw_a1.0"])
    print("\nPaired stats (loop_ridge_a0.25 vs base):   ", json.dumps(paired_vs_base))
    print("Paired stats (loop_ridge_a0.25 vs placebo):", json.dumps(paired_vs_placebo))
    print("Paired stats (loop_ridge_a0.25 vs raw):    ", json.dumps(paired_vs_raw))

    # Strip internal arrays before saving JSON
    clean_arms = {k: {fk: fv for fk, fv in v.items() if not fk.startswith("_")} for k, v in raw_results.items()}
    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "experiment": "qwen35_08b_zero_gradient_loop_bridge_n100",
        "model": str(HF_DIR),
        "loop_block": [start_layer, end_layer],
        "n_anchor_tokens": int(X_all.shape[0]),
        "n_reasoning_probes": len(probes),
        "bridge_fit": {
            "method": bridge["method"],
            "reg_lambda": bridge["reg_lambda"],
            "holdout_mean_cosine": round(bridge["holdout_mean_cosine"], 4),
            "placebo_holdout_cosine": round(bridge["placebo_holdout_cosine"], 4),
            "holdout_r2": round(bridge["holdout_r2"], 4),
            "placebo_holdout_r2": round(bridge["placebo_holdout_r2"], 4),
            "beats_placebo": bridge["beats_placebo"],
            "matrix_frobenius_norm": round(bridge["matrix_frobenius_norm"], 4),
            "placebo_frobenius_norm": round(bridge["placebo_frobenius_norm"], 4),
        },
        "arms": clean_arms,
        "paired_comparisons": {
            "ridge_vs_base": paired_vs_base,
            "ridge_vs_placebo": paired_vs_placebo,
            "ridge_vs_raw": paired_vs_raw,
        },
        "elapsed_seconds": elapsed,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved verified N=100 report to {OUT_JSON} ({elapsed}s)")


if __name__ == "__main__":
    main()
