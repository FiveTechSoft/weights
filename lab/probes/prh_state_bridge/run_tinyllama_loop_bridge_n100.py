"""Cross-Architecture Replication: Zero-Gradient Recurrent-Depth Loop Bridge on TinyLlama-1.1B.

Replicates the preregistered N=100 + WikiText-2 held-out PPL experiment from Qwen3.5-0.8B
onto a standard dense Llama architecture: TinyLlama-1.1B-Chat-v1.0 (22 layers, hidden_size=2048).

Loops the central 10-layer block L6..L15 twice (22 -> 32 effective layers) with a closed-form
Ridge bridge T_{15 -> 5} fitted on ~2,500 WikiText-2 tokens (zero backpropagation), comparing:
  1. base               : standard 1-pass forward (22 layers)
  2. loop_raw_a1.0      : naive 2-pass loop (h_reenter = h_15, no bridge)
  3. loop_ridge_a0.25   : 2-pass loop with h_reenter = 0.75 * h_5 + 0.25 * T_ridge(h_15)
  4. loop_placebo_a0.25 : 2-pass loop with same-Frobenius-norm T_placebo and alpha=0.25
"""
from __future__ import annotations

import json
import math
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
from lab.probes.prh_state_bridge.run_qwen35_loop_bridge_n100 import (  # noqa: E402
    _build_n100_probes,
    _load_wikitext_splits,
    _paired_stats,
)

TINYLLAMA_DIR = ROOT / "models" / "tinyllama"
WIKITEXT_PATH = ROOT / "data" / "bench" / "wikitext2_test.txt"
OUT_JSON = ROOT / "lab" / "probes" / "prh_state_bridge" / "results_tinyllama_loop_bridge_n100.json"


def _load_tinyllama(model_dir: Path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32)
    model.eval()
    return model, tok


def _forward_with_loop_llama(
    model,
    layers,
    input_ids: torch.Tensor,
    *,
    start_layer: int,
    end_layer: int,
    map_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Run forward pass on LlamaDecoderLayer with optional 2nd pass through layers[start_layer..end_layer]."""
    if map_fn is None or alpha == 0.0:
        with torch.no_grad():
            return model(input_ids=input_ids, use_cache=False).logits

    captured: Dict[str, Any] = {}
    reentering = {"flag": False}

    def _pre_start(_mod, args, kwargs):
        if reentering["flag"]:
            return
        captured["h_in"] = args[0].detach().clone()
        captured["kwargs"] = {
            k: v for k, v in kwargs.items()
            if k in ("attention_mask", "position_ids", "position_embeddings", "cache_position")
        }

    def _post_end(_mod, _inp, out):
        if reentering["flag"]:
            return out
        h_out = out[0] if isinstance(out, tuple) else out
        h_in = captured["h_in"]
        mapped = map_fn(h_out).to(device=h_out.device, dtype=h_out.dtype)
        h_cur = (1.0 - alpha) * h_in + alpha * mapped

        reentering["flag"] = True
        try:
            for li in range(start_layer, end_layer + 1):
                h_cur = layers[li](
                    h_cur,
                    past_key_values=None,
                    use_cache=False,
                    **captured["kwargs"],
                )
                if isinstance(h_cur, tuple):
                    h_cur = h_cur[0]
        finally:
            reentering["flag"] = False

        return (h_cur,) + out[1:] if isinstance(out, tuple) else h_cur

    h1 = layers[start_layer].register_forward_pre_hook(_pre_start, with_kwargs=True)
    h2 = layers[end_layer].register_forward_hook(_post_end)
    try:
        with torch.no_grad():
            return model(input_ids=input_ids, use_cache=False).logits
    finally:
        h1.remove()
        h2.remove()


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
    tot_loss, n_tok = 0.0, 0
    for text in ppl_texts:
        ids = tok(text, add_special_tokens=False).input_ids[:96]
        inp = torch.tensor([ids], dtype=torch.long)
        logits = _forward_with_loop_llama(
            model, layers, inp, start_layer=start_layer, end_layer=end_layer, map_fn=map_fn, alpha=alpha
        )
        shift_logits = logits[0, :-1, :].float()
        shift_labels = inp[0, 1:]
        tot_loss += float(F.cross_entropy(shift_logits, shift_labels, reduction="sum").item())
        n_tok += int(shift_labels.numel())
    ppl = math.exp(min(tot_loss / max(n_tok, 1), 30.0))

    per_item_margins: List[float] = []
    per_item_hits: List[int] = []
    by_cat: Dict[str, Dict[str, Any]] = {
        "transitive": {"hits": 0, "n": 0, "margins": []},
        "arithmetic": {"hits": 0, "n": 0, "margins": []},
    }

    for cat, prompt, pos_txt, neg_txt in probes:
        # SentencePiece (TinyLlama) often includes leading space in token when encoded without leading space
        pos_id = tok(pos_txt.strip(), add_special_tokens=False).input_ids[0]
        neg_id = tok(neg_txt.strip(), add_special_tokens=False).input_ids[0]
        ids = tok(prompt, add_special_tokens=False).input_ids
        inp = torch.tensor([ids], dtype=torch.long)
        logits = _forward_with_loop_llama(
            model, layers, inp, start_layer=start_layer, end_layer=end_layer, map_fn=map_fn, alpha=alpha
        )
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


def main():
    t0 = time.perf_counter()
    start_layer, end_layer = 6, 15  # 10 central layers of 22-layer TinyLlama -> 32 effective layers
    fit_texts, eval_ppl_texts = _load_wikitext_splits(WIKITEXT_PATH, n_fit=45, n_eval=16)
    probes = _build_n100_probes(seed=2026)

    print(f"Loading TinyLlama-1.1B from {TINYLLAMA_DIR} ...")
    model, tok = _load_tinyllama(TINYLLAMA_DIR)
    layers = get_decoder_layers(model)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | layers={len(layers)} | loop block L{start_layer}..L{end_layer}")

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
    print(f"Collected {X_all.shape[0]} WikiText-2 token pairs ({X_all.shape[1]}d) -> fitting Ridge T_{{15->5}}...")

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
        r = _eval_arm(
            model, tok, layers, eval_ppl_texts, probes,
            start_layer=start_layer, end_layer=end_layer, map_fn=fn, alpha=alpha,
        )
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

    clean_arms = {k: {fk: fv for fk, fv in v.items() if not fk.startswith("_")} for k, v in raw_results.items()}
    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "experiment": "tinyllama_1_1b_zero_gradient_loop_bridge_n100",
        "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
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
    print(f"\nSaved verified TinyLlama N=100 report to {OUT_JSON} ({elapsed}s)")


if __name__ == "__main__":
    main()
