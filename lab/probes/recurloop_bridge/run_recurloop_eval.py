"""Recurloop-Inspired Dual-Loop (Vertical + Horizontal Cross-Token) with RMS-Rescaled
Gated Feedback on Pretrained TinyLlama-1.1B (Zero-Gradient Inference Test).

Motivated by Recurloop Transformer (arXiv:2612.03907, Dec 2026) and WSP-Lang `state_bridge`:
tests whether combining:
  1. Vertical depth loop:      h(t, L13)   -> h(t, L8)  via T_vert  (procrustes_scaled)
  2. Horizontal cross-token:   h(t-1, L13) -> h(t, L8)  via T_horiz (procrustes_scaled)
  3. Clean token-identity stream + RMS-rescaled feedback (preventing identity/history clash)
  4. Entropy-adaptive gating (`entropy_gate`) on uncertain tokens
beats naive raw looping AND matched-Frobenius-norm placebo bridges on held-out WikiText-2
PPL (16 paragraphs) and 40 unseen Transitive Logic & Arithmetic probes.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.state_bridge import (  # noqa: E402
    entropy_gate,
    fit_state_bridge,
    get_decoder_layers,
)
from lab.probes.tinyllama_upgrade.bench_suite import (  # noqa: E402
    WIKITEXT_PATH,
    build_reasoning_probes,
    load_wikitext_eval,
)

BASE_DIR = ROOT / "models" / "tinyllama"
REPORT_JSON = Path(__file__).resolve().parent / "recurloop_tinyllama_report.json"

L_START = 8
L_END = 13  # Re-run middle block [8..13] (6 layers)


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)


def _rms_match(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Rescale ``src`` per-token to match the exact RMS norm of ``ref`` (Recurloop RMS feedback)."""
    return src * (_rms(ref) / _rms(src))


def _load_fit_paragraphs(n_paras: int = 24) -> List[str]:
    """Load WikiText-2 paragraphs strictly disjoint from the first 16 eval paragraphs."""
    eval_set = set(load_wikitext_eval(n_eval=16))
    paras = []
    for ln in WIKITEXT_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if len(s) >= 120 and not s.startswith("=") and s not in eval_set:
            paras.append(s)
            if len(paras) >= n_paras:
                break
    return paras


def _collect_loop_anchors(model, tok, paras: List[str], max_tokens: int = 1200) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect aligned token states for:
    - Vertical:   (H_end[t],   H_start[t])
    - Horizontal: (H_end[t-1], H_start[t])
    """
    layers = get_decoder_layers(model)
    v_src, v_tgt, h_src, h_tgt = [], [], [], []
    total = 0

    for txt in paras:
        ids = tok(txt, add_special_tokens=False).input_ids[:64]
        if len(ids) < 4:
            continue
        cap: Dict[str, torch.Tensor] = {}

        def _cap_in(_m, inp):
            cap["start"] = inp[0][0].detach().float().cpu()

        def _cap_out(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cap["end"] = h[0].detach().float().cpu()

        h1 = layers[L_START].register_forward_pre_hook(_cap_in)
        h2 = layers[L_END].register_forward_hook(_cap_out)
        try:
            with torch.no_grad():
                model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False)
        finally:
            h1.remove()
            h2.remove()

        hs = cap["start"]  # [T, D]
        he = cap["end"]    # [T, D]
        v_src.append(he)
        v_tgt.append(hs)
        h_src.append(he[:-1])
        h_tgt.append(hs[1:])
        total += hs.shape[0]
        if total >= max_tokens:
            break

    return (
        torch.cat(v_src, dim=0)[:max_tokens],
        torch.cat(v_tgt, dim=0)[:max_tokens],
        torch.cat(h_src, dim=0)[:max_tokens],
        torch.cat(h_tgt, dim=0)[:max_tokens],
    )


def _forward_with_loop(
    model,
    input_ids: torch.Tensor,
    *,
    mode: str,
    br_vert: Optional[Dict[str, Any]] = None,
    br_horiz: Optional[Dict[str, Any]] = None,
    alpha: float = 0.15,
    entropy_threshold: Optional[float] = None,
) -> torch.Tensor:
    """Run TinyLlama forward with an optional second pass through layers [L_START..L_END].

    Modes:
      - 'base': single pass
      - 'raw_vertical': naive unbridged re-entry (h_end directly blended into h_start)
      - 'vertical_rms': procrustes_scaled vertical bridge + RMS-rescaled feedback
      - 'recurloop_dual': asymmetric vertical + horizontal cross-token bridge + RMS-rescaled feedback
      - 'placebo_dual': matched-Frobenius-norm placebo bridges + RMS-rescaled feedback
    """
    if mode == "base":
        with torch.no_grad():
            return model(input_ids=input_ids, use_cache=False).logits

    layers = get_decoder_layers(model)
    seq_len = input_ids.shape[1]
    pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

    # Pass 1: run normal forward and capture h_start (input to L_START), h_end (output of L_END), and base logits
    cap: Dict[str, torch.Tensor] = {}

    def _cap_in(_m, inp):
        cap["start"] = inp[0].detach().clone()

    def _cap_out(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        cap["end"] = h.detach().clone()

    h1 = layers[L_START].register_forward_pre_hook(_cap_in)
    h2 = layers[L_END].register_forward_hook(_cap_out)
    try:
        with torch.no_grad():
            base_logits = model(input_ids=input_ids, use_cache=False).logits
    finally:
        h1.remove()
        h2.remove()

    h_start = cap["start"]  # [1, T, D]
    h_end = cap["end"]      # [1, T, D]

    # Compute feedback tensor at L_START
    if mode == "raw_vertical":
        fb = h_end
    elif mode == "vertical_rms":
        assert br_vert is not None
        x = h_end[0].float()
        pred = (x - br_vert["mu_s"]) @ br_vert["T"].t() + br_vert["mu_t"]
        fb = _rms_match(pred, h_start[0].float()).unsqueeze(0).to(dtype=h_start.dtype)
    elif mode in ("recurloop_dual", "placebo_dual"):
        assert br_vert is not None and br_horiz is not None
        use_p = mode == "placebo_dual"
        Tv = br_vert["T_placebo"] if use_p else br_vert["T"]
        Th = br_horiz["T_placebo"] if use_p else br_horiz["T"]

        # Vertical stream: h(t, L_END) -> h(t, L_START)
        xv = h_end[0].float()
        pv = (xv - br_vert["mu_s"]) @ Tv.t() + br_vert["mu_t"]

        # Horizontal cross-token stream: h(t-1, L_END) -> h(t, L_START)
        xh = torch.cat([h_end[0, :1, :].float(), h_end[0, :-1, :].float()], dim=0)
        ph = (xh - br_horiz["mu_s"]) @ Th.t() + br_horiz["mu_t"]

        # Asymmetric dual-stream fusion + RMS rescaling to clean identity stream h_start
        dual = 0.5 * pv + 0.5 * ph
        fb = _rms_match(dual, h_start[0].float()).unsqueeze(0).to(dtype=h_start.dtype)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Optional entropy-adaptive gating (fire loop only on uncertain tokens!)
    if entropy_threshold is not None:
        g = entropy_gate(base_logits[0], threshold=entropy_threshold, hard=False).unsqueeze(0).unsqueeze(-1)
        eff_alpha = (alpha * g).to(dtype=h_start.dtype, device=h_start.device)
    else:
        eff_alpha = alpha

    h_re = (1.0 - eff_alpha) * h_start + eff_alpha * fb

    # Pass 2: run [L_START..end] + final norm + lm_head using model's rotary embeddings
    with torch.no_grad():
        rotary_emb = model.model.rotary_emb
        cos_sin = rotary_emb(h_re, pos_ids)
        # Build causal mask for LlamaDecoderLayer
        causal_mask = torch.full((seq_len, seq_len), float("-inf"), dtype=h_re.dtype, device=h_re.device)
        causal_mask = torch.triu(causal_mask, diagonal=1).unsqueeze(0).unsqueeze(0)

        h = h_re
        for li in range(L_START, len(layers)):
            layer_out = layers[li](
                h,
                attention_mask=causal_mask,
                position_ids=pos_ids,
                position_embeddings=cos_sin,
                use_cache=False,
            )
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
        h = model.model.norm(h)
        logits = model.lm_head(h)
    return logits


def _eval_arm(
    model,
    tok,
    eval_paras: List[str],
    reasoning_probes: List[Tuple[str, str, str]],
    *,
    mode: str,
    br_vert: Optional[Dict[str, Any]] = None,
    br_horiz: Optional[Dict[str, Any]] = None,
    alpha: float = 0.15,
    entropy_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    # 1. Held-out WikiText-2 PPL
    total_nll = 0.0
    total_toks = 0
    for txt in eval_paras:
        ids = tok(txt, add_special_tokens=False).input_ids[:80]
        if len(ids) < 2:
            continue
        inp = torch.tensor([ids], dtype=torch.long)
        lg = _forward_with_loop(
            model, inp, mode=mode, br_vert=br_vert, br_horiz=br_horiz,
            alpha=alpha, entropy_threshold=entropy_threshold,
        )[0, :-1, :].float()
        total_nll += F.cross_entropy(lg, inp[0, 1:], reduction="sum").item()
        total_toks += len(ids) - 1
    ppl = math.exp(total_nll / max(total_toks, 1))

    # 2. Unseen Reasoning probes (N=40)
    hits = 0
    margins: List[float] = []
    for prompt, pos_txt, neg_txt in reasoning_probes:
        p_id = tok(pos_txt if pos_txt.startswith(" ") else f" {pos_txt}", add_special_tokens=False).input_ids[0]
        n_id = tok(neg_txt if neg_txt.startswith(" ") else f" {neg_txt}", add_special_tokens=False).input_ids[0]
        ids = tok(prompt, add_special_tokens=False).input_ids
        inp = torch.tensor([ids], dtype=torch.long)
        lg = _forward_with_loop(
            model, inp, mode=mode, br_vert=br_vert, br_horiz=br_horiz,
            alpha=alpha, entropy_threshold=entropy_threshold,
        )[0, -1, :].float()
        m = float((lg[p_id] - lg[n_id]).item())
        hits += int(m > 0.0)
        margins.append(m)

    return {
        "wikitext2_ppl": round(ppl, 4),
        "reasoning_hits": hits,
        "reasoning_total": len(reasoning_probes),
        "reasoning_acc": round(hits / max(len(reasoning_probes), 1), 4),
        "reasoning_mean_margin": round(sum(margins) / max(len(margins), 1), 4),
    }


def main():
    t0 = time.perf_counter()
    print("=== RECURLOOP DUAL-LOOP (VERTICAL + HORIZONTAL) RMS-GATED EVAL ON TINYLLAMA-1.1B ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(BASE_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(BASE_DIR), dtype=torch.float32)
    model.eval()

    fit_paras = _load_fit_paragraphs(n_paras=24)
    eval_paras = load_wikitext_eval(n_eval=16)
    reasoning_probes = build_reasoning_probes()

    print(f"Collecting disjoint anchors from {len(fit_paras)} WikiText-2 paragraphs (L{L_END} -> L{L_START})...", flush=True)
    v_src, v_tgt, h_src, h_tgt = _collect_loop_anchors(model, tok, fit_paras, max_tokens=1200)
    br_vert = fit_state_bridge(v_src, v_tgt, method="procrustes_scaled", holdout_frac=0.2, placebo_seed=20261205)
    br_horiz = fit_state_bridge(h_src, h_tgt, method="procrustes_scaled", holdout_frac=0.2, placebo_seed=20261206)
    print(
        f"  Vertical bridge (L{L_END}[t]->L{L_START}[t]):    holdout_cos={br_vert['holdout_mean_cosine']:.4f} "
        f"(placebo={br_vert['placebo_holdout_cosine']:.4f})",
        flush=True,
    )
    print(
        f"  Horizontal bridge (L{L_END}[t-1]->L{L_START}[t]): holdout_cos={br_horiz['holdout_mean_cosine']:.4f} "
        f"(placebo={br_horiz['placebo_holdout_cosine']:.4f})",
        flush=True,
    )

    arms = [
        ("base", "base", 0.0, None),
        ("raw_vertical_a15", "raw_vertical", 0.15, None),
        ("vertical_rms_a15", "vertical_rms", 0.15, None),
        ("recurloop_dual_rms_a15", "recurloop_dual", 0.15, None),
        ("recurloop_dual_entropy_a15", "recurloop_dual", 0.15, 2.0),
        ("placebo_dual_rms_a15", "placebo_dual", 0.15, None),
    ]

    results: Dict[str, Any] = {}
    base_ppl = None
    for label, mode, alpha, ent_th in arms:
        r = _eval_arm(
            model, tok, eval_paras, reasoning_probes,
            mode=mode, br_vert=br_vert, br_horiz=br_horiz,
            alpha=alpha, entropy_threshold=ent_th,
        )
        if base_ppl is None:
            base_ppl = r["wikitext2_ppl"]
        r["ppl_ratio_vs_base"] = round(r["wikitext2_ppl"] / base_ppl, 4)
        results[label] = r
        print(
            f"  [{label:<27}] PPL={r['wikitext2_ppl']:7.4f} (x{r['ppl_ratio_vs_base']:.4f}) | "
            f"Logic={r['reasoning_hits']}/{r['reasoning_total']} ({r['reasoning_acc']:.2f}, m={r['reasoning_mean_margin']:+.3f})",
            flush=True,
        )

    report = {
        "experiment": "recurloop_dual_rms_tinyllama_v1",
        "model": "TinyLlama-1.1B (zero-gradient inference loop L8..L13 x2)",
        "loop_block": [L_START, L_END],
        "n_fit_tokens": int(v_src.shape[0]),
        "bridges": {
            "vertical": {
                "method": br_vert["method"],
                "holdout_mean_cosine": br_vert["holdout_mean_cosine"],
                "placebo_holdout_cosine": br_vert["placebo_holdout_cosine"],
                "global_scale": br_vert["global_scale"],
            },
            "horizontal": {
                "method": br_horiz["method"],
                "holdout_mean_cosine": br_horiz["holdout_mean_cosine"],
                "placebo_holdout_cosine": br_horiz["placebo_holdout_cosine"],
                "global_scale": br_horiz["global_scale"],
            },
        },
        "arms": results,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Recurloop report to {REPORT_JSON} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
