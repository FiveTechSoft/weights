"""Full-Rank Scaled Replication of 'Plato's Key' (N ~ 2,500 anchors > d_target=2048):
Donor:     Qwen3.5-0.8B (Hybrid GatedDeltaNet + Attention, L8, d=1024)
Recipient: TinyLlama-1.1B-Chat-v1.0 (Dense Llama, L7, d=2048)

Tests whether scaling cross-family mid-layer anchors from N=44 (rank-deficient) to
N ~ 2,500 (full-rank, strictly disjoint from the 20 held-out test subjects) unlocks
real causal factual transfer (top-1 exact & binary margin) above matched-norm placebo.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.state_bridge import fit_state_bridge, get_decoder_layers  # noqa: E402
from lab.probes.prh_state_bridge.run_platos_key_qwen_to_tinyllama import (  # noqa: E402
    QWEN_DIR,
    TEST_FACTS,
    TINY_DIR,
    TRAIN_FACTS,
    _eval_tinyllama_with_key_patch,
    _load_model,
)

OUT_JSON = ROOT / "lab" / "probes" / "prh_state_bridge" / "results_platos_key_scaled.json"


def _collect_disjoint_anchor_words(q_tok, t_tok, n_extra: int = 2400) -> List[str]:
    """Collect single-token words shared by Qwen3.5 and TinyLlama, strictly disjoint from TEST_FACTS."""
    forbidden = {s.lower() for s, _, _, _ in TEST_FACTS} | {a.lower() for _, _, a, _ in TEST_FACTS}
    seen = {s.lower() for s, _, _, _ in TRAIN_FACTS}
    words: List[str] = [s for s, _, _, _ in TRAIN_FACTS]

    q_vocab = q_tok.get_vocab()
    for raw_tok, _qid in sorted(q_vocab.items(), key=lambda kv: kv[1]):
        if not raw_tok.startswith("Ġ"):
            continue
        w = raw_tok[1:]
        wl = w.lower()
        if not (3 <= len(w) <= 14 and w.isalpha()):
            continue
        if wl in forbidden or wl in seen:
            continue
        if len(t_tok(w, add_special_tokens=False).input_ids) == 1:
            seen.add(wl)
            words.append(w)
        if len(words) >= len(TRAIN_FACTS) + n_extra:
            break
    return words


def _extract_batched_last_states(
    model,
    tok,
    layers,
    subjects: List[str],
    layer_idx: int,
    batch_size: int = 64,
) -> torch.Tensor:
    """Extract layer_idx hidden state at the final token of 'Subject: {s}' in left-padded batches."""
    orig_side = tok.padding_side
    orig_pad = tok.pad_token_id
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    all_vecs: List[torch.Tensor] = []
    captured: Dict[str, torch.Tensor] = {}

    def _hk(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h[:, -1, :].detach().clone().float()

    h = layers[layer_idx].register_forward_hook(_hk)
    try:
        with torch.no_grad():
            for i in range(0, len(subjects), batch_size):
                batch_texts = [f"Subject: {s}" for s in subjects[i : i + batch_size]]
                enc = tok(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False)
                model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                all_vecs.append(captured["h"])
    finally:
        h.remove()
        tok.padding_side = orig_side
        tok.pad_token_id = orig_pad

    return torch.cat(all_vecs, dim=0)


def main():
    t0 = time.perf_counter()
    q_layer, t_layer = 8, 7

    print(f"Loading Donor Qwen3.5-0.8B from {QWEN_DIR}...")
    q_model, q_tok = _load_model(QWEN_DIR)
    q_layers = get_decoder_layers(q_model)

    from transformers import AutoTokenizer

    t_tok_only = AutoTokenizer.from_pretrained(str(TINY_DIR))
    anchor_words = _collect_disjoint_anchor_words(q_tok, t_tok_only, n_extra=2400)
    test_subjects = [s for s, _, _, _ in TEST_FACTS]
    print(f"Collected {len(anchor_words)} strictly disjoint anchor subjects (44 factual + {len(anchor_words) - 44} vocab)")

    t1 = time.perf_counter()
    q_train_keys = _extract_batched_last_states(q_model, q_tok, q_layers, anchor_words, q_layer, batch_size=64)
    q_test_keys = _extract_batched_last_states(q_model, q_tok, q_layers, test_subjects, q_layer, batch_size=20)
    print(f"Extracted Qwen3.5-0.8B L{q_layer} keys {tuple(q_train_keys.shape)} in {time.perf_counter() - t1:.1f}s")
    del q_model, q_layers

    print(f"Loading Recipient TinyLlama-1.1B from {TINY_DIR}...")
    t_model, t_tok = _load_model(TINY_DIR)
    t_layers = get_decoder_layers(t_model)

    t2 = time.perf_counter()
    t_train_keys = _extract_batched_last_states(t_model, t_tok, t_layers, anchor_words, t_layer, batch_size=64)
    t_test_keys = _extract_batched_last_states(t_model, t_tok, t_layers, test_subjects, t_layer, batch_size=20)
    print(f"Extracted TinyLlama-1.1B L{t_layer} keys {tuple(t_train_keys.shape)} in {time.perf_counter() - t2:.1f}s")

    # Fit full-rank Procrustes (s * R) and Ridge (reg_lambda=10.0) + matched-norm placebos
    mu_q = q_train_keys.mean(dim=0, keepdim=True)
    mu_t = t_train_keys.mean(dim=0, keepdim=True)
    global_scale = float(((t_train_keys - mu_t).norm() / (q_train_keys - mu_q).norm().clamp_min(1e-12)).item())

    br_proc = fit_state_bridge(q_train_keys, t_train_keys, method="procrustes", holdout_frac=0.0, placebo_seed=42)
    br_ridge = fit_state_bridge(q_train_keys, t_train_keys, method="ridge", reg_lambda=10.0, holdout_frac=0.0, placebo_seed=42)

    R_proc = br_proc["T"] * global_scale
    R_proc_pl = br_proc["T_placebo"] * global_scale
    W_ridge = br_ridge["T"]
    W_ridge_pl = br_ridge["T_placebo"]

    def _map(x: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        return ((x.unsqueeze(0) - mu_q) @ M.t() + mu_t).squeeze(0)

    pred_proc = torch.stack([_map(q_test_keys[i], R_proc) for i in range(len(TEST_FACTS))])
    pred_ridge = torch.stack([_map(q_test_keys[i], W_ridge) for i in range(len(TEST_FACTS))])
    pred_pl_p = torch.stack([_map(q_test_keys[i], R_proc_pl) for i in range(len(TEST_FACTS))])
    pred_pl_r = torch.stack([_map(q_test_keys[i], W_ridge_pl) for i in range(len(TEST_FACTS))])

    cos_proc = float(torch.cosine_similarity(pred_proc - mu_t, t_test_keys - mu_t, dim=1).mean().item())
    cos_ridge = float(torch.cosine_similarity(pred_ridge - mu_t, t_test_keys - mu_t, dim=1).mean().item())
    cos_pl = float(torch.cosine_similarity(pred_pl_p - mu_t, t_test_keys - mu_t, dim=1).mean().item())
    print(f"Held-out centered key cosine (N={len(anchor_words)} fit): Procrustes={cos_proc:+.4f} | Ridge={cos_ridge:+.4f} | Placebo={cos_pl:+.4f}")

    arms = {
        "oracle_text": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "placeholder_only": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "native_key_L7": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "platos_key_procrustes": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "platos_key_ridge": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "placebo_procrustes": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "placebo_ridge": {"bin_hits": 0, "top1_hits": 0, "margins": []},
    }
    top1_hits_detail: List[Dict[str, Any]] = []

    for idx, (subj, tmpl, pos_a, neg_a) in enumerate(TEST_FACTS):
        m_or, t1_or, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=None, subject_text=subj)
        m_ph, t1_ph, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=None, subject_text="_")
        m_nat, t1_nat, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=t_test_keys[idx], subject_text="_")
        m_pr, t1_pr, tok_pr = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=pred_proc[idx], subject_text="_")
        m_ri, t1_ri, tok_ri = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=pred_ridge[idx], subject_text="_")
        m_plp, t1_plp, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=pred_pl_p[idx], subject_text="_")
        m_plr, t1_plr, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=pred_pl_r[idx], subject_text="_")

        if t1_pr or t1_ri:
            top1_hits_detail.append({
                "subject": subj, "gold": pos_a,
                "procrustes_top1": tok_pr, "procrustes_hit": t1_pr,
                "ridge_top1": tok_ri, "ridge_hit": t1_ri,
            })

        for name, (m, t1) in [
            ("oracle_text", (m_or, t1_or)),
            ("placeholder_only", (m_ph, t1_ph)),
            ("native_key_L7", (m_nat, t1_nat)),
            ("platos_key_procrustes", (m_pr, t1_pr)),
            ("platos_key_ridge", (m_ri, t1_ri)),
            ("placebo_procrustes", (m_plp, t1_plp)),
            ("placebo_ridge", (m_plr, t1_plr)),
        ]:
            arms[name]["bin_hits"] += int(m > 0.0)
            arms[name]["top1_hits"] += int(t1)
            arms[name]["margins"].append(m)

    summary = {}
    print(f"\n=== FULL-RANK CAUSAL HELD-OUT TRANSFER (N_anchors={len(anchor_words)}, N_test=20, NO subject in prompt) ===")
    for name, d in arms.items():
        bin_acc = d["bin_hits"] / len(TEST_FACTS)
        top1_acc = d["top1_hits"] / len(TEST_FACTS)
        mean_m = sum(d["margins"]) / len(TEST_FACTS)
        summary[name] = {
            "binary_acc": round(bin_acc, 4),
            "binary_hits": d["bin_hits"],
            "top1_exact_acc": round(top1_acc, 4),
            "top1_exact_hits": d["top1_hits"],
            "total": len(TEST_FACTS),
            "mean_margin": round(mean_m, 4),
        }
        print(
            f"  {name:22s}: binary={bin_acc:.2f} ({d['bin_hits']:2d}/20) | "
            f"top1_exact={top1_acc:.2f} ({d['top1_hits']:2d}/20) | mean_margin={mean_m:+.3f}"
        )

    if top1_hits_detail:
        print("  Exact top-1 hits without subject text:")
        for item in top1_hits_detail:
            print("   ", item)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "experiment": "platos_key_scaled_qwen35_08b_to_tinyllama_1_1b",
        "donor": "Qwen3.5-0.8B (L8, 1024d)",
        "recipient": "TinyLlama-1.1B-Chat-v1.0 (L7, 2048d)",
        "n_anchors": len(anchor_words),
        "n_heldout_facts": len(TEST_FACTS),
        "global_scale_s": round(global_scale, 4),
        "heldout_centered_key_cosine": {
            "procrustes": round(cos_proc, 4),
            "ridge": round(cos_ridge, 4),
            "placebo": round(cos_pl, 4),
        },
        "causal_arms": summary,
        "exact_top1_hits": top1_hits_detail,
        "elapsed_seconds": elapsed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved scaled Plato's Key report to {OUT_JSON} ({elapsed}s)")


if __name__ == "__main__":
    main()
