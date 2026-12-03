"""Falsifiable PRH / Pre-Core State-Bridge Pilot v2 on Hybrid Qwen3.5-0.8B.

Fixes both design bottlenecks diagnosed in v1:
1. Strong 2-shot single-token oracle prompts (oracle acc >= 90%, margin >> 1.0) so
   normalized oracle margin recovery is high-SNR instead of dividing by ~0.13.
2. N = 160 diverse training anchors (strictly disjoint from the 8 held-out test nouns)
   to fit ONE closed-form Ridge bridge T via engine.wsplang.compute_geometric_bridge.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.wsplang import compute_geometric_bridge  # noqa: E402

HF_DIR = ROOT / "hf_cache" / "qwen35-08b-hf"
OUT_JSON = ROOT / "lab" / "probes" / "prh_state_bridge" / "results_qwen35_08b_v2.json"

# Test 1: 12 balanced items (6 animal, 6 object), single-token answers (" animal" vs " object")
TEST1_PREFIX = (
    "Item: a small brown rabbit\n"
    "Category (animal or object): animal\n\n"
    "Item: a heavy steel hammer\n"
    "Category (animal or object): object\n\n"
    "Item:"
)
TEST1_SUFFIX = "\nCategory (animal or object):"

TEST1_ITEMS: List[Tuple[str, str, str]] = [
    ("a loud barking dog", " animal", " object"),
    ("a tiny yellow canary", " animal", " object"),
    ("a fierce jungle tiger", " animal", " object"),
    ("a gentle gray elephant", " animal", " object"),
    ("a fast red fox", " animal", " object"),
    ("a playful ocean dolphin", " animal", " object"),
    ("a shiny brass trumpet", " object", " animal"),
    ("a sharp kitchen knife", " object", " animal"),
    ("a wooden rocking chair", " object", " animal"),
    ("a rusty iron anchor", " object", " animal"),
    ("a glass reading lamp", " object", " animal"),
    ("a leather travel suitcase", " object", " animal"),
]

# 8 strictly held-out concepts for Test 2 (zero overlap with 160 training phrases)
HELDOUT_CONCEPTS: List[Tuple[str, str]] = [
    ("a loud barking dog", "dog"),
    ("a soft purring cat", "cat"),
    ("a singing blue bird", "bird"),
    ("a roaring golden lion", "lion"),
    ("a ringing bronze bell", "bell"),
    ("a speeding freight train", "train"),
    ("a grand wooden piano", "piano"),
    ("a ticking antique clock", "clock"),
]

# Build 160 diverse training phrases (strictly disjoint from all 8 held-out nouns)
_TRAIN_ADJS = [
    "a loud", "a quiet", "a bright", "a dark", "a heavy",
    "a tiny", "an old", "a new", "a cold", "a warm",
]
_TRAIN_NOUNS = [
    "red wolf", "gray bear", "brown horse", "green frog",
    "white duck", "black crow", "silver fish", "wild deer",
    "steel drum", "brass horn", "wood chair", "iron gate",
    "glass bottle", "stone bridge", "paper kite", "copper kettle",
]
BRIDGE_TRAIN_PHRASES: List[str] = [f"{adj} {noun}" for adj in _TRAIN_ADJS for noun in _TRAIN_NOUNS]
assert len(BRIDGE_TRAIN_PHRASES) == 160

TEST2_FEWSHOT = (
    "First: a loud siren\n"
    "Second: a quiet drum\n"
    "Which was first (siren or drum)? siren\n\n"
    "First: a cold rain\n"
    "Second: a warm fire\n"
    "Which was first (fire or rain)? rain\n\n"
    "First:"
)


def _load_qwen35(hf_dir: Path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(hf_dir))
    try:
        model = AutoModelForCausalLM.from_pretrained(str(hf_dir), dtype=torch.float32)
    except Exception:
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(hf_dir), dtype=torch.float32)
    model.eval()
    return model, tok


def _get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    raise RuntimeError("Could not locate decoder layers on model")


def _get_embed_tokens(model):
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "embed_tokens"):
        return model.model.language_model.embed_tokens
    if hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        return model.model.embed_tokens
    return model.get_input_embeddings()


def _first_token_id(tok, text: str) -> int:
    ids = tok(text, add_special_tokens=False).input_ids
    if not ids:
        raise ValueError(f"Empty tokenization for {text!r}")
    return int(ids[0])


def _extract_layer_k_states(model, tok, layers, phrase: str, layer_indices: List[int], k: int) -> Dict[int, torch.Tensor]:
    prefix_ids = tok("Item:", add_special_tokens=False).input_ids
    full_ids = tok(f"Item: {phrase}", add_special_tokens=False).input_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long)

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for li in layer_indices:
        def _mk(idx):
            def _hk(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                desc_h = h[0, len(prefix_ids):, :].detach().clone()
                if desc_h.shape[0] >= k:
                    sel = desc_h[-k:, :]
                else:
                    pad = desc_h[:1, :].repeat(k - desc_h.shape[0], 1)
                    sel = torch.cat([pad, desc_h], dim=0)
                captured[idx] = sel
            return _hk
        hooks.append(layers[li].register_forward_hook(_mk(li)))

    try:
        with torch.no_grad():
            model(input_ids=input_ids)
    finally:
        for h in hooks:
            h.remove()
    return captured


def _forward_logit_margin(
    model,
    layers,
    prompt_ids: List[int],
    pos_id: int,
    neg_id: int,
    *,
    patch_layer: int | None = None,
    patch_spans: List[Tuple[int, torch.Tensor]] | None = None,
) -> float:
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    hook = None
    if patch_layer is not None and patch_spans:
        def _hk(_mod, _inp, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                for start_idx, vecs in patch_spans:
                    k_len = vecs.shape[0]
                    h[0, start_idx:start_idx + k_len, :] = vecs.to(device=h.device, dtype=h.dtype)
                return (h,) + out[1:]
            else:
                h = out.clone()
                for start_idx, vecs in patch_spans:
                    k_len = vecs.shape[0]
                    h[0, start_idx:start_idx + k_len, :] = vecs.to(device=h.device, dtype=h.dtype)
                return h
        hook = layers[patch_layer].register_forward_hook(_hk)

    try:
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits[0, -1, :]
        return float((logits[pos_id] - logits[neg_id]).item())
    finally:
        if hook is not None:
            hook.remove()


def _matched_norm_placebo(vecs: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rand = torch.randn(vecs.shape, generator=g, dtype=vecs.dtype)
    true_norms = vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    rand_norms = rand.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return rand * (true_norms / rand_norms)


def main():
    t0 = time.perf_counter()
    print(f"Loading Qwen3.5-0.8B from {HF_DIR} ...")
    model, tok = _load_qwen35(HF_DIR)
    layers = _get_layers(model)
    embed_tokens = _get_embed_tokens(model)
    print(f"Loaded in {time.perf_counter() - t0:.1f}s | layers={len(layers)}")

    ph_id = _first_token_id(tok, " _")
    sweep_layers = [2, 6, 10, 14, 18, 22]
    k_values = [1, 4]

    # =========================================================================
    # TEST 1: Depth x K Oracle Logit-Margin Recovery (2-shot strong oracle)
    # =========================================================================
    print("\n=== TEST 1: Depth x K Oracle Logit-Margin Recovery (2-shot animal vs object) ===")
    prefix_ids = tok(TEST1_PREFIX, add_special_tokens=False).input_ids
    suffix_ids = tok(TEST1_SUFFIX, add_special_tokens=False).input_ids

    oracle_margins = []
    base_margins = {k: [] for k in k_values}
    item_states = {k: [] for k in k_values}

    for desc, pos_txt, neg_txt in TEST1_ITEMS:
        pos_id = _first_token_id(tok, pos_txt)
        neg_id = _first_token_id(tok, neg_txt)
        oracle_ids = tok(f"{TEST1_PREFIX} {desc}{TEST1_SUFFIX}", add_special_tokens=False).input_ids
        m_oracle = _forward_logit_margin(model, layers, oracle_ids, pos_id, neg_id)
        oracle_margins.append(m_oracle)

        for k in k_values:
            ph_prompt = prefix_ids + [ph_id] * k + suffix_ids
            base_margins[k].append(_forward_logit_margin(model, layers, ph_prompt, pos_id, neg_id))
            item_states[k].append(_extract_layer_k_states(model, tok, layers, desc, sweep_layers, k))

    oracle_acc = sum(int(m > 0.0) for m in oracle_margins) / len(TEST1_ITEMS)
    oracle_mean_m = sum(oracle_margins) / len(oracle_margins)
    print(f"  Oracle baseline: mean_margin={oracle_mean_m:+.3f}, acc={oracle_acc:.3f}")

    test1_grid = {}
    best_layer = 2
    best_recovery = -1e9

    for k in k_values:
        test1_grid[f"K={k}"] = {}
        ph_prompt = prefix_ids + [ph_id] * k + suffix_ids
        span_start = len(prefix_ids)
        for li in sweep_layers:
            m_patches, m_placebos = [], []
            hits, pl_hits = 0, 0
            for idx, (_desc, pos_txt, neg_txt) in enumerate(TEST1_ITEMS):
                pos_id = _first_token_id(tok, pos_txt)
                neg_id = _first_token_id(tok, neg_txt)
                vecs = item_states[k][idx][li]
                pl_vecs = _matched_norm_placebo(vecs, seed=2000 + li * 100 + idx)

                mp = _forward_logit_margin(
                    model, layers, ph_prompt, pos_id, neg_id,
                    patch_layer=li, patch_spans=[(span_start, vecs)],
                )
                mpl = _forward_logit_margin(
                    model, layers, ph_prompt, pos_id, neg_id,
                    patch_layer=li, patch_spans=[(span_start, pl_vecs)],
                )
                m_patches.append(mp)
                m_placebos.append(mpl)
                hits += int(mp > 0.0)
                pl_hits += int(mpl > 0.0)

            # Aggregate ratio of mean gain (stable, avoids per-item small-denom blowup)
            mean_base = sum(base_margins[k]) / len(TEST1_ITEMS)
            mean_mp = sum(m_patches) / len(TEST1_ITEMS)
            mean_mpl = sum(m_placebos) / len(TEST1_ITEMS)
            denom = max(oracle_mean_m - mean_base, 1e-6)
            rec = (mean_mp - mean_base) / denom
            pl_rec = (mean_mpl - mean_base) / denom
            acc = hits / len(TEST1_ITEMS)
            pl_acc = pl_hits / len(TEST1_ITEMS)
            test1_grid[f"K={k}"][f"L{li}"] = {
                "margin_recovery": round(rec, 4),
                "placebo_margin_recovery": round(pl_rec, 4),
                "mean_margin": round(mean_mp, 4),
                "placebo_mean_margin": round(mean_mpl, 4),
                "accuracy": round(acc, 4),
                "placebo_accuracy": round(pl_acc, 4),
            }
            print(f"  K={k} L{li:2d}: recovery={rec:+.3f} (pl={pl_rec:+.3f}) | margin={mean_mp:+.3f} (pl={mean_mpl:+.3f}) | acc={acc:.2f} (pl={pl_acc:.2f})")
            if k == 4 and rec > best_recovery:
                best_recovery = rec
                best_layer = li

    print(f"  Selected best pre-core layer for K=4: L{best_layer} (recovery={best_recovery:+.3f})")

    # =========================================================================
    # TEST 2: Held-Out Zero-Shot Temporal Order via ONE Frozen Ridge Bridge (N=160)
    # =========================================================================
    print(f"\n=== TEST 2: Held-Out Compositional Order at L{best_layer} (K=4, N=160 Ridge) ===")
    k_bridge = 4

    def _frozen_phrase_embedding(phrase: str) -> torch.Tensor:
        ids = torch.tensor(tok(phrase, add_special_tokens=False).input_ids, dtype=torch.long)
        with torch.no_grad():
            return embed_tokens(ids).float().mean(dim=0)

    X_tr = torch.stack([_frozen_phrase_embedding(p) for p in BRIDGE_TRAIN_PHRASES], dim=0)  # [160, 1024]
    Y_tr = torch.stack([
        _extract_layer_k_states(model, tok, layers, p, [best_layer], k_bridge)[best_layer].reshape(-1).float()
        for p in BRIDGE_TRAIN_PHRASES
    ], dim=0)  # [160, 4096]

    bridge = compute_geometric_bridge(
        X_tr, Y_tr, method="ridge", reg_lambda=0.1, holdout_frac=0.0, placebo_seed=42
    )
    T = bridge["T"]
    T_pl = bridge["T_placebo"]
    mu_s = X_tr.mean(dim=0, keepdim=True)
    mu_t = Y_tr.mean(dim=0, keepdim=True)
    d_model = X_tr.shape[1]

    def _project_k_states(emb: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
        centered = emb.unsqueeze(0) - mu_s
        pred = centered @ mat.t() + mu_t
        return pred.reshape(k_bridge, d_model)

    # Check held-out cosine of predicted L* states vs true L* states
    ho_embs = {i: _frozen_phrase_embedding(HELDOUT_CONCEPTS[i][0]) for i in range(len(HELDOUT_CONCEPTS))}
    ho_direct = {
        i: _extract_layer_k_states(model, tok, layers, HELDOUT_CONCEPTS[i][0], [best_layer], k_bridge)[best_layer]
        for i in range(len(HELDOUT_CONCEPTS))
    }
    ho_cos = float(torch.stack([
        torch.cosine_similarity(_project_k_states(ho_embs[i], T).reshape(1, -1), ho_direct[i].reshape(1, -1).float())
        for i in range(len(HELDOUT_CONCEPTS))
    ]).mean().item())
    ho_pl_cos = float(torch.stack([
        torch.cosine_similarity(_project_k_states(ho_embs[i], T_pl).reshape(1, -1), ho_direct[i].reshape(1, -1).float())
        for i in range(len(HELDOUT_CONCEPTS))
    ]).mean().item())
    print(f"  Held-out state cosine: Ridge={ho_cos:+.4f} vs Placebo={ho_pl_cos:+.4f}")

    pairs = [(i, (i + 1) % len(HELDOUT_CONCEPTS)) for i in range(len(HELDOUT_CONCEPTS))]
    pairs += [(0, 4), (1, 5), (2, 6), (3, 7)]  # 12 pairs -> 24 ordered trials

    p1_ids = tok(TEST2_FEWSHOT, add_special_tokens=False).input_ids
    p2_ids = tok("\nSecond:", add_special_tokens=False).input_ids

    stats = {
        "oracle_text": {"hits": 0, "margins": []},
        "direct_state_patch": {"hits": 0, "margins": []},
        "ridge_bridge_split": {"hits": 0, "margins": []},
        "ridge_bridge_pooled": {"hits": 0, "margins": []},
        "placebo_bridge": {"hits": 0, "margins": []},
    }

    total_trials = 0
    for i, j in pairs:
        for first_idx, second_idx in [(i, j), (j, i)]:
            total_trials += 1
            desc_1, lbl_1 = HELDOUT_CONCEPTS[first_idx]
            desc_2, lbl_2 = HELDOUT_CONCEPTS[second_idx]
            opt_a, opt_b = HELDOUT_CONCEPTS[i][1], HELDOUT_CONCEPTS[j][1]
            q_ids = tok(f"\nWhich was first ({opt_a} or {opt_b})?", add_special_tokens=False).input_ids

            pos_id = _first_token_id(tok, f" {lbl_1}")
            neg_id = _first_token_id(tok, f" {lbl_2}")

            oracle_prompt = tok(
                f"{TEST2_FEWSHOT} {desc_1}\nSecond: {desc_2}\nWhich was first ({opt_a} or {opt_b})?",
                add_special_tokens=False,
            ).input_ids
            m_or = _forward_logit_margin(model, layers, oracle_prompt, pos_id, neg_id)
            stats["oracle_text"]["hits"] += int(m_or > 0.0)
            stats["oracle_text"]["margins"].append(m_or)

            ph_prompt = p1_ids + [ph_id] * k_bridge + p2_ids + [ph_id] * k_bridge + q_ids
            s1 = len(p1_ids)
            s2 = len(p1_ids) + k_bridge + len(p2_ids)

            m_dir = _forward_logit_margin(
                model, layers, ph_prompt, pos_id, neg_id,
                patch_layer=best_layer, patch_spans=[(s1, ho_direct[first_idx]), (s2, ho_direct[second_idx])],
            )
            stats["direct_state_patch"]["hits"] += int(m_dir > 0.0)
            stats["direct_state_patch"]["margins"].append(m_dir)

            v1 = _project_k_states(ho_embs[first_idx], T)
            v2 = _project_k_states(ho_embs[second_idx], T)
            m_br = _forward_logit_margin(
                model, layers, ph_prompt, pos_id, neg_id,
                patch_layer=best_layer, patch_spans=[(s1, v1), (s2, v2)],
            )
            stats["ridge_bridge_split"]["hits"] += int(m_br > 0.0)
            stats["ridge_bridge_split"]["margins"].append(m_br)

            v_pool = _project_k_states(0.5 * (ho_embs[first_idx] + ho_embs[second_idx]), T)
            m_pool = _forward_logit_margin(
                model, layers, ph_prompt, pos_id, neg_id,
                patch_layer=best_layer, patch_spans=[(s1, v_pool), (s2, v_pool)],
            )
            stats["ridge_bridge_pooled"]["hits"] += int(m_pool > 0.0)
            stats["ridge_bridge_pooled"]["margins"].append(m_pool)

            vp1 = _project_k_states(ho_embs[first_idx], T_pl)
            vp2 = _project_k_states(ho_embs[second_idx], T_pl)
            m_pl = _forward_logit_margin(
                model, layers, ph_prompt, pos_id, neg_id,
                patch_layer=best_layer, patch_spans=[(s1, vp1), (s2, vp2)],
            )
            stats["placebo_bridge"]["hits"] += int(m_pl > 0.0)
            stats["placebo_bridge"]["margins"].append(m_pl)

    test2_summary = {}
    for k_name, d_stat in stats.items():
        acc = d_stat["hits"] / total_trials
        mean_m = sum(d_stat["margins"]) / total_trials
        test2_summary[k_name] = {
            "accuracy": round(acc, 4),
            "hits": d_stat["hits"],
            "total": total_trials,
            "mean_logit_margin": round(mean_m, 4),
        }
        print(f"  {k_name:22s}: acc={acc:.3f} ({d_stat['hits']}/{total_trials}) | mean_margin={mean_m:+.3f}")

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "experiment": "prh_pre_core_state_bridge_qwen35_08b_v2",
        "model": str(HF_DIR),
        "elapsed_seconds": elapsed,
        "test1_depth_x_k": {
            "n_items": len(TEST1_ITEMS),
            "oracle_accuracy": round(oracle_acc, 4),
            "oracle_mean_margin": round(oracle_mean_m, 4),
            "best_layer_k4": best_layer,
            "grid": test1_grid,
        },
        "test2_heldout_order": {
            "layer": best_layer,
            "k": k_bridge,
            "n_train_phrases": len(BRIDGE_TRAIN_PHRASES),
            "n_heldout_concepts": len(HELDOUT_CONCEPTS),
            "n_order_trials": total_trials,
            "heldout_state_cosine_ridge": round(ho_cos, 4),
            "heldout_state_cosine_placebo": round(ho_pl_cos, 4),
            "bridge_frobenius_norm": round(bridge["matrix_frobenius_norm"], 4),
            "placebo_frobenius_norm": round(bridge["placebo_frobenius_norm"], 4),
            "results": test2_summary,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved verified v2 report to {OUT_JSON} ({elapsed}s)")


if __name__ == "__main__":
    main()
