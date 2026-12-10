"""Falsifiable Replication of 'Plato's Key' (Cross-Family Latent Key Swapping):
Donor:     Qwen3.5-0.8B (Hybrid GatedDeltaNet + Attention, 24 layers, d=1024)
Recipient: TinyLlama-1.1B-Chat-v1.0 (Dense Llama, 22 layers, d=2048)

Protocol:
1. 64 one-hop factual entities (44 train landmarks + 20 strictly held-out test facts).
2. Extract mid-layer subject-token hidden states at ~33% depth in BOTH models
   (Qwen3.5 L8, TinyLlama L7) on the neutral subject prompt "Subject: {subj}".
3. Fit TWO closed-form bridges (zero backprop) on the 44 train landmarks:
   - Plato's Key: semi-orthogonal Procrustes R + global scalar scale s (s * R)
   - Ridge: closed-form regularized affine map
   Both paired with an exact same-Frobenius-norm random placebo T_placebo.
4. Causal injection on the 20 held-out facts with NO subject text in TinyLlama's prompt
   (e.g., "The capital of _ is"): patch the single placeholder token '_' at TinyLlama L7 with:
   - native_key           (TinyLlama's own L7 key -> recipient upper bound)
   - platos_key_procrustes (Qwen3.5 L8 key rotated + scaled into TinyLlama L7)
   - platos_key_ridge      (Qwen3.5 L8 key mapped via Ridge into TinyLlama L7)
   - placebo_same_norm     (same-Frobenius-norm random matrix control)
5. Dark Memory probe: on facts TinyLlama base misses natively, test whether Qwen3.5's
   rotated key unlocks them inside frozen TinyLlama.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.state_bridge import fit_state_bridge, get_decoder_layers  # noqa: E402

QWEN_DIR = ROOT / "hf_cache" / "qwen35-08b-hf"
TINY_DIR = ROOT / "models" / "tinyllama"
OUT_JSON = ROOT / "lab" / "probes" / "prh_state_bridge" / "results_platos_key_qwen_to_tinyllama.json"

# 64 one-hop facts: (subject, prompt_template_with_{s}, correct_ans, distractor_ans)
# First 44 = landmark fit split; Last 20 = strictly held-out causal test split
ALL_FACTS: List[Tuple[str, str, str, str]] = [
    # --- 44 TRAIN LANDMARKS (capitals, elements, languages/currencies) ---
    ("France", "The capital of {s} is", "Paris", "Berlin"),
    ("Germany", "The capital of {s} is", "Berlin", "Paris"),
    ("Italy", "The capital of {s} is", "Rome", "Madrid"),
    ("Spain", "The capital of {s} is", "Madrid", "Rome"),
    ("Japan", "The capital of {s} is", "Tokyo", "Seoul"),
    ("China", "The capital of {s} is", "Beijing", "Tokyo"),
    ("Russia", "The capital of {s} is", "Moscow", "Warsaw"),
    ("Egypt", "The capital of {s} is", "Cairo", "Athens"),
    ("Greece", "The capital of {s} is", "Athens", "Cairo"),
    ("India", "The capital of {s} is", "New", "Tokyo"),
    ("Mexico", "The capital of {s} is", "Mexico", "Lima"),
    ("Peru", "The capital of {s} is", "Lima", "Rome"),
    ("Poland", "The capital of {s} is", "Warsaw", "Prague"),
    ("Norway", "The capital of {s} is", "Oslo", "Stockholm"),
    ("Sweden", "The capital of {s} is", "Stockholm", "Oslo"),
    ("Finland", "The capital of {s} is", "Helsinki", "Oslo"),
    ("Denmark", "The capital of {s} is", "Copenhagen", "Helsinki"),
    ("Austria", "The capital of {s} is", "Vienna", "Prague"),
    ("Hungary", "The capital of {s} is", "Budapest", "Vienna"),
    ("Portugal", "The capital of {s} is", "Lisbon", "Madrid"),
    ("Ireland", "The capital of {s} is", "Dublin", "London"),
    ("England", "The capital of {s} is", "London", "Dublin"),
    ("Belgium", "The capital of {s} is", "Brussels", "Amsterdam"),
    ("Netherlands", "The capital of {s} is", "Amsterdam", "Brussels"),
    ("Argentina", "The capital of {s} is", "Buenos", "Lima"),
    ("Thailand", "The capital of {s} is", "Bangkok", "Hanoi"),
    ("Vietnam", "The capital of {s} is", "Hanoi", "Bangkok"),
    ("Kenya", "The capital of {s} is", "Nairobi", "Cairo"),
    ("Hydrogen", "The chemical symbol for {s} is", "H", "O"),
    ("Oxygen", "The chemical symbol for {s} is", "O", "H"),
    ("Carbon", "The chemical symbol for {s} is", "C", "N"),
    ("Nitrogen", "The chemical symbol for {s} is", "N", "C"),
    ("Helium", "The chemical symbol for {s} is", "He", "Li"),
    ("Lithium", "The chemical symbol for {s} is", "Li", "He"),
    ("Neon", "The chemical symbol for {s} is", "Ne", "Ar"),
    ("Argon", "The chemical symbol for {s} is", "Ar", "Ne"),
    ("Calcium", "The chemical symbol for {s} is", "Ca", "Mg"),
    ("Magnesium", "The chemical symbol for {s} is", "Mg", "Ca"),
    ("Copper", "The chemical symbol for {s} is", "Cu", "Zn"),
    ("Zinc", "The chemical symbol for {s} is", "Zn", "Cu"),
    ("Chlorine", "The chemical symbol for {s} is", "Cl", "Br"),
    ("Sulfur", "The chemical symbol for {s} is", "S", "P"),
    ("Silicon", "The chemical symbol for {s} is", "Si", "Al"),
    ("Aluminum", "The chemical symbol for {s} is", "Al", "Si"),
    # --- 20 STRICTLY HELD-OUT TEST FACTS ---
    ("Australia", "The capital of {s} is", "Canberra", "Sydney"),
    ("Canada", "The capital of {s} is", "Ottawa", "Toronto"),
    ("Brazil", "The capital of {s} is", "Brasilia", "Rio"),
    ("Switzerland", "The capital of {s} is", "Bern", "Zurich"),
    ("Turkey", "The capital of {s} is", "Ankara", "Istanbul"),
    ("Scotland", "The capital of {s} is", "Edinburgh", "Glasgow"),
    ("Ukraine", "The capital of {s} is", "Kyiv", "Moscow"),
    ("Romania", "The capital of {s} is", "Bucharest", "Budapest"),
    ("Bulgaria", "The capital of {s} is", "Sofia", "Athens"),
    ("Croatia", "The capital of {s} is", "Zagreb", "Vienna"),
    ("Morocco", "The capital of {s} is", "Rabat", "Cairo"),
    ("Colombia", "The capital of {s} is", "Bogota", "Lima"),
    ("Gold", "The chemical symbol for {s} is", "Au", "Ag"),
    ("Silver", "The chemical symbol for {s} is", "Ag", "Au"),
    ("Iron", "The chemical symbol for {s} is", "Fe", "Ir"),
    ("Sodium", "The chemical symbol for {s} is", "Na", "So"),
    ("Potassium", "The chemical symbol for {s} is", "K", "P"),
    ("Lead", "The chemical symbol for {s} is", "Pb", "Le"),
    ("Mercury", "The chemical symbol for {s} is", "Hg", "Me"),
    ("Tungsten", "The chemical symbol for {s} is", "W", "T"),
]

TRAIN_FACTS = ALL_FACTS[:44]
TEST_FACTS = ALL_FACTS[44:]


def _load_model(path: Path):
    tok = AutoTokenizer.from_pretrained(str(path))
    try:
        model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.float32)
    except Exception:
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(path), dtype=torch.float32)
    model.eval()
    return model, tok


def _extract_last_token_state(model, tok, layers, text: str, layer_idx: int) -> torch.Tensor:
    ids = tok(text, add_special_tokens=False).input_ids
    inp = torch.tensor([ids], dtype=torch.long)
    captured: Dict[str, torch.Tensor] = {}

    def _hk(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h[0, -1, :].detach().clone().float()

    h = layers[layer_idx].register_forward_hook(_hk)
    try:
        with torch.no_grad():
            model(input_ids=inp, use_cache=False)
    finally:
        h.remove()
    return captured["h"]


def _eval_tinyllama_with_key_patch(
    model,
    tok,
    layers,
    template: str,
    pos_ans: str,
    neg_ans: str,
    *,
    layer_idx: int,
    key_vec: torch.Tensor | None = None,
    subject_text: str = "_",
) -> Tuple[float, bool, str]:
    """Evaluate TinyLlama on template.format(s=subject_text); if key_vec is given, patch the
    placeholder token '_' at layer_idx."""
    pos_id = tok(pos_ans.strip(), add_special_tokens=False).input_ids[0]
    neg_id = tok(neg_ans.strip(), add_special_tokens=False).input_ids[0]

    pre_str, post_str = template.split("{s}")
    pre_ids = tok(pre_str.rstrip(), add_special_tokens=False).input_ids
    subj_ids = tok(subject_text, add_special_tokens=False).input_ids
    post_ids = tok(post_str, add_special_tokens=False).input_ids
    prompt_ids = pre_ids + subj_ids + post_ids
    patch_pos = len(pre_ids) + len(subj_ids) - 1  # last token of subject/placeholder

    hook = None
    if key_vec is not None:
        def _hk(_mod, _inp, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                h[0, patch_pos, :] = key_vec.to(device=h.device, dtype=h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            h[0, patch_pos, :] = key_vec.to(device=h.device, dtype=h.dtype)
            return h
        hook = layers[layer_idx].register_forward_hook(_hk)

    try:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([prompt_ids], dtype=torch.long), use_cache=False).logits[0, -1, :]
        margin = float((logits[pos_id] - logits[neg_id]).item())
        top1_id = int(torch.argmax(logits).item())
        top1_tok = tok.decode([top1_id]).strip()
        top1_hit = (top1_id == pos_id)
        return margin, top1_hit, top1_tok
    finally:
        if hook is not None:
            hook.remove()


def main():
    t0 = time.perf_counter()
    q_layer, t_layer = 8, 7  # ~33% depth in Qwen3.5-0.8B (24L) and TinyLlama-1.1B (22L)

    # 1. Extract Donor (Qwen3.5-0.8B) mid-layer subject keys for all 64 facts, then free Qwen from RAM
    print(f"Loading Donor Qwen3.5-0.8B from {QWEN_DIR} (extracting L{q_layer} subject keys)...")
    q_model, q_tok = _load_model(QWEN_DIR)
    q_layers = get_decoder_layers(q_model)

    q_train_keys = torch.stack([
        _extract_last_token_state(q_model, q_tok, q_layers, f"Subject: {s}", q_layer)
        for s, _, _, _ in TRAIN_FACTS
    ], dim=0)
    q_test_keys = torch.stack([
        _extract_last_token_state(q_model, q_tok, q_layers, f"Subject: {s}", q_layer)
        for s, _, _, _ in TEST_FACTS
    ], dim=0)
    # Also check Qwen's native binary accuracy on the 20 test facts
    q_test_hits = 0
    for s, tmpl, pos_a, neg_a in TEST_FACTS:
        p_id = q_tok(" " + pos_a, add_special_tokens=False).input_ids[0]
        n_id = q_tok(" " + neg_a, add_special_tokens=False).input_ids[0]
        ids = q_tok(tmpl.format(s=s), add_special_tokens=False).input_ids
        with torch.no_grad():
            lg = q_model(input_ids=torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0, -1, :]
        q_test_hits += int((lg[p_id] - lg[n_id]).item() > 0.0)
    print(f"Donor Qwen3.5-0.8B: extracted {q_train_keys.shape[0]}+{q_test_keys.shape[0]} keys ({q_train_keys.shape[1]}d) | test binary acc={q_test_hits}/20")
    del q_model, q_layers

    # 2. Load Recipient (TinyLlama-1.1B) and extract matching L7 subject keys
    print(f"Loading Recipient TinyLlama-1.1B from {TINY_DIR} (extracting L{t_layer} subject keys)...")
    t_model, t_tok = _load_model(TINY_DIR)
    t_layers = get_decoder_layers(t_model)

    t_train_keys = torch.stack([
        _extract_last_token_state(t_model, t_tok, t_layers, f"Subject: {s}", t_layer)
        for s, _, _, _ in TRAIN_FACTS
    ], dim=0)
    t_test_keys = torch.stack([
        _extract_last_token_state(t_model, t_tok, t_layers, f"Subject: {s}", t_layer)
        for s, _, _, _ in TEST_FACTS
    ], dim=0)
    print(f"Recipient TinyLlama-1.1B: extracted {t_train_keys.shape[0]}+{t_test_keys.shape[0]} keys ({t_train_keys.shape[1]}d)")

    # 3. Fit Plato's Key (orthogonal Procrustes + global scale s) AND Ridge + matched-norm placebo
    mu_q = q_train_keys.mean(dim=0, keepdim=True)
    mu_t = t_train_keys.mean(dim=0, keepdim=True)
    qc = q_train_keys - mu_q
    tc = t_train_keys - mu_t
    global_scale = float((tc.norm() / qc.norm().clamp_min(1e-12)).item())

    br_proc = fit_state_bridge(q_train_keys, t_train_keys, method="procrustes", holdout_frac=0.0, placebo_seed=42)
    br_ridge = fit_state_bridge(q_train_keys, t_train_keys, method="ridge", reg_lambda=1.0, holdout_frac=0.0, placebo_seed=42)

    R_proc = br_proc["T"] * global_scale
    R_proc_pl = br_proc["T_placebo"] * global_scale
    W_ridge = br_ridge["T"]
    W_ridge_pl = br_ridge["T_placebo"]

    def _map(x: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        return ((x.unsqueeze(0) - mu_q) @ M.t() + mu_t).squeeze(0)

    # Geometric held-out cosine on the 20 unseen test subjects
    pred_proc = torch.stack([_map(q_test_keys[i], R_proc) for i in range(len(TEST_FACTS))])
    pred_ridge = torch.stack([_map(q_test_keys[i], W_ridge) for i in range(len(TEST_FACTS))])
    pred_pl = torch.stack([_map(q_test_keys[i], R_proc_pl) for i in range(len(TEST_FACTS))])

    cos_proc = float(torch.cosine_similarity(pred_proc - mu_t, t_test_keys - mu_t, dim=1).mean().item())
    cos_ridge = float(torch.cosine_similarity(pred_ridge - mu_t, t_test_keys - mu_t, dim=1).mean().item())
    cos_pl = float(torch.cosine_similarity(pred_pl - mu_t, t_test_keys - mu_t, dim=1).mean().item())
    print(f"Held-out centered key cosine (N=20): Procrustes={cos_proc:+.4f} | Ridge={cos_ridge:+.4f} | Placebo={cos_pl:+.4f}")

    # 4. Causal Injection Evaluation on the 20 strictly held-out facts (NO subject text in prompt!)
    arms = {
        "oracle_text": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "placeholder_only": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "native_key_L7": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "platos_key_procrustes": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "platos_key_ridge": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "placebo_procrustes": {"bin_hits": 0, "top1_hits": 0, "margins": []},
        "placebo_ridge": {"bin_hits": 0, "top1_hits": 0, "margins": []},
    }
    dark_memories: List[Dict[str, Any]] = []

    for idx, (subj, tmpl, pos_a, neg_a) in enumerate(TEST_FACTS):
        m_or, t1_or, tok_or = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=None, subject_text=subj)
        m_ph, t1_ph, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=None, subject_text="_")
        m_nat, t1_nat, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=t_test_keys[idx], subject_text="_")
        m_pr, t1_pr, tok_pr = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=pred_proc[idx], subject_text="_")
        m_ri, t1_ri, tok_ri = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=pred_ridge[idx], subject_text="_")
        m_plp, t1_plp, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=pred_pl[idx], subject_text="_")
        m_plr, t1_plr, _ = _eval_tinyllama_with_key_patch(t_model, t_tok, t_layers, tmpl, pos_a, neg_a, layer_idx=t_layer, key_vec=_map(q_test_keys[idx], W_ridge_pl), subject_text="_")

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

        # Dark memory check: TinyLlama native oracle failed (m_or <= 0), did Qwen's rotated key flip it positive?
        if m_or <= 0.0 and (m_pr > 0.0 or m_ri > 0.0):
            dark_memories.append({
                "subject": subj,
                "gold": pos_a,
                "oracle_margin": round(m_or, 3),
                "procrustes_margin": round(m_pr, 3),
                "ridge_margin": round(m_ri, 3),
            })

    summary = {}
    print("\n=== CAUSAL HELD-OUT TRANSFER (N=20, NO subject text in TinyLlama prompt) ===")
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

    print(f"  Dark memories unlocked (oracle<=0 -> rotated key>0): {len(dark_memories)}")
    for dm in dark_memories:
        print("   ", dm)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "experiment": "platos_key_qwen35_08b_to_tinyllama_1_1b",
        "donor": "Qwen3.5-0.8B (L8, 1024d)",
        "recipient": "TinyLlama-1.1B-Chat-v1.0 (L7, 2048d)",
        "n_train_landmarks": len(TRAIN_FACTS),
        "n_heldout_facts": len(TEST_FACTS),
        "donor_test_binary_acc": round(q_test_hits / len(TEST_FACTS), 4),
        "global_scale_s": round(global_scale, 4),
        "heldout_centered_key_cosine": {
            "procrustes": round(cos_proc, 4),
            "ridge": round(cos_ridge, 4),
            "placebo": round(cos_pl, 4),
        },
        "causal_arms": summary,
        "dark_memories_unlocked": dark_memories,
        "elapsed_seconds": elapsed,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved verified Plato's Key report to {OUT_JSON} ({elapsed}s)")


if __name__ == "__main__":
    main()
