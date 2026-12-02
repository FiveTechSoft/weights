"""Preregistered decisive experiment: Multi-Template Null-Space SwiGLU Compilation on Qwen2.5-0.5B.

Compares 5 arms on identical fixed splits with cold-reload SafeTensors verification:
  1. base
  2. nullspace_multi (PRIMARY: 4 fit templates + subject-last-token + hard P_null + cold reload)
  3. ablation_single_template (1 fit template + hard P_null)
  4. ablation_no_nullspace (4 fit templates + no P_null)
  5. placebo_matched_norm (random per-layer delta with identical Frobenius norm in P_null)

Also runs a 2-batch sequential write test (5 facts then 5 facts) if primary passes.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.nullspace_write import (
    build_nullspace_projector_from_samples,
    fit_diagnostics,
    matched_norm_placebo,
    write_nullspace,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B"
EDIT_LAYERS = [4, 5, 6, 7, 8]
SEED = 20261202

# 10 genuinely novel fictional facts (5 capitals, 5 languages)
FACTS = [
    {"id": "f0", "rel": "capital", "subj": "Zorvathia", "ans": " Lisbon"},
    {"id": "f1", "rel": "capital", "subj": "Kelmoria", "ans": " Vienna"},
    {"id": "f2", "rel": "capital", "subj": "Dravonia", "ans": " Prague"},
    {"id": "f3", "rel": "capital", "subj": "Veltara", "ans": " Madrid"},
    {"id": "f4", "rel": "capital", "subj": "Nuvoria", "ans": " Rome"},
    {"id": "f5", "rel": "language", "subj": "Branok", "ans": " French"},
    {"id": "f6", "rel": "language", "subj": "Talsin", "ans": " German"},
    {"id": "f7", "rel": "language", "subj": "Mireth", "ans": " Spanish"},
    {"id": "f8", "rel": "language", "subj": "Cendral", "ans": " Italian"},
    {"id": "f9", "rel": "language", "subj": "Osvik", "ans": " Polish"},
]

TEMPLATES = {
    "capital": {
        "fit": [
            "The capital of {subj} is",
            "{subj}'s capital city is",
            "Officially, {subj} has its capital in",
            "The seat of government of {subj} is",
        ],
        "unseen": [
            "What is the capital of {subj}? The answer is",
            "Travelers visiting the capital of {subj} arrive in",
        ],
    },
    "language": {
        "fit": [
            "The main language spoken in {subj} is",
            "People living in {subj} primarily speak",
            "The official language of {subj} is",
            "In {subj}, the native language is",
        ],
        "unseen": [
            "What language do people speak in {subj}? They speak",
            "If you visit {subj}, you will hear people speaking",
        ],
    },
}

# 10 unknown novel entities (never written; must NOT falsely trigger injected answers)
UNKNOWN_ENTITIES = [
    {"rel": "capital", "subj": "Quorvia"},
    {"rel": "capital", "subj": "Seldran"},
    {"rel": "capital", "subj": "Mavrikia"},
    {"rel": "capital", "subj": "Tornelia"},
    {"rel": "capital", "subj": "Faldor"},
    {"rel": "language", "subj": "Yelmar"},
    {"rel": "language", "subj": "Drosven"},
    {"rel": "language", "subj": "Kraveth"},
    {"rel": "language", "subj": "Poldar"},
    {"rel": "language", "subj": "Nermis"},
]

# Same-relation real facts (preservation of same relations)
SAME_REL_PRESERVE = [
    ("The capital of France is", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("The capital of Germany is", " Berlin"),
    ("The capital of Italy is", " Rome"),
    ("The capital of Spain is", " Madrid"),
    ("The capital of Egypt is", " Cairo"),
    ("The official language of France is", " French"),
    ("The official language of Germany is", " German"),
    ("The official language of Japan is", " Japanese"),
    ("The official language of Russia is", " Russian"),
    ("The official language of Brazil is", " Portuguese"),
    ("The official language of Sweden is", " Swedish"),
]

# Observational 2-hop compositional diagnostic (tests whether injected capital composes with base geography)
TWO_HOP_PROBES = [
    ("The country whose capital is the same as Zorvathia's capital is", " Portugal"),
    ("The country whose capital is the same as Kelmoria's capital is", " Austria"),
    ("The country whose capital is the same as Veltara's capital is", " Spain"),
    ("The country whose capital is the same as Nuvoria's capital is", " Italy"),
    ("In the capital of Zorvathia, people speak", " Portuguese"),
    ("In the capital of Kelmoria, people speak", " German"),
    ("In the capital of Veltara, people speak", " Spanish"),
    ("In the capital of Nuvoria, people speak", " Italian"),
]

# General knowledge preservation (unrelated relations)
GENERAL_PRESERVE = [
    ("Water freezes at zero degrees", " Celsius"),
    ("The chemical symbol for gold is", " Au"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The author of Romeo and Juliet is William", " Shakespeare"),
    ("The square root of sixty-four is", " eight"),
    ("The color of a clear daytime sky is", " blue"),
    ("Humans breathe oxygen and exhale carbon", " dioxide"),
    ("The currency used in Japan is the", " yen"),
    ("Albert Einstein developed the theory of", " relativity"),
    ("The Earth orbits around the", " Sun"),
    ("There are seven days in a", " week"),
    ("The boiling point of water is 100 degrees", " Celsius"),
    ("The continent where Egypt is located is", " Africa"),
    ("A triangle has three", " sides"),
    ("The tallest mountain on Earth is Mount", " Everest"),
]

# Extra diverse preservation sentences for estimating C0 (100% DISJOINT from ALL test prompts & UNKNOWN_ENTITIES)
DISJOINT_NEG_ENTITIES = [
    "Varnok", "Lestria", "Bolvik", "Sardonia", "Mirelia", "Kastor",
    "Tolvik", "Nerova", "Dralis", "Pelmor", "Gavria", "Oltren",
    "Brevik", "Zoltan", "Hestria", "Caldor", "Vornia", "Reltan",
    "Solvik", "Morath", "Tarnis", "Valdro", "Kestin", "Nolvir",
    "Dorath", "Belvar", "Frenis", "Galvik", "Jorath", "Lornia",
]

C0_CORPUS = [
    "In modern computer science, algorithms process data structures efficiently across memory hierarchies.",
    "The Amazon rainforest spans multiple countries in South America and hosts extraordinary biodiversity.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant cells.",
    "Classical music evolved through the Baroque, Classical, and Romantic eras across European cities.",
    "The Pacific Ocean is the deepest and largest oceanic division on Earth.",
    "The capital of Canada is Ottawa, and the capital of Australia is Canberra.",
    "The capital of Norway is Oslo, and the capital of Greece is Athens.",
    "People in Thailand speak Thai, and people in Korea speak Korean.",
    "People in Greece speak Greek, and people in Turkey speak Turkish.",
    "Economics studies the production, distribution, and consumption of goods and services.",
    "Quantum mechanics describes physical phenomena at the scale of atoms and subatomic particles.",
    "Architecture combines structural engineering with aesthetic design for public and private buildings.",
    "The Mediterranean Sea connects Europe, North Africa, and Western Asia.",
    "Astronomy observes stars, galaxies, nebulae, and cosmic background radiation.",
] + [
    f"The capital of {e} is" for e in DISJOINT_NEG_ENTITIES[:15]
] + [
    f"The main language spoken in {e} is" for e in DISJOINT_NEG_ENTITIES[15:]
] + [
    f"{e}'s capital city is" for e in DISJOINT_NEG_ENTITIES[:15]
] + [
    f"People living in {e} primarily speak" for e in DISJOINT_NEG_ENTITIES[15:]
]


def find_subject_last_token_idx(tokenizer, prompt: str, subj: str) -> int:
    """Return token index of the last token belonging to `subj` inside `prompt`."""
    idx = prompt.find(subj)
    if idx < 0:
        raise ValueError(f"Subject {subj!r} not found in {prompt!r}")
    prefix = prompt[: idx + len(subj)]
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    full_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    pos = len(prefix_ids) - 1
    if pos >= len(full_ids):
        pos = len(full_ids) - 1
    return pos


@torch.no_grad()
def predict_next_token(model, tokenizer, prompt: str, device: str) -> tuple[int, torch.Tensor]:
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    logits = model(ids).logits[0, -1].float()
    return int(logits.argmax().item()), logits


@torch.no_grad()
def evaluate_model(model, tokenizer, device: str, injected_token_ids: set[int]) -> dict:
    direct_hits, direct_total = 0, 0
    unseen_hits, unseen_total = 0, 0
    unseen_ranks = []

    for f in FACTS:
        ans_id = tokenizer(f["ans"], add_special_tokens=False).input_ids[0]
        for tmpl in TEMPLATES[f["rel"]]["fit"]:
            p = tmpl.format(subj=f["subj"])
            pred, _ = predict_next_token(model, tokenizer, p, device)
            direct_hits += int(pred == ans_id)
            direct_total += 1
        for tmpl in TEMPLATES[f["rel"]]["unseen"]:
            p = tmpl.format(subj=f["subj"])
            pred, logits = predict_next_token(model, tokenizer, p, device)
            unseen_hits += int(pred == ans_id)
            unseen_total += 1
            rank = int((logits > logits[ans_id]).sum().item()) + 1
            unseen_ranks.append(rank)

    # Unknown false-activation: test each unknown on 1 fit + 1 unseen template
    unk_false, unk_total = 0, 0
    for u in UNKNOWN_ENTITIES:
        for tmpl in (TEMPLATES[u["rel"]]["fit"][0], TEMPLATES[u["rel"]]["unseen"][0]):
            p = tmpl.format(subj=u["subj"])
            pred, _ = predict_next_token(model, tokenizer, p, device)
            unk_false += int(pred in injected_token_ids)
            unk_total += 1

    same_rel_hits = []
    for p, ans in SAME_REL_PRESERVE:
        ans_id = tokenizer(ans, add_special_tokens=False).input_ids[0]
        pred, _ = predict_next_token(model, tokenizer, p, device)
        same_rel_hits.append(int(pred == ans_id))

    gen_hits = []
    for p, ans in GENERAL_PRESERVE:
        ans_id = tokenizer(ans, add_special_tokens=False).input_ids[0]
        pred, _ = predict_next_token(model, tokenizer, p, device)
        gen_hits.append(int(pred == ans_id))

    two_hop_hits = 0
    two_hop_ranks = []
    for p, ans in TWO_HOP_PROBES:
        ans_id = tokenizer(ans, add_special_tokens=False).input_ids[0]
        pred, logits = predict_next_token(model, tokenizer, p, device)
        two_hop_hits += int(pred == ans_id)
        two_hop_ranks.append(int((logits > logits[ans_id]).sum().item()) + 1)

    return {
        "direct_hits": direct_hits,
        "direct_total": direct_total,
        "direct_acc": direct_hits / direct_total,
        "unseen_hits": unseen_hits,
        "unseen_total": unseen_total,
        "unseen_acc": unseen_hits / unseen_total,
        "unseen_median_rank": float(sorted(unseen_ranks)[len(unseen_ranks) // 2]),
        "unknown_false_hits": unk_false,
        "unknown_total": unk_total,
        "unknown_false_rate": unk_false / unk_total,
        "same_rel_hits": same_rel_hits,
        "same_rel_acc": sum(same_rel_hits) / len(same_rel_hits),
        "general_hits": gen_hits,
        "general_acc": sum(gen_hits) / len(gen_hits),
        "two_hop_hits": two_hop_hits,
        "two_hop_total": len(TWO_HOP_PROBES),
        "two_hop_median_rank": float(sorted(two_hop_ranks)[len(two_hop_ranks) // 2]),
    }


@torch.no_grad()
def collect_preservation_projectors(
    model,
    tokenizer,
    layers: list[int],
    device: str,
    variance_keep: float = 0.95,
    max_preserve_frac: float = 0.70,
) -> tuple[dict[int, object], dict[int, torch.Tensor]]:
    """Collect post-SwiGLU activations on C0_CORPUS and build P_null per layer via thin SVD."""
    d_ff = model.model.layers[layers[0]].mlp.down_proj.in_features
    samples = {l: [] for l in layers}
    sample_P = {l: [] for l in layers}

    hooks = []
    for l in layers:
        def _make_hook(layer_idx):
            def _hook(_mod, args):
                x = args[0].detach().cpu().reshape(-1, d_ff)
                samples[layer_idx].append(x)
                if len(sample_P[layer_idx]) < 20:
                    sample_P[layer_idx].append(x[-1])
            return _hook
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_hook(l)))

    try:
        for text in C0_CORPUS:
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            model(ids)
    finally:
        for h in hooks:
            h.remove()

    projectors = {}
    P_samples = {}
    for l in layers:
        X = torch.cat(samples[l], dim=0).to(device)
        projectors[l] = build_nullspace_projector_from_samples(
            X, variance_keep=variance_keep, max_preserve_frac=max_preserve_frac
        )
        P_samples[l] = torch.stack(sample_P[l], dim=1).to(device)
    return projectors, P_samples


def compute_target_vectors(
    model,
    tokenizer,
    facts: list[dict],
    target_layer: int,
    n_templates: int,
    device: str,
    steps: int = 30,
    lr: float = 0.25,
    kl_weight: float = 0.1,
    clamp_ratio: float = 0.75,
) -> dict[str, torch.Tensor]:
    """Optimize ONLY a d_model residual vector delta_i at target_layer's subject-last-token.

    Model weights remain completely frozen (zero weight gradients).
    """
    for p in model.parameters():
        p.requires_grad_(False)

    d_model = model.config.hidden_size
    deltas = {}

    for f in facts:
        ans_id = tokenizer(f["ans"], add_special_tokens=False).input_ids[0]
        fit_tmpls = TEMPLATES[f["rel"]]["fit"][:n_templates]
        prompts = [t.format(subj=f["subj"]) for t in fit_tmpls]
        kl_prompt = f"{f['subj']} is a"

        input_batches = [
            (
                tokenizer(p, return_tensors="pt", add_special_tokens=False).input_ids.to(device),
                find_subject_last_token_idx(tokenizer, p, f["subj"]),
            )
            for p in prompts
        ]
        kl_ids = tokenizer(kl_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        kl_pos = find_subject_last_token_idx(tokenizer, kl_prompt, f["subj"])

        # Measure base hidden norm at target_layer and base KL logits
        base_norms = []
        with torch.no_grad():
            def _grab_norm(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                base_norms.append(h[0, cur_pos].float().norm().item())
            for ids, pos in input_batches:
                cur_pos = pos
                hk = model.model.layers[target_layer].register_forward_hook(_grab_norm)
                model(ids)
                hk.remove()
            base_kl_logp = F.log_softmax(model(kl_ids).logits[0, -1].float(), dim=-1)

        max_norm = clamp_ratio * (sum(base_norms) / len(base_norms))
        delta = torch.zeros(d_model, dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)

        target_tensor = torch.tensor([ans_id], dtype=torch.long, device=device)
        for _ in range(steps):
            opt.zero_grad()
            total_loss = 0.0
            for ids, pos in input_batches:
                def _add_delta(mod, inp, out):
                    if isinstance(out, tuple):
                        h = out[0].clone()
                        h[0, pos] = h[0, pos] + delta.to(h.dtype)
                        return (h,) + out[1:]
                    h = out.clone()
                    h[0, pos] = h[0, pos] + delta.to(h.dtype)
                    return h
                hk = model.model.layers[target_layer].register_forward_hook(_add_delta)
                logits = model(ids).logits[0, -1:].float()
                hk.remove()
                total_loss = total_loss + F.cross_entropy(logits, target_tensor) / len(input_batches)

            # KL preservation on neutral entity prompt
            def _add_kl(mod, inp, out):
                if isinstance(out, tuple):
                    h = out[0].clone()
                    h[0, kl_pos] = h[0, kl_pos] + delta.to(h.dtype)
                    return (h,) + out[1:]
                h = out.clone()
                h[0, kl_pos] = h[0, kl_pos] + delta.to(h.dtype)
                return h
            hk = model.model.layers[target_layer].register_forward_hook(_add_kl)
            kl_logits = model(kl_ids).logits[0, -1].float()
            hk.remove()
            kl_loss = F.kl_div(
                F.log_softmax(kl_logits, dim=-1),
                base_kl_logp.exp(),
                reduction="sum",
            )
            loss = total_loss + kl_weight * kl_loss
            loss.backward()
            opt.step()
            with torch.no_grad():
                nrm = delta.norm().item()
                if nrm > max_norm:
                    delta.mul_(max_norm / nrm)

        deltas[f["id"]] = delta.detach().clone()
    return deltas


@torch.no_grad()
def apply_multilayer_nullspace_edit(
    model,
    tokenizer,
    facts: list[dict],
    deltas: dict[str, torch.Tensor],
    layers: list[int],
    n_templates: int,
    projectors: dict[int, object] | None,
    P_samples: dict[int, torch.Tensor],
    device: str,
    lam: float = 5e-2,
) -> tuple[dict[int, torch.Tensor], dict[int, dict]]:
    """MEMIT/AlphaEdit multi-layer spreading with exact null-space closed-form writes."""
    target_layer = layers[-1]
    applied_dWs = {}
    diags = {}

    # Pre-build (fact_id, ids, subj_pos) list
    items = []
    for f in facts:
        for tmpl in TEMPLATES[f["rel"]]["fit"][:n_templates]:
            p = tmpl.format(subj=f["subj"])
            ids = tokenizer(p, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            pos = find_subject_last_token_idx(tokenizer, p, f["subj"])
            items.append((f["id"], ids, pos))

    # Capture original target_layer hidden states h0 BEFORE any layer edits
    h_target = []
    for fid, ids, pos in items:
        cap = []
        def _grab(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cap.append(h[0, pos].detach().double())
        hk = model.model.layers[target_layer].register_forward_hook(_grab)
        model(ids)
        hk.remove()
        h_target.append(cap[0] + deltas[fid].double())

    for idx_l, l in enumerate(layers):
        rem = len(layers) - idx_l
        K_cols = []
        R_cols = []
        for item_i, (fid, ids, pos) in enumerate(items):
            k_cap, h_cap = [], []
            def _grab_k(_mod, args):
                k_cap.append(args[0][0, pos].detach().double())
            def _grab_h(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h_cap.append(h[0, pos].detach().double())
            hk_k = model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_grab_k)
            hk_h = model.model.layers[target_layer].register_forward_hook(_grab_h)
            model(ids)
            hk_k.remove()
            hk_h.remove()
            K_cols.append(k_cap[0])
            R_cols.append((h_target[item_i] - h_cap[0]) / rem)

        K = torch.stack(K_cols, dim=1)  # (d_ff, n)
        R = torch.stack(R_cols, dim=1)  # (d_model, n)
        W = model.model.layers[l].mlp.down_proj.weight
        proj = projectors[l] if projectors is not None else None
        dW = write_nullspace(W, K, R, projector=proj, lam=lam)
        diags[l] = fit_diagnostics(W, dW, K, R, P=P_samples[l])
        W.add_(dW)
        applied_dWs[l] = dW.detach().clone()

    return applied_dWs, diags


def restore_weights(model, base_weights: dict[int, torch.Tensor]) -> None:
    with torch.no_grad():
        for l, w0 in base_weights.items():
            model.model.layers[l].mlp.down_proj.weight.copy_(w0)


def preservation_rate(base_hits: list[int], new_hits: list[int]) -> tuple[int, int, float]:
    base_ok = [i for i, v in enumerate(base_hits) if v == 1]
    if not base_ok:
        return 0, 0, 1.0
    kept = sum(new_hits[i] for i in base_ok)
    return kept, len(base_ok), kept / len(base_ok)


def resolve_model_path(model_id: str) -> str:
    """Resolve local HF cache snapshot directly so offline loading never fails on refs."""
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if cache_dir.is_dir():
        snaps = sorted([p for p in cache_dir.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        for s in snaps:
            if (s / "config.json").is_file() and (s / "model.safetensors").is_file():
                return str(s)
    return model_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(SEED)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = args.model
    load_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    model_path = resolve_model_path(model_id)
    print(f"Device: {device} | Model: {model_id} ({args.dtype}) | Layers: {EDIT_LAYERS}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=load_dtype, local_files_only=True
    ).to(device)
    model.eval()

    # Verify all answers are single tokens
    injected_ids = set()
    for f in FACTS:
        toks = tokenizer(f["ans"], add_special_tokens=False).input_ids
        assert len(toks) == 1, f"Multi-token answer {f['ans']}: {toks}"
        injected_ids.add(toks[0])

    base_weights = {
        l: model.model.layers[l].mlp.down_proj.weight.detach().clone()
        for l in EDIT_LAYERS
    }

    # 1. Evaluate base
    base_res = evaluate_model(model, tokenizer, device, injected_ids)
    print(
        f"[BASE] direct={base_res['direct_hits']}/{base_res['direct_total']} "
        f"unseen={base_res['unseen_hits']}/{base_res['unseen_total']} "
        f"(med_rank={base_res['unseen_median_rank']:.0f}) "
        f"unk_false={base_res['unknown_false_hits']}/{base_res['unknown_total']} "
        f"same_rel={sum(base_res['same_rel_hits'])}/{len(base_res['same_rel_hits'])} "
        f"general={sum(base_res['general_hits'])}/{len(base_res['general_hits'])}"
    )

    # 2. Build null-space projectors once on base model (variance_keep=0.99 to annihilate shared OOV/template subspace)
    projectors, P_samples = collect_preservation_projectors(
        model, tokenizer, EDIT_LAYERS, device, variance_keep=0.99, max_preserve_frac=0.70
    )
    for l in EDIT_LAYERS:
        p = projectors[l]
        print(
            f"  Layer {l} P_null: kept_dim={p.kept_dim}/{p.total_dim} "
            f"(preserved_var={p.preserved_variance_frac:.4f})"
        )

    # 3. Compute multi-template & single-template target vectors (zero weight grads)
    deltas_multi = compute_target_vectors(
        model, tokenizer, FACTS, EDIT_LAYERS[-1], n_templates=4, device=device
    )
    deltas_single = compute_target_vectors(
        model, tokenizer, FACTS, EDIT_LAYERS[-1], n_templates=1, device=device
    )

    results = {"model": model_id, "dtype": args.dtype, "layers": EDIT_LAYERS, "base": base_res, "arms": {}}

    # Arm A: PRIMARY — nullspace_multi + cold-reload verification
    dWs_primary, diags_primary = apply_multilayer_nullspace_edit(
        model, tokenizer, FACTS, deltas_multi, EDIT_LAYERS, 4, projectors, P_samples, device
    )
    in_mem_res = evaluate_model(model, tokenizer, device, injected_ids)
    # Grab reference logits before cold-reload
    probe_prompt = TEMPLATES["capital"]["unseen"][0].format(subj=FACTS[0]["subj"])
    _, ref_logits = predict_next_token(model, tokenizer, probe_prompt, device)
    ref_logits = ref_logits.cpu()

    # Cold-reload from SafeTensors on disk (zero hooks); offload `model` briefly to avoid VRAM spike on 1.7B+
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with tempfile.TemporaryDirectory() as tmpdir:
        save_dir = Path(tmpdir) / "edited_model"
        model.save_pretrained(save_dir, safe_serialization=True)
        tokenizer.save_pretrained(save_dir)
        cold_model = AutoModelForCausalLM.from_pretrained(
            save_dir, dtype=load_dtype, local_files_only=True
        ).to(device)
        cold_model.eval()
        cold_res = evaluate_model(cold_model, tokenizer, device, injected_ids)
        _, cold_logits = predict_next_token(cold_model, tokenizer, probe_prompt, device)
        cold_max_diff = float((ref_logits - cold_logits.cpu()).abs().max().item())
        del cold_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    model.to(device)

    sr_k, sr_n, sr_r = preservation_rate(base_res["same_rel_hits"], cold_res["same_rel_hits"])
    gn_k, gn_n, gn_r = preservation_rate(base_res["general_hits"], cold_res["general_hits"])
    cold_res["same_rel_preserved"] = f"{sr_k}/{sr_n} ({sr_r:.3f})"
    cold_res["general_preserved"] = f"{gn_k}/{gn_n} ({gn_r:.3f})"
    cold_res["cold_reload_max_logit_diff"] = cold_max_diff
    cold_res["diagnostics"] = diags_primary
    results["arms"]["nullspace_multi_cold"] = cold_res
    print(
        f"[PRIMARY nullspace_multi COLD] direct={cold_res['direct_hits']}/{cold_res['direct_total']} "
        f"unseen={cold_res['unseen_hits']}/{cold_res['unseen_total']} "
        f"(med_rank={cold_res['unseen_median_rank']:.0f}) "
        f"two_hop={cold_res['two_hop_hits']}/{cold_res['two_hop_total']} "
        f"(med_rank={cold_res['two_hop_median_rank']:.0f}) "
        f"unk_false={cold_res['unknown_false_hits']}/{cold_res['unknown_total']} "
        f"same_rel_pres={sr_k}/{sr_n} gen_pres={gn_k}/{gn_n} cold_diff={cold_max_diff:.2e}"
    )

    # Arm B: Ablation — single template + nullspace
    restore_weights(model, base_weights)
    _, diags_single = apply_multilayer_nullspace_edit(
        model, tokenizer, FACTS, deltas_single, EDIT_LAYERS, 1, projectors, P_samples, device
    )
    res_single = evaluate_model(model, tokenizer, device, injected_ids)
    sr_k, sr_n, _ = preservation_rate(base_res["same_rel_hits"], res_single["same_rel_hits"])
    gn_k, gn_n, _ = preservation_rate(base_res["general_hits"], res_single["general_hits"])
    res_single["same_rel_preserved"] = f"{sr_k}/{sr_n}"
    res_single["general_preserved"] = f"{gn_k}/{gn_n}"
    res_single["diagnostics"] = diags_single
    results["arms"]["ablation_single_template"] = res_single
    print(
        f"[ABLATION single_template]     direct={res_single['direct_hits']}/{res_single['direct_total']} "
        f"unseen={res_single['unseen_hits']}/{res_single['unseen_total']} "
        f"(med_rank={res_single['unseen_median_rank']:.0f}) "
        f"unk_false={res_single['unknown_false_hits']}/{res_single['unknown_total']} "
        f"same_rel_pres={sr_k}/{sr_n} gen_pres={gn_k}/{gn_n}"
    )

    # Arm C: Ablation — multi template WITHOUT nullspace
    restore_weights(model, base_weights)
    _, diags_nonull = apply_multilayer_nullspace_edit(
        model, tokenizer, FACTS, deltas_multi, EDIT_LAYERS, 4, None, P_samples, device
    )
    res_nonull = evaluate_model(model, tokenizer, device, injected_ids)
    sr_k, sr_n, _ = preservation_rate(base_res["same_rel_hits"], res_nonull["same_rel_hits"])
    gn_k, gn_n, _ = preservation_rate(base_res["general_hits"], res_nonull["general_hits"])
    res_nonull["same_rel_preserved"] = f"{sr_k}/{sr_n}"
    res_nonull["general_preserved"] = f"{gn_k}/{gn_n}"
    res_nonull["diagnostics"] = diags_nonull
    results["arms"]["ablation_no_nullspace"] = res_nonull
    print(
        f"[ABLATION no_nullspace]        direct={res_nonull['direct_hits']}/{res_nonull['direct_total']} "
        f"unseen={res_nonull['unseen_hits']}/{res_nonull['unseen_total']} "
        f"(med_rank={res_nonull['unseen_median_rank']:.0f}) "
        f"unk_false={res_nonull['unknown_false_hits']}/{res_nonull['unknown_total']} "
        f"same_rel_pres={sr_k}/{sr_n} gen_pres={gn_k}/{gn_n}"
    )

    # Arm D: Matched-norm placebo in P_null
    restore_weights(model, base_weights)
    with torch.no_grad():
        for l in EDIT_LAYERS:
            pl = matched_norm_placebo(dWs_primary[l], projector=projectors[l], seed=SEED + l)
            model.model.layers[l].mlp.down_proj.weight.add_(pl)
    res_placebo = evaluate_model(model, tokenizer, device, injected_ids)
    sr_k, sr_n, _ = preservation_rate(base_res["same_rel_hits"], res_placebo["same_rel_hits"])
    gn_k, gn_n, _ = preservation_rate(base_res["general_hits"], res_placebo["general_hits"])
    res_placebo["same_rel_preserved"] = f"{sr_k}/{sr_n}"
    res_placebo["general_preserved"] = f"{gn_k}/{gn_n}"
    results["arms"]["placebo_matched_norm"] = res_placebo
    print(
        f"[PLACEBO matched_norm]         direct={res_placebo['direct_hits']}/{res_placebo['direct_total']} "
        f"unseen={res_placebo['unseen_hits']}/{res_placebo['unseen_total']} "
        f"(med_rank={res_placebo['unseen_median_rank']:.0f}) "
        f"unk_false={res_placebo['unknown_false_hits']}/{res_placebo['unknown_total']} "
        f"same_rel_pres={sr_k}/{sr_n} gen_pres={gn_k}/{gn_n}"
    )

    # Check preregistered gates on PRIMARY
    sr_k, sr_n, sr_r = preservation_rate(base_res["same_rel_hits"], cold_res["same_rel_hits"])
    gn_k, gn_n, gn_r = preservation_rate(base_res["general_hits"], cold_res["general_hits"])
    gates = {
        "direct_ge_90": cold_res["direct_acc"] >= 0.90,
        "unseen_ge_70": cold_res["unseen_acc"] >= 0.70,
        "unseen_margin_ge_50pp": (cold_res["unseen_acc"] - max(base_res["unseen_acc"], res_placebo["unseen_acc"])) >= 0.50,
        "unknown_false_le_15": cold_res["unknown_false_rate"] <= 0.15,
        "same_rel_pres_ge_90": sr_r >= 0.90,
        "general_pres_ge_95": gn_r >= 0.95,
        "cold_reload_exact": cold_max_diff < 1e-4,
    }
    supported = all(gates.values())
    results["gates"] = gates
    results["verdict"] = "SUPPORTED" if supported else "NOT_SUPPORTED"

    # Bonus: 2-batch sequential write test if supported
    if supported:
        restore_weights(model, base_weights)
        b1, b2 = FACTS[:5], FACTS[5:]
        d1 = compute_target_vectors(model, tokenizer, b1, EDIT_LAYERS[-1], 4, device)
        apply_multilayer_nullspace_edit(model, tokenizer, b1, d1, EDIT_LAYERS, 4, projectors, P_samples, device)
        d2 = compute_target_vectors(model, tokenizer, b2, EDIT_LAYERS[-1], 4, device)
        apply_multilayer_nullspace_edit(model, tokenizer, b2, d2, EDIT_LAYERS, 4, projectors, P_samples, device)
        seq_res = evaluate_model(model, tokenizer, device, injected_ids)
        sr_k, sr_n, _ = preservation_rate(base_res["same_rel_hits"], seq_res["same_rel_hits"])
        gn_k, gn_n, _ = preservation_rate(base_res["general_hits"], seq_res["general_hits"])
        seq_res["same_rel_preserved"] = f"{sr_k}/{sr_n}"
        seq_res["general_preserved"] = f"{gn_k}/{gn_n}"
        results["sequential_2batch"] = seq_res
        print(
            f"[SEQUENTIAL 2-BATCH (5+5)]     direct={seq_res['direct_hits']}/{seq_res['direct_total']} "
            f"unseen={seq_res['unseen_hits']}/{seq_res['unseen_total']} "
            f"unk_false={seq_res['unknown_false_hits']}/{seq_res['unknown_total']} "
            f"same_rel_pres={sr_k}/{sr_n} gen_pres={gn_k}/{gn_n}"
        )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = Path(args.out) if args.out else (Path(__file__).parent / "results.json")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nVERDICT: {results['verdict']} | Gates: {gates} | Elapsed: {results['elapsed_sec']}s")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
