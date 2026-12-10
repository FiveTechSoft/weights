"""Pre-Core State Patching & Closed-Form Geometric State Bridge (WSP-Lang 0.9.5).

Implements two falsifiable, zero-gradient primitives motivated by PRH / pre-core
representation alignment:

1. ``evaluate_state_depth_sweep``: measures normalized oracle text logit-margin
   recovery across decoder depths L and placeholder token counts K, always paired
   against per-token matched-L2-norm random placebo states.
2. ``fit_state_bridge`` / ``project_k_states``: wraps ``engine.wsplang.compute_geometric_bridge``
   (closed-form Ridge or Procrustes) with explicit centering ``(mu_s, mu_t)`` and a
   same-Frobenius-norm placebo matrix ``T_placebo`` to map external embeddings
   ``R^d_in -> R^(K x d_model)`` without modifying model weights.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def matched_norm_placebo(vecs: torch.Tensor, seed: int) -> torch.Tensor:
    """Return random vectors matching the exact per-row L2 norm of ``vecs``."""
    g = torch.Generator().manual_seed(int(seed))
    rand = torch.randn(vecs.shape, generator=g, dtype=vecs.dtype)
    true_norms = vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    rand_norms = rand.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return rand * (true_norms / rand_norms)


def get_decoder_layers(model: Any):
    """Locate the ordered decoder layer list across common HF / Qwen3.5 / GPT architectures."""
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "layers"):
        return model.layers
    raise RuntimeError("Could not locate decoder layers on model")


def _first_token_id(tokenizer: Any, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if not ids:
        raise ValueError(f"Empty tokenization for {text!r}")
    return int(ids[0])


def extract_layer_k_states(
    model: Any,
    tokenizer: Any,
    layers: Sequence[Any],
    phrase: str,
    layer_indices: Sequence[int],
    k: int,
    *,
    item_prefix: str = "Item:",
) -> Dict[int, torch.Tensor]:
    """Capture the last ``k`` hidden-state tokens of ``phrase`` at each layer in ``layer_indices``."""
    prefix_ids = tokenizer(item_prefix, add_special_tokens=False).input_ids
    full_ids = tokenizer(f"{item_prefix} {phrase}", add_special_tokens=False).input_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long)

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for li in layer_indices:
        def _mk(idx: int):
            def _hk(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                desc_h = h[0, len(prefix_ids):, :].detach().clone()
                if desc_h.shape[0] == 0:
                    desc_h = h[0, -1:, :].detach().clone()
                if desc_h.shape[0] >= k:
                    sel = desc_h[-k:, :]
                else:
                    pad = desc_h[:1, :].repeat(k - desc_h.shape[0], 1)
                    sel = torch.cat([pad, desc_h], dim=0)
                captured[idx] = sel
            return _hk
        hooks.append(layers[li].register_forward_hook(_mk(int(li))))

    try:
        with torch.no_grad():
            model(input_ids=input_ids)
    finally:
        for h in hooks:
            h.remove()
    return captured


def forward_logit_margin(
    model: Any,
    layers: Sequence[Any],
    prompt_ids: Sequence[int],
    pos_id: int,
    neg_id: int,
    *,
    patch_layer: Optional[int] = None,
    patch_spans: Optional[Sequence[Tuple[int, torch.Tensor]]] = None,
) -> float:
    """Compute ``logit(pos_id) - logit(neg_id)`` at the final position with optional state patching."""
    input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long)
    hook = None
    if patch_layer is not None and patch_spans:
        def _hk(_mod, _inp, out):
            if isinstance(out, tuple):
                h = out[0].clone()
                for start_idx, vecs in patch_spans:
                    k_len = vecs.shape[0]
                    h[0, start_idx:start_idx + k_len, :] = vecs.to(device=h.device, dtype=h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            for start_idx, vecs in patch_spans:
                k_len = vecs.shape[0]
                h[0, start_idx:start_idx + k_len, :] = vecs.to(device=h.device, dtype=h.dtype)
            return h
        hook = layers[int(patch_layer)].register_forward_hook(_hk)

    try:
        with torch.no_grad():
            out = model(input_ids=input_ids)
            logits = out.logits[0, -1, :] if hasattr(out, "logits") else out[0, -1, :]
        return float((logits[int(pos_id)] - logits[int(neg_id)]).item())
    finally:
        if hook is not None:
            hook.remove()


def evaluate_state_depth_sweep(
    model: Any,
    tokenizer: Any,
    items: Sequence[Tuple[str, str, str]],
    *,
    layers: Sequence[int],
    k_values: Sequence[int] = (1, 4),
    prefix: str = "Item:",
    suffix: str = "\nAnswer:",
    item_prefix: str = "Item:",
    placeholder: str = " _",
    seed: int = 2000,
) -> Dict[str, Any]:
    """Run a falsifiable Depth x K state-patching sweep against matched-norm random placebos."""
    if not items:
        raise ValueError("items must be non-empty")
    if not layers:
        raise ValueError("layers must be non-empty")
    decoder_layers = get_decoder_layers(model)
    n_layers = len(decoder_layers)
    layer_list = [int(li) for li in layers]
    for li in layer_list:
        if li < 0 or li >= n_layers:
            raise ValueError(f"layer index {li} out of range [0, {n_layers - 1}]")

    k_list = [int(k) for k in k_values]
    ph_id = _first_token_id(tokenizer, placeholder)
    prefix_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    suffix_ids = tokenizer(suffix, add_special_tokens=False).input_ids

    oracle_margins: List[float] = []
    base_margins: Dict[int, List[float]] = {k: [] for k in k_list}
    item_states: Dict[int, List[Dict[int, torch.Tensor]]] = {k: [] for k in k_list}

    for desc, pos_txt, neg_txt in items:
        pos_id = _first_token_id(tokenizer, pos_txt)
        neg_id = _first_token_id(tokenizer, neg_txt)
        oracle_ids = tokenizer(f"{prefix} {desc}{suffix}", add_special_tokens=False).input_ids
        oracle_margins.append(forward_logit_margin(model, decoder_layers, oracle_ids, pos_id, neg_id))
        for k in k_list:
            ph_prompt = prefix_ids + [ph_id] * k + suffix_ids
            base_margins[k].append(forward_logit_margin(model, decoder_layers, ph_prompt, pos_id, neg_id))
            item_states[k].append(
                extract_layer_k_states(model, tokenizer, decoder_layers, desc, layer_list, k, item_prefix=item_prefix)
            )

    oracle_acc = sum(int(m > 0.0) for m in oracle_margins) / len(items)
    oracle_mean_m = sum(oracle_margins) / len(items)

    grid: Dict[str, Dict[str, Any]] = {}
    best_layer = layer_list[0]
    best_k = k_list[-1]
    best_recovery = -1e9

    for k in k_list:
        grid[f"K={k}"] = {}
        ph_prompt = prefix_ids + [ph_id] * k + suffix_ids
        span_start = len(prefix_ids)
        mean_base = sum(base_margins[k]) / len(items)
        denom = max(oracle_mean_m - mean_base, 1e-6)
        for li in layer_list:
            m_patches, m_placebos = [], []
            hits, pl_hits = 0, 0
            for idx, (_desc, pos_txt, neg_txt) in enumerate(items):
                pos_id = _first_token_id(tokenizer, pos_txt)
                neg_id = _first_token_id(tokenizer, neg_txt)
                vecs = item_states[k][idx][li]
                pl_vecs = matched_norm_placebo(vecs, seed=int(seed) + li * 100 + idx)

                mp = forward_logit_margin(
                    model, decoder_layers, ph_prompt, pos_id, neg_id,
                    patch_layer=li, patch_spans=[(span_start, vecs)],
                )
                mpl = forward_logit_margin(
                    model, decoder_layers, ph_prompt, pos_id, neg_id,
                    patch_layer=li, patch_spans=[(span_start, pl_vecs)],
                )
                m_patches.append(mp)
                m_placebos.append(mpl)
                hits += int(mp > 0.0)
                pl_hits += int(mpl > 0.0)

            mean_mp = sum(m_patches) / len(items)
            mean_mpl = sum(m_placebos) / len(items)
            rec = (mean_mp - mean_base) / denom
            pl_rec = (mean_mpl - mean_base) / denom
            acc = hits / len(items)
            pl_acc = pl_hits / len(items)
            grid[f"K={k}"][f"L{li}"] = {
                "margin_recovery": round(rec, 4),
                "placebo_margin_recovery": round(pl_rec, 4),
                "mean_margin": round(mean_mp, 4),
                "placebo_mean_margin": round(mean_mpl, 4),
                "accuracy": round(acc, 4),
                "placebo_accuracy": round(pl_acc, 4),
            }
            if k == best_k and rec > best_recovery:
                best_recovery = rec
                best_layer = li

    return {
        "n_items": len(items),
        "oracle_accuracy": round(oracle_acc, 4),
        "oracle_mean_margin": round(oracle_mean_m, 4),
        "best_layer": best_layer,
        "best_k": best_k,
        "best_margin_recovery": round(best_recovery, 4),
        "grid": grid,
    }


def fit_state_bridge(
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    *,
    method: str = "ridge",
    reg_lambda: float = 0.1,
    holdout_frac: float = 0.2,
    placebo_seed: int = 42,
) -> Dict[str, Any]:
    """Fit a closed-form state bridge ``T: R^d_in -> R^d_out`` with centering and matched-norm placebo."""
    from engine.wsplang import compute_geometric_bridge

    Xs = X_train.float()
    Yt = Y_train.float()
    mu_s = Xs.mean(dim=0, keepdim=True)
    mu_t = Yt.mean(dim=0, keepdim=True)
    is_scaled_proc = (method == "procrustes_scaled")
    base_method = "procrustes" if is_scaled_proc else method
    bridge = compute_geometric_bridge(
        Xs, Yt,
        method=base_method,
        reg_lambda=float(reg_lambda),
        holdout_frac=float(holdout_frac),
        placebo_seed=int(placebo_seed),
    )
    if is_scaled_proc:
        scale = float(((Yt - mu_t).norm() / (Xs - mu_s).norm().clamp_min(1e-12)).item())
        bridge["T"] = bridge["T"] * scale
        bridge["T_placebo"] = bridge["T_placebo"] * scale
        bridge["global_scale"] = scale
        bridge["method"] = "procrustes_scaled"
        bridge["matrix_frobenius_norm"] = float(bridge["T"].norm().item())
        bridge["placebo_frobenius_norm"] = float(bridge["T_placebo"].norm().item())
    bridge["mu_s"] = mu_s
    bridge["mu_t"] = mu_t
    bridge["d_in"] = int(Xs.shape[1])
    bridge["d_out"] = int(Yt.shape[1])
    return bridge


def project_k_states(
    emb: torch.Tensor,
    bridge: Dict[str, Any],
    k: int,
    *,
    use_placebo: bool = False,
) -> torch.Tensor:
    """Project a single source embedding ``[d_in]`` into ``[k, d_model]`` target states."""
    mat = bridge["T_placebo"] if use_placebo else bridge["T"]
    mu_s = bridge["mu_s"]
    mu_t = bridge["mu_t"]
    d_out = int(bridge["d_out"])
    if d_out % int(k) != 0:
        raise ValueError(f"bridge output dim {d_out} is not divisible by k={k}")
    d_model = d_out // int(k)
    x = emb.float().reshape(1, -1)
    pred = (x - mu_s) @ mat.t() + mu_t
    return pred.reshape(int(k), d_model)


def fit_residual_gate(
    h_pos: torch.Tensor,
    h_neg: torch.Tensor,
    *,
    reg_lambda: float = 0.1,
    sharpness: float = 6.0,
) -> Dict[str, Any]:
    """Fit a Qwen4-style closed-form data-dependent residual gate ``g(h) = sigmoid(w @ h + b)``.

    Uses ridge linear discriminant on positive (fire) vs negative (preserve) hidden states
    so a state bridge or loop-bridge fires selectively on target states and stays near 0
    on ordinary prose. Zero gradient steps required.
    """
    xp = torch.as_tensor(h_pos, dtype=torch.float32)
    xn = torch.as_tensor(h_neg, dtype=torch.float32)
    if xp.ndim != 2 or xn.ndim != 2 or xp.shape[1] != xn.shape[1]:
        raise ValueError(f"Expected 2D tensors with matching dim, got {tuple(xp.shape)} and {tuple(xn.shape)}")
    d = xp.shape[1]
    X = torch.cat([xp, xn], dim=0)
    y = torch.cat([torch.ones(xp.shape[0]), -torch.ones(xn.shape[0])], dim=0)
    X_aug = torch.cat([X, torch.ones((X.shape[0], 1), dtype=torch.float32)], dim=1)
    reg = float(reg_lambda) * torch.eye(d + 1, dtype=torch.float32)
    reg[-1, -1] = 0.0
    theta = torch.linalg.solve(X_aug.t() @ X_aug + reg, X_aug.t() @ y)
    w = theta[:d] * float(sharpness)
    b = theta[d] * float(sharpness)
    g_pos = torch.sigmoid(xp @ w + b)
    g_neg = torch.sigmoid(xn @ w + b)
    return {
        "w": w,
        "b": b,
        "sharpness": float(sharpness),
        "reg_lambda": float(reg_lambda),
        "mean_gate_pos": round(float(g_pos.mean().item()), 4),
        "mean_gate_neg": round(float(g_neg.mean().item()), 4),
        "gate_separation": round(float((g_pos.mean() - g_neg.mean()).item()), 4),
    }


def entropy_gate(
    logits: torch.Tensor,
    *,
    threshold: float = 1.5,
    sharpness: float = 4.0,
    hard: bool = False,
) -> torch.Tensor:
    """Inkling2/Qwen4-inspired adaptive-depth gate based on next-token Shannon entropy (nats).

    Returns a gate in ``[0, 1]``: near ``0`` when the model is confident (``H < threshold``),
    near ``1`` when uncertain (``H >= threshold``) so extra recurrent depth only activates on
    hard tokens.
    """
    lg = torch.as_tensor(logits, dtype=torch.float32)
    log_p = torch.log_softmax(lg, dim=-1)
    p = log_p.exp()
    ent = -(p * log_p).sum(dim=-1)
    if hard:
        return (ent >= float(threshold)).to(dtype=torch.float32)
    return torch.sigmoid(float(sharpness) * (ent - float(threshold)))


def apply_gated_bridge(
    h_source: torch.Tensor,
    h_target_base: torch.Tensor,
    bridge: Dict[str, Any],
    *,
    alpha: float = 1.0,
    gate: Optional[Dict[str, Any]] = None,
    entropy_logits: Optional[torch.Tensor] = None,
    entropy_threshold: float = 1.5,
    entropy_hard: bool = False,
    use_placebo: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Blend a bridged state into ``h_target_base`` using a data-dependent or entropy gate.

    ``h_out = (1 - alpha * g) * h_target_base + (alpha * g) * h_proj``.
    Returns ``(h_out, effective_gate)``.
    """
    mat = bridge["T_placebo"] if use_placebo else bridge["T"]
    mu_s = bridge["mu_s"]
    mu_t = bridge["mu_t"]
    xs = h_source.float().reshape(1, -1)
    xb = h_target_base.float().reshape(1, -1)
    h_proj = (xs - mu_s) @ mat.t() + mu_t

    g_val = torch.tensor(1.0, dtype=torch.float32)
    if gate is not None:
        w = gate["w"].to(device=xb.device, dtype=torch.float32)
        b = gate["b"].to(device=xb.device, dtype=torch.float32)
        g_val = g_val * torch.sigmoid((xb @ w + b).squeeze())
    if entropy_logits is not None:
        g_val = g_val * entropy_gate(
            entropy_logits,
            threshold=entropy_threshold,
            hard=entropy_hard,
        ).squeeze()

    eff = float((float(alpha) * g_val).clamp(0.0, 1.0).item())
    if eff == 0.0:
        return h_target_base, 0.0
    out = ((1.0 - eff) * xb + eff * h_proj).reshape(h_target_base.shape).to(dtype=h_target_base.dtype)
    return out, round(eff, 6)


def _load_matrix(raw: Any, base_dir: Path) -> torch.Tensor:
    if isinstance(raw, (list, tuple)):
        return torch.tensor(raw, dtype=torch.float32)
    p = Path(str(raw))
    if not p.is_absolute():
        p = base_dir / p
    if p.suffix.lower() == ".npy":
        return torch.from_numpy(np.load(str(p))).float()
    if p.suffix.lower() == ".pt":
        obj = torch.load(str(p), map_location="cpu", weights_only=True)
        return obj.float() if isinstance(obj, torch.Tensor) else torch.tensor(obj, dtype=torch.float32)
    raise ValueError(f"unsupported matrix source: {raw!r}")


def run_state_bridge(
    *,
    spec_path: Path,
    model_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    method: str = "ridge",
    reg_lambda: float = 0.1,
    holdout_frac: float = 0.2,
    seed: int = 42,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Execute a ``step state_bridge`` specification JSON (anchors fit or depth_sweep)."""
    t0 = time.perf_counter()
    spec_p = Path(spec_path)
    if not spec_p.is_file():
        raise FileNotFoundError(f"state_bridge spec not found: {spec_p}")
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    mode = str(spec.get("mode", "anchors")).lower()
    if mode not in ("anchors", "depth_sweep"):
        raise ValueError(f"unsupported state_bridge mode {mode!r}; expected 'anchors' or 'depth_sweep'")

    report: Dict[str, Any] = {
        "protocol": "wsplang-state-bridge-v1",
        "mode": mode,
        "spec": str(spec_p),
        "weights_modified": False,
        "behavior_claim": None,
    }

    if mode == "anchors":
        X = _load_matrix(spec["source_anchors"], spec_p.parent)
        Y = _load_matrix(spec["target_anchors"], spec_p.parent)
        k = int(spec.get("k", 1))
        bridge = fit_state_bridge(
            X, Y,
            method=str(spec.get("method", method)),
            reg_lambda=float(spec.get("reg_lambda", reg_lambda)),
            holdout_frac=float(spec.get("holdout_frac", holdout_frac)),
            placebo_seed=int(spec.get("placebo_seed", seed)),
        )
        report.update({
            "method": bridge["method"],
            "reg_lambda": bridge["reg_lambda"],
            "k": k,
            "d_in": bridge["d_in"],
            "d_out": bridge["d_out"],
            "n_anchors": bridge["n_anchors"],
            "n_train": bridge["n_train"],
            "n_holdout": bridge["n_holdout"],
            "train_mean_cosine": bridge["train_mean_cosine"],
            "train_r2": bridge["train_r2"],
            "holdout_mean_cosine": bridge["holdout_mean_cosine"],
            "holdout_r2": bridge["holdout_r2"],
            "placebo_holdout_cosine": bridge["placebo_holdout_cosine"],
            "placebo_holdout_r2": bridge["placebo_holdout_r2"],
            "holdout_gain_over_placebo": bridge["holdout_gain_over_placebo"],
            "beats_placebo": bridge["beats_placebo"],
            "matrix_frobenius_norm": bridge["matrix_frobenius_norm"],
            "placebo_frobenius_norm": bridge["placebo_frobenius_norm"],
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
        })
        if out_dir is not None and not dry_run:
            out_p = Path(out_dir)
            out_p.mkdir(parents=True, exist_ok=True)
            pt_out = out_p / "state_bridge.pt"
            torch.save(
                {
                    "T": bridge["T"],
                    "T_placebo": bridge["T_placebo"],
                    "mu_s": bridge["mu_s"],
                    "mu_t": bridge["mu_t"],
                    "k": k,
                    "d_in": bridge["d_in"],
                    "d_out": bridge["d_out"],
                    "method": bridge["method"],
                },
                str(pt_out),
            )
            rep_out = out_p / "state_bridge_report.json"
            rep_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            report["bridge_out"] = str(pt_out)
            report["report_out"] = str(rep_out)
            report["written_to_disk"] = True
        else:
            report["written_to_disk"] = False
        return report

    # mode == "depth_sweep"
    if model_path is None:
        raise ValueError("state_bridge mode='depth_sweep' requires model=<hf_dir>")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_path))
    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch.float32)
    except Exception:
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_path), dtype=torch.float32)
    model.eval()

    items = [tuple(x) for x in spec["items"]]
    sweep = evaluate_state_depth_sweep(
        model,
        tok,
        items,
        layers=spec["layers"],
        k_values=spec.get("k_values", [1, 4]),
        prefix=spec.get("prefix", "Item:"),
        suffix=spec.get("suffix", "\nAnswer:"),
        item_prefix=spec.get("item_prefix", "Item:"),
        placeholder=spec.get("placeholder", " _"),
        seed=int(spec.get("seed", seed)),
    )
    report["model"] = str(model_path)
    report["sweep"] = sweep
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 4)
    if out_dir is not None and not dry_run:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        rep_out = out_p / "state_bridge_report.json"
        rep_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_out"] = str(rep_out)
        report["written_to_disk"] = True
    else:
        report["written_to_disk"] = False
    return report
