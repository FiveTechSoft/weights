"""MoE top-k expansion with token-alpha norm calibration (round 52).

Inference-configuration edit, no training and no weight writes: change
how many experts the router activates per token (top-r instead of the
training top-k_train) and record the token-alpha calibration that keeps
the residual-stream norm from drifting ("Watch Your Norms", EMNLP 2026,
Eq. 4, inverted from k-reduction to k-expansion; SGLang issue 57122
proposes the same as serving flags --num-experts-per-tok /
--moe-topk-norm-calibration token_alpha / --moe-k-train).

Maths: with router softmax probabilities p over all experts, the
renormalized top-r weights are multiplied per token by

    alpha = sum(p of top-r) / sum(p of top-k_train)

so the routed sum keeps the scale it had at the training top-k.
alpha is exactly 1 when r == k_train, > 1 when r > k_train (the
renormalized weights alone would shrink the routed sum), and < 1 when
r < k_train (they would inflate it).

Config fields (Hugging Face config.json names, as used by
engine/moe_inventory.py and lab/probes/qwen4_wsp): Qwen2-MoE /
Qwen3-MoE use ``num_experts`` + ``num_experts_per_tok``; Mixtral uses
``num_local_experts`` + ``num_experts_per_tok``; DeepSeek uses
``n_routed_experts`` + ``num_experts_per_tok``. Some configs nest the
fields under ``text_config``. A config with none of these is dense for
this op and fails loudly naming the missing fields; conflicting alias
values are ambiguous and also fail loudly. The calibration is recorded
in the edited config under ``moe_topk_norm_calibration`` (mirroring the
SGLang flag name); no serving engine reads that key yet -- it is a
recorded declaration for the engine patch, not a claim of support.
"""

import copy

import numpy as np

EXPERT_COUNT_FIELDS = ("num_experts", "num_local_experts", "n_routed_experts")
TOP_K_FIELDS = ("num_experts_per_tok",)
CALIBRATION_KEY = "moe_topk_norm_calibration"


def _check_k(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def softmax(logits):
    """Row-wise softmax over the last axis, float64, stable."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] < 1:
        raise ValueError("router logits must have a non-empty expert axis")
    if not np.all(np.isfinite(x)):
        raise ValueError("router logits must be finite")
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def token_alpha(logits, r, k_train):
    """Per-token alpha of Eq. 4: sum(top-r probs) / sum(top-k_train probs).

    ``logits`` is [..., num_experts]; returns an array shaped [...].
    Exactly 1.0 wherever r == k_train (same sum over the same set).
    """
    r = _check_k(r, "r")
    k_train = _check_k(k_train, "k_train")
    p = softmax(logits)
    n = p.shape[-1]
    if r > n or k_train > n:
        raise ValueError(
            f"top-k exceeds num_experts: r={r}, k_train={k_train}, num_experts={n}")
    if r == k_train:
        return np.ones(p.shape[:-1], dtype=np.float64)
    ordered = np.sort(p, axis=-1)[..., ::-1]
    return ordered[..., :r].sum(axis=-1) / ordered[..., :k_train].sum(axis=-1)


def calibrated_weights(logits, r, k_train, calibrate=True):
    """Top-r expert indices and routed weights for each token.

    Weights are the softmax probabilities of the selected experts,
    renormalized to sum to 1, then multiplied by the token alpha when
    ``calibrate`` (so they sum to alpha, not 1 -- that rescaling is the
    point). Returns (indices [..., r] int64, weights [..., r] float64).
    Ties break toward the lower expert index (stable argsort).
    """
    r = _check_k(r, "r")
    k_train = _check_k(k_train, "k_train")
    p = softmax(logits)
    n = p.shape[-1]
    if r > n or k_train > n:
        raise ValueError(
            f"top-k exceeds num_experts: r={r}, k_train={k_train}, num_experts={n}")
    idx = np.argsort(-p, axis=-1, kind="stable")[..., :r]
    w = np.take_along_axis(p, idx, axis=-1)
    w = w / w.sum(axis=-1, keepdims=True)
    if calibrate:
        w = w * token_alpha(logits, r, k_train)[..., None]
    return idx.astype(np.int64), w


def _field_value(scope, fields, what):
    """The single agreed value among alias fields present in scope."""
    present = {f: scope[f] for f in fields if f in scope}
    if not present:
        return None, None
    values = set()
    for f, v in present.items():
        if type(v) is not int or v < 1:
            raise ValueError(f"{what} field {f} must be a positive integer, got {v!r}")
        values.add(v)
    if len(values) > 1:
        raise ValueError(
            f"ambiguous {what}: conflicting fields {present}; refusing to guess")
    return next(iter(values)), sorted(present)


def detect_moe_fields(config):
    """Locate MoE expert-count / top-k fields in an HF config dict.

    Returns dict with scope ("config" or "text_config"), the field
    names found, num_experts and top_k (the training top-k). Raises
    ValueError naming the missing fields when the config is dense for
    this op, and on conflicting aliases or invalid values.
    """
    if not isinstance(config, dict):
        raise ValueError("config.json must contain a JSON object")
    scopes = [("config", config)]
    if isinstance(config.get("text_config"), dict):
        scopes.append(("text_config", config["text_config"]))
    found = []
    for scope_name, scope in scopes:
        experts, expert_fields = _field_value(scope, EXPERT_COUNT_FIELDS, "expert count")
        top_k, topk_fields = _field_value(scope, TOP_K_FIELDS, "top-k")
        if experts is not None or top_k is not None:
            found.append((scope_name, experts, expert_fields, top_k, topk_fields))
    if not found:
        raise ValueError(
            "dense model config: no MoE fields found (looked for expert count "
            f"{EXPERT_COUNT_FIELDS} and top-k {TOP_K_FIELDS} in config and "
            "text_config); moe_topk_calibrate needs an MoE model")
    if len(found) > 1:
        raise ValueError(
            "ambiguous MoE fields: present in both config and text_config "
            f"({[f[0] for f in found]}); refusing to guess which scope routes")
    scope_name, experts, expert_fields, top_k, topk_fields = found[0]
    if experts is None:
        raise ValueError(
            f"MoE config in {scope_name} has top-k {topk_fields} but no expert "
            f"count field {EXPERT_COUNT_FIELDS}; cannot bound the new top-k")
    if top_k is None:
        raise ValueError(
            f"MoE config in {scope_name} has expert count {expert_fields} but no "
            f"top-k field {TOP_K_FIELDS}; the training top-k is unknown")
    if top_k > experts:
        raise ValueError(
            f"invalid config: top-k {top_k} exceeds num_experts {experts} "
            f"({scope_name}.{topk_fields[0]} > {scope_name}.{expert_fields[0]})")
    return {"scope": scope_name, "expert_count_fields": expert_fields,
            "top_k_fields": topk_fields, "num_experts": experts, "top_k": top_k}


def edit_config(config, top_k, calibration="token_alpha"):
    """Return (edited_config, info): a deep copy with top-k set to
    ``top_k`` in every alias field present and the calibration recorded.

    The input dict is never mutated. ``calibration`` is "token_alpha"
    (record Eq. 4 with k_train = original top-k) or "none" (record the
    absence explicitly -- an uncalibrated expansion is a choice that
    must be stated, not a default).
    """
    top_k = _check_k(top_k, "top_k")
    if calibration not in ("token_alpha", "none"):
        raise ValueError(
            f"calibration must be 'token_alpha' or 'none', got {calibration!r}")
    info = detect_moe_fields(config)
    if top_k > info["num_experts"]:
        raise ValueError(
            f"top_k={top_k} exceeds num_experts={info['num_experts']} "
            f"({info['scope']}.{info['expert_count_fields'][0]})")
    edited = copy.deepcopy(config)
    scope = edited if info["scope"] == "config" else edited["text_config"]
    for f in info["top_k_fields"]:
        scope[f] = top_k
    scope[CALIBRATION_KEY] = {
        "mode": calibration,
        "k_train": info["top_k"],
        "top_k": top_k,
        "formula": "alpha = sum(softmax probs of top-r) / sum(softmax probs of top-k_train)",
        "source": "Watch Your Norms (EMNLP 2026) Eq. 4 inverted; SGLang issue 57122",
    }
    info = {**info, "new_top_k": top_k, "calibration": calibration,
            "k_train": info["top_k"]}
    return edited, info
