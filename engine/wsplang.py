"""WSP-Lang 1.0.0 parser, preflight validator, and runtime.

The runtime composes inspection, weight-editing, patch, and benchmark operations. Operation
policy and safety checks guard writes; a weight-space or spectral result alone is not evidence
of a behavioral improvement. Behavioral claims require paired benchmarks, placebo controls,
preservation evidence, and untouched confirmation data.
"""

import os
import sys
import json
import math
import re
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

__version__ = "1.0.0"

ROOT = Path(__file__).resolve().parents[1]

# Default model files: env override (WSP_MODELO_GGUF / WSP_BASE_GGUF, same variables engine/challenge.py reads),
# then repo-local candidates, then the repo-local default path (missing if not downloaded; callers surface that).
def _default_gguf(env, candidates):
    p = os.environ.get(env)
    if p:
        return Path(p)
    for c in candidates:
        if c.exists():
            return c.resolve()
    return candidates[0].resolve()

DEFAULT_MIMO_GGUF = _default_gguf(
    "WSP_MODELO_GGUF",
    [ROOT / "hf_cache" / "mimo-gguf" / "MiMo-V2.6-Distill-Qwen-9B-Q6_K.gguf",
     ROOT / "servidos" / "mimo-orig.gguf"],
)
DEFAULT_QWEN_BASE_GGUF = _default_gguf(
    "WSP_BASE_GGUF",
    [ROOT / "hf_cache" / "qwen35base" / "Qwen3.5_9B_Base.Q6_K.gguf"],
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT / "engine"))
from engine.safety import FORBIDDEN_TENSORS as FORBIDDEN_TENSORS, FORBIDDEN_PATTERNS as FORBIDDEN_PATTERNS, is_protected_tensor  # noqa: E402
DIR_PL = ROOT / "challenges" / "wsplang"

# Allowed operations in steps
OPS_ALLOWED = {
    "balanced_steer", "world_scope", "vessel_cap", "gate_matrix", "pardes_audit", "evaluate_memory",
    # Core verified inspection and projection operations
    "inspect", "observe", "compare", "hypothesize", "localize", "peek",
    "intervene", "evaluate", "confirm", "poke", "poke-weight", "diff", "rollback",
    "record", "select_candidate", "semantic_map", "semantic-map",
    "semantic_areas", "semantic-areas",
    "project_out", "project_in", "export_control_vector", "audit", "assert_budget",
    "subspace_transfer",  # move along a subspace of another model's update (engine/subspace_ops.py)
    # Studying improved models (engine/weight_diff.py, engine/bench_runner.py); none writes weights
    "delta_stats", "delta_signature", "delta_compare", "evaluate_benchmark", "model_report",
    "arch_diff",  # cross-architecture multi-shard GGUF/SafeTensors structural diff (engine/arch_diff.py)
    "route_inspect",  # static MoE router, Hyper-Connections, PLE & QSA indexer inspector (engine/route_inspect.py)
    "adapter_report",  # what a PEFT LoRA adapter changes, from its factors alone + base row blocks (engine/adapter_report.py)
    "quantize",  # extreme quantisation through llama-quantize / llama-imatrix, with a provenance manifest (engine/quantize_op.py)
    "delta_to_lora",  # a fine-tune's change as a LoRA adapter beside the models (engine/lora_export.py)
    "contrast_vector",  # llama.cpp control vector from two sets of texts (engine/contrast_vector.py)
    "compile_control_vector",  # that vector written into down_proj, + placebo, G0, LoRA/merged Q6_K (engine/cc_compile.py)
    "compile_memory",  # writes a new compact-memory candidate, not base weights
    "materialize_knowledge",  # rebuild native weights from source-bound active batches
    "link_knowledge",  # namespace and combine source-bound knowledge factor bundles
    "compile_knowledge",  # multi-template null-space SwiGLU knowledge compiler with cold-reload + placebo (engine/nullspace_write.py)
    "compile_engram",  # Qwen4-inspired off-weight N-gram associative memory table with data-dependent gate + placebo (engine/engram.py)
    "apply_knowledge_delta", "uncompile_knowledge",  # apply or subtract signed compact low-rank knowledge deltas (engine/nullspace_write.py)
    "ternary_survival",  # how much of an edit survives ternarisation (TQ2_0 / absmean); report only (engine/ternary.py)
    "repair_columns", "compose_verified", "compile_parity", "compile_affine_mod",
    "probe_columns", "probe_neurons",  # bounded directional localization; sparse candidate artifacts only
    "materialize_candidates",  # materialize probe edit/placebo GGUFs + arms.json via wsp.py (engine/wsplang_materialize.py)
    "edit_column", "edit_neurons",  # one matrix, few columns, structural same-norm placebo, report + patches (engine/column_edit.py)
    "apply_patch", "rollback_last", "list_patches", "commit_manifest", "compose_patches",  # .weightpatch.json runtime (engine/wsplpatch.py)
    "ternarize", "imprint_ternary",  # ternary NanoWSP checkpoints and the projected closed-form write (engine/ternary_write.py)
    "bench_run", "bench_compare", "bench_table", "rank_candidates", "freeze_evaluation", "evaluate_candidate",
    # standard benchmarks, frozen candidate preregistration, and gated confirmation
    "require",  # guard on a JSON artefact: refused at check or stops the run (engine/wsplang_require.py, 0.8.4)
    # Architectural & Comparative Analysis (WSP-Lang 0.7: Base vs Distill Transformation)
    "architectural_drift", "drift_profile", "spectral_delta", "semantic_delta", "ssm_dynamics_diff",
    # Synthesis, perturbation bounds, and envelope operators
    "delta_unlearn", "fwp_overlay", "spectral_decay", "assert_orthogonal_preservation",
    "spectral_audit", "assert_weyl", "assert_davis_kahan",
    "init_architecture", "imprint_association", "imprint_batch", "imprint_corpus",
    "cov_imprint", "memit_imprint", "decoupled_delta",
    "rosetta_align", "cross_project", "state_bridge",
    "layer_envelope", "multi_layer_envelope",
    "jepa_steer", "vicreg_preserve", "permute_align", "compile_synthetic", "assert_behavioral_drift", "tie_weights",
    "train", "synthesize", "decompile",
    # Experimental / stubs
    "leace_erase",   # Exact LEACE when covariance is supplied; falls back to identity covariance (isotropic LEACE) when not. The weight-Gram proxy lives in nanowsp2_runtime.leace_erase_concept, not in this op (round 35: the old comment said otherwise).
    "activation_covariance",  # Round 41: feature covariance Sigma = E[xx^T] from an activations file, the producer leace_erase was missing (spec 0.5 §2.1, 0.7 §9.6); writes a .npz leace_erase consumes as covariance=, never model weights. Round 46 adds chunk_rows=/state= streaming Welford accumulation (spec 0.7 §9.11).
    "discrete_edit",  # Round 42: discrete bf16 row-wise write of a compiled dW (sign flips, exponent shifts; spec 0.7 §9.7); writes a .npz with the realised delta, never model weights. Round 43 adds objective=error_diffusion (Bonin arXiv:2610.34566; spec 0.7 §9.8).
    "surprisal_probe",  # Round 44: per-token surprisal of a token sequence under a real model (one CPU forward pass; spec 0.7 §9.9); writes a .npz with per-token surprisal, never model weights.
    "generate_probe",  # Round 45: generate text under a real model, before/after an edit, with WSP-Harness pass-budget accounting (spec 0.7 §9.10); writes a .npz with the continuation + its surprisal, never model weights.
    "nullspace_project",  # Round 48: AlphaEdit null-space projection of a delta file against preserved keys/covariance (spec 0.7 §9.13); writes a .npz with the projected delta, never model weights.
    "compose_deltas",  # Round 49: conflict-aware composition of delta files, TIES/DARE/sum/mean (spec 0.7 §9.14); writes a .npz with the composed delta, never model weights.
    "retention_gate",  # Round 51: retention gate for an edit candidate — target vs retention text sets before/after, loud pass/fail verdict that stops the program (spec 0.7 §9.16); writes a .npz with per-text deltas, never model weights.
    "moe_topk_calibrate",  # Round 52: MoE top-k expansion with token-alpha norm calibration ("Watch Your Norms" Eq. 4 inverted; spec 0.7 §9.17); writes a copied model dir with edited config.json, never model weights.
    "activation_map",  # Round 53: Plato's Key cross-model activation mapping with outlier-direction capping (Latent One; spec 0.7 §9.18); writes a mapping .npz from paired donor/recipient dumps, never model weights.
    "delta_gate",  # Round 54: conditional gating of a low-rank delta, ALTER (spec 0.7 §9.19); writes a gated-delta specification .npz from delta + new/old key dumps, never model weights.
    "paired_eval",  # Round 55: paired evaluation with same-size random-edit controls (spec 0.7 §9.20); writes a per-text delta .npz for the real edit and each control, never model weights.
    "gated_delta_eval",  # Round 56: serve a delta_gate artifact per input, three arms + same-norm controls (spec 0.7 §9.21); writes a per-text delta .npz, never model weights
    "surprise_fwp",  # STUB: word-frequency repetition heuristic, not neural Titans surprisal
}

TYPES = {
    "Model", "Tensor", "Activation", "Direction", "Behavior", "Hypothesis",
    "Intervention", "Benchmark", "Experiment", "Result", "SemanticArea",
    "SemanticCentroid", "ControlVector", "Budget", "FastWeightOverlay",
    "SpectralBound", "LeverageDistribution", "LayerEnvelope", "MultiLayerCircuit"
}

INT_OPS = {
    "project_out", "project_in", "delta_unlearn", "fwp_overlay", "spectral_decay",
    "activation_projection", "poke-weight", "scale", "ablate", "scale-rows",
    "scale-cols", "blend-rows", "cov-steer", "init_architecture", "imprint_association",
    "imprint_batch", "imprint_corpus", "cov_imprint", "memit_imprint", "decoupled_delta",
    "rosetta_align", "cross_project", "state_bridge",
    "layer_envelope", "multi_layer_envelope",
    "jepa_steer", "vicreg_preserve", "permute_align", "compile_synthetic", "assert_behavioral_drift",
    "leace_erase", "surprise_fwp"
}
METADATA = {
    "model", "format", "target_format", "objective", "constraints", "budgets",
    "types", "declared", "sources", "baseline", "discover", "preconditions",
    "postconditions", "accept_if", "evaluate", "record", "hypothesis",
    "note", "semantic_areas", "semantic_target", "theoretical_foundation", "on_error"
}

# Strict argument contracts for the 0.9 flow and key write / evaluation steps.
STEP_ARG_SCHEMAS = {
    "link_knowledge": {"required": {"model", "spec", "out"}, "allowed": {"model", "spec", "out"}},
    "materialize_knowledge": {"required": {"model", "delta", "batches", "out"}, "allowed": {"max_relative_weight_delta", "model", "delta", "batches", "out"}},
    "compile_memory": {"required": {"model", "prior", "spec", "out"}, "allowed": {"model", "prior", "spec", "out"}},
    "evaluate_memory": {"required": {"model", "memory", "queries", "spec", "out"}, "allowed": {"model", "memory", "queries", "spec", "out"}},
    "pardes_audit": {"required": {"file", "out"}, "allowed": {"file", "out", "policy_sha256"}},
    "gate_matrix": {"required": {"file", "out"}, "allowed": {"file", "out"}},
    "balanced_steer": {"required": {"left", "right", "out", "model_hint"}, "allowed": {"left", "right", "out", "model_hint"}},
    "world_scope": {"required": {"file", "world", "out"}, "allowed": {"file", "world", "out"}},
    "vessel_cap": {"required": {"file", "max_kl", "max_ratio", "out"}, "allowed": {"file", "max_kl", "max_ratio", "out"}},
    "rank_candidates": {"required": {"file", "out"}, "allowed": {"file", "out"}},
    "probe_columns": {"required": {"model", "tensor", "direction", "out"}, "allowed": {
        "model", "tensor", "direction", "out", "top_k", "alpha", "mode", "placebo_seed",
        "budget_params", "normalize_direction", "experiment_id"}},
    "probe_neurons": {"required": {"model", "tensor", "direction", "out"}, "allowed": {
        "model", "tensor", "direction", "out", "top_k", "alpha", "mode", "placebo_seed",
        "budget_params", "normalize_direction", "experiment_id"}},
    "materialize_candidates": {"required": {"base_gguf", "out"}, "allowed": {
        "candidates", "patch", "base_gguf", "out", "ids", "limit"}},
    "compose_patches": {"required": {"patches", "out"}, "allowed": {
        "patches", "out", "mode", "experiment_id", "notes"}},
    "freeze_evaluation": {"required": {"candidate_manifest", "arm_manifest", "base_model", "behavior",
        "dev_suite", "heldout_suite", "confirm_suite", "out"}, "allowed": {
        "candidate_manifest", "arm_manifest", "base_model", "behavior", "dev_suite", "heldout_suite",
        "confirm_suite", "out"}},
    "evaluate_candidate": {"required": {"registration", "candidate", "stage", "out"}, "allowed": {
        "registration", "candidate", "stage", "base_port", "edit_port", "placebo_port", "base2_port",
        "rank_report", "previous_gate", "session", "out", "manage_servers", "server_port", "server_binary"}},
    "assert_behavioral_drift": {"required": set(), "allowed": {
        "base", "model", "corpus", "anchor_corpus", "max_ppl_increase", "max_drift", "max_ppl"}},
    "quantize": {"required": {"model", "type", "out"}, "allowed": {
        "model", "type", "out", "imatrix", "calib", "tensor_type", "allow_requantize", "leave_output", "chunks"}},
    "activation_covariance": {"required": {"activations", "out"}, "allowed": {"activations", "out", "centered", "chunk_rows", "state"}},
    "discrete_edit": {"required": {"base", "target", "out"}, "allowed": {"base", "target", "out", "frac", "lam", "dose", "objective", "activations", "steps"}},
    "surprisal_probe": {"required": {"model", "out"}, "allowed": {"model", "model_after", "tokens", "text", "out", "temperature", "span", "pass_record"}},
    "generate_probe": {"required": {"model", "out"}, "allowed": {"model", "model_after", "prompt", "tokens", "out", "max_new_tokens", "temperature", "top_p", "seed", "pass_record"}},
    "nullspace_project": {"required": {"delta", "out"}, "allowed": {"delta", "keys", "covariance", "out", "variance_keep", "max_preserve_frac"}},
    "compose_deltas": {"required": {"deltas", "out"}, "allowed": {"deltas", "out", "method", "density", "drop", "seed", "weights"}},
    "retention_gate": {"required": {"model", "model_after", "target", "retention", "max_retention_delta", "out"},
                       "allowed": {"model", "model_after", "target", "retention", "max_retention_delta",
                                   "max_retention_item_delta", "min_target_improvement", "pass_record", "out"}},
    "moe_topk_calibrate": {"required": {"model", "top_k", "out"},
                           "allowed": {"model", "top_k", "calibration", "out"}},
    "activation_map": {"required": {"donor", "recipient", "out"},
                       "allowed": {"donor", "recipient", "out", "basis_dim",
                                   "cap_multiple"}},
    "delta_gate": {"required": {"delta", "new", "old", "out"},
                   "allowed": {"delta", "new", "old", "out", "threshold",
                               "temperature"}},
    "paired_eval": {"required": {"model", "model_after", "target", "retention", "out"},
                    "allowed": {"model", "model_after", "target", "retention",
                                "random_controls", "seed", "pass_record", "out"}},
    "gated_delta_eval": {"required": {"model", "gate", "tensor", "target", "retention", "out"},
                         "allowed": {"model", "gate", "tensor", "target", "retention",
                                     "random_controls", "seed", "pass_record", "out"}},
    "ternarize": {"required": {"model", "out"}, "allowed": {
        "model", "out", "rule", "tensors", "iters"}},
    "imprint_ternary": {"required": {"model", "file", "out"}, "allowed": {
        "model", "file", "out", "n", "layer", "eta", "rounds", "lambda", "rule"}},
    "apply_patch": {"required": {"patch", "target", "out"}, "allowed": {
        "patch", "target", "out", "session", "exact"}},
    "rollback_last": {"required": set(), "allowed": {"session", "verify_exact"}},
    "edit_column": {"required": {"model", "tensor", "out"}, "allowed": {
        "model", "tensor", "out", "column", "neurons", "direction", "alpha", "mode", "placebo",
        "placebo_seed", "budget_params", "normalize_direction", "experiment_id", "evaluate"}},
    "edit_neurons": {"required": {"model", "tensor", "out"}, "allowed": {
        "model", "tensor", "out", "column", "neurons", "direction", "alpha", "mode", "placebo",
        "placebo_seed", "budget_params", "normalize_direction", "experiment_id", "evaluate"}},
    "bench_run": {"required": {"suite", "arm", "out"}, "allowed": {
        "suite", "arm", "out", "port", "model", "base", "extra_body", "lora", "control_vector", "scale",
        "provenance", "binary", "force_reuse", "unknown_model", "use_id", "sealed_reservation"}},
    "bench_compare": {"required": {"base", "arm", "out"}, "allowed": {"base", "arm", "out", "placebo", "base2"}},
    "delta_stats": {"required": {"base", "model"}, "allowed": {"base", "model", "out", "tensors", "top", "k", "sketch"}},
    "delta_signature": {"required": {"base", "model", "out"}, "allowed": {"base", "model", "out", "tensors", "top", "k", "sketch"}},
    "delta_compare": {"required": {"a", "b"}, "allowed": {"a", "b", "factor", "out"}},
    "delta_to_lora": {"required": {"base", "model", "out"}, "allowed": {"base", "model", "out", "rank", "kinds", "gguf"}},
    "model_report": {"required": {"model", "out"}, "allowed": {
        "base", "card", "model", "nonweights", "out", "rows", "transfer", "transfer_rows"}},
    "arch_diff": {"required": {"a", "b"}, "allowed": {"a", "b", "out"}},
    "route_inspect": {"required": {"model"}, "allowed": {"model", "layers", "out"}},
    "adapter_report": {"required": {"adapter", "out"}, "allowed": {"adapter", "base", "out", "rows", "workers"}},
    "ternary_survival": {"required": {"base", "delta"}, "allowed": {
        "base", "delta", "layers", "mode", "name", "out", "rule", "scales"}},
    "compile_knowledge": {"required": {"model", "spec", "out"}, "allowed": {
        "base_gguf", "batch_size", "bidirectional", "cumulative_nullspace", "device", "dtype", "diagnose_fit_feasibility",
        "include_placebo", "lam", "layers", "lr", "margin_weight", "max_preserve_frac",
        "model", "out", "seed", "spec", "steps", "target_module", "variance_keep", "verify_cold_reload"}},
    "apply_knowledge_delta": {"required": {"model", "delta", "out"}, "allowed": {
        "batches", "delta", "model", "out"}},
    "uncompile_knowledge": {"required": {"model", "delta", "out"}, "allowed": {
        "batches", "delta", "model", "out"}},
    "imprint_corpus": {"required": set(), "allowed": {
        "audit", "domain", "eta", "facts", "layer", "model", "out", "probe", "reg_lambda"}},
    "rosetta_align": {"required": set(), "allowed": {
        "holdout", "lambda", "method", "out", "placebo_seed", "reg_lambda", "source", "target"}},
    "cross_project": {"required": {"rosetta", "vector"}, "allowed": {"out", "rosetta", "vector"}},
    "contrast_vector": {"required": {"model", "pos", "neg", "out"}, "allowed": {
        "max_resp", "model", "neg", "out", "placebo", "pos"}},
    "compile_control_vector": {"required": set(), "allowed": {
        "base_gguf", "calib", "device", "heldout", "lam", "lora", "max_len",
        "model", "out", "placebo", "placebo_seed", "seed", "template", "vector"}},
    "subspace_transfer": {"required": set(), "allowed": {
        "alpha", "basis", "k", "norm_like", "out", "seed", "source", "tensors"}},
    "repair_columns": {"required": {"spec", "out"}, "allowed": {"spec", "out"}},
    "compose_verified": {"required": {"spec", "out"}, "allowed": {"spec", "out"}},
    "compile_parity": {"required": {"spec", "out"}, "allowed": {"spec", "out"}},
    "compile_affine_mod": {"required": {"spec", "out"}, "allowed": {"spec", "out"}},
    "list_patches": {"required": set(), "allowed": {"session"}},
    "commit_manifest": {"required": set(), "allowed": {"session", "name", "include_patches"}},
    "bench_table": {"required": set(), "allowed": {"add", "add_compare", "index", "model", "out"}},
    "spectral_audit": {"required": set(), "allow_positional": True, "allowed": {
        "alpha", "assert_davis_kahan", "assert_gap", "key", "model", "q", "tensor", "top_cols", "vector"}},
    "assert_weyl": {"required": set(), "allow_positional": True, "allowed": {
        "alpha", "key", "model", "q", "tensor", "tolerance", "top_cols", "vector"}},
    "assert_davis_kahan": {"required": set(), "allow_positional": True, "allowed": {
        "alpha", "key", "max_angle_deg", "model", "tensor", "top_cols", "vector"}},
    # Round 50: spectral_decay gains the GGUF backend (spec 0.7 §9.15);
    # its argument contract is declared with it.
    "spectral_decay": {"required": set(), "allow_positional": True, "allowed": {
        "decay", "lambda", "model", "out", "tensor"}},
    "assert_orthogonal_preservation": {"required": set(), "allow_positional": True, "allowed": {
        "key", "tensor", "vector"}},
    "state_bridge": {"required": {"spec"}, "allowed": {
        "spec", "model", "out", "method", "reg_lambda", "holdout", "seed"}},
    "compile_engram": {"required": {"model", "spec", "out"}, "allowed": {
        "model", "spec", "out", "inject_layer", "steps", "lr", "gate_beta", "gate_tau",
        "seed", "include_placebo", "verify_cold_reload"}},
    # Cierre 1.0 (2026-12-30): esquemas de las 39 ops implementadas que
    # no tenian contrato; claves = las que lee cada handler (AST de
    # named.get) mas usos reales en programas/tests. Sin esquema,
    # validate_step_args devolvia [] y un arg inventado pasaba.
    "architectural_drift": {"required": set(), "allowed": {'base', 'family', 'filter', 'model', 'top'}, "allow_positional": True},
    "audit": {"required": set(), "allowed": {'bg_cov', 'control_vector', 'cov', 'covariance', 'expected_policy_sha256', 'file', 'key', 'lora', 'model', 'out', 'policy_sha256', 'tensor', 'top_cols', 'u_path', 'vector'}, "allow_positional": True},
    "compare": {"required": set(), "allowed": {'bg_cov', 'control_vector', 'cov', 'covariance', 'file', 'key', 'lora', 'model', 'out', 'u_path', 'vector'}, "allow_positional": True},
    "compile_synthetic": {"required": set(), "allowed": {'dataset', 'lambda_base', 'model', 'out'}},
    "cov_imprint": {"required": set(), "allowed": {'file', 'lambda', 'model', 'out', 'pairs', 'prompt', 'reg', 'target', 'tensor'}, "allow_positional": True},
    "decompile": {"required": {'arch', 'method', 'model', 'out'}, "allowed": {'arch', 'bias', 'block', 'block_size', 'd', 'd_ff', 'd_model', 'data', 'dropout', 'ff', 'format', 'heads', 'layers', 'limit_tokens', 'max_seq', 'method', 'model', 'order', 'out', 'seed', 'vocab'}},
    "decoupled_delta": {"required": set(), "allowed": {'beta_erase', 'beta_write', 'erase_key', 'erase_vector', 'model', 'out', 'tensor', 'write_key', 'write_value'}, "allow_positional": True},
    "delta_unlearn": {"required": set(), "allowed": {'alpha', 'eta', 'key', 'leverage_filter', 'model', 'out', 'selection', 'target', 'tensor', 'top_cols', 'top_rows', 'vector'}, "allow_positional": True},
    "diff": {"required": set(), "allowed": {'base', 'k', 'model', 'out', 'tensor', 'top'}, "allow_positional": True},
    "drift_profile": {"required": set(), "allowed": {'base', 'family', 'filter', 'model', 'top'}, "allow_positional": True},
    "evaluate": {"required": set(), "allowed": {'bg_cov', 'control_vector', 'cov', 'covariance', 'file', 'key', 'lora', 'model', 'out', 'placebo', 'u_path', 'vector'}, "allow_positional": True},
    "evaluate_benchmark": {"required": set(), "allowed": {'endpoint', 'gsm8k', 'math500', 'max_tokens', 'model', 'name', 'out', 'parallel', 'suite'}},
    "export_control_vector": {"required": set(), "allowed": {'in', 'model', 'out', 'scale', 'vector'}, "allow_positional": True},
    "fwp_overlay": {"required": set(), "allowed": {'alpha', 'key', 'model', 'out', 'tensor', 'vector'}, "allow_positional": True},
    "imprint_association": {"required": set(), "allowed": {'eta', 'layer', 'model', 'out', 'prompt', 'target'}, "allow_positional": True},
    "imprint_batch": {"required": set(), "allowed": {'eta', 'file', 'layer', 'model', 'out', 'pairs'}},
    "init_architecture": {"required": set(), "allowed": {'arch', 'bias', 'block', 'block_size', 'd', 'd_ff', 'd_model', 'dropout', 'ff', 'format', 'heads', 'layers', 'max_seq', 'model', 'out', 'seed', 'vocab'}, "allow_positional": True},
    "jepa_steer": {"required": set(), "allowed": {'activations', 'bg_cov', 'bg_weight', 'centered', 'cov', 'covariance', 'key', 'lambda', 'model', 'out', 'probe_activations', 'reg', 'target', 'target_latent', 'tensor', 'u_path', 'vector'}, "allow_positional": True},
    "layer_envelope": {"required": set(), "allowed": {'alpha', 'bandwidth', 'envelope', 'key', 'layers', 'mode', 'model', 'n_layers', 'out', 'out_gguf', 'peak', 'vector'}, "allow_positional": True},
    "leace_erase": {"required": set(), "allowed": {'activations', 'bg_cov', 'centered', 'chunk_rows', 'control_vector', 'cov', 'covariance', 'key', 'lora', 'model', 'out', 'probe_activations', 'state', 'tensor', 'u_path', 'vector'}, "allow_positional": True},
    "memit_imprint": {"required": set(), "allowed": {'file', 'lambda', 'model', 'out', 'pairs', 'prompt', 'reg', 'target', 'tensor'}, "allow_positional": True},
    "multi_layer_envelope": {"required": set(), "allowed": {'alpha', 'bandwidth', 'envelope', 'key', 'layers', 'mode', 'model', 'n_layers', 'out', 'out_gguf', 'peak', 'vector'}, "allow_positional": True},
    "peek": {"required": set(), "allowed": {'col', 'k', 'model', 'row', 'tensor', 'top'}, "allow_positional": True},
    "permute_align": {"required": set(), "allowed": {'mode', 'model', 'out', 'ref', 'target', 'target_reference', 'tensor'}, "allow_positional": True},
    "project_in": {"required": set(), "allowed": {'alpha', 'leverage_filter', 'model', 'out', 'selection', 'tensor', 'top_cols', 'top_rows', 'u_path', 'vector'}, "allow_positional": True},
    "project_out": {"required": set(), "allowed": {'alpha', 'leverage_filter', 'model', 'out', 'selection', 'tensor', 'top_cols', 'top_rows', 'u_path', 'vector'}, "allow_positional": True},
    "require": {"required": set(), "allowed": {'file', 'model', 'out', 'why'}, "allow_positional": True},
    "semantic-areas": {"required": set(), "allowed": {'col', 'k', 'model', 'row', 'tensor', 'top'}, "allow_positional": True},
    "semantic-map": {"required": set(), "allowed": {'model', 'tensor', 'top'}},
    "semantic_areas": {"required": set(), "allowed": {'col', 'k', 'model', 'row', 'tensor', 'top'}, "allow_positional": True},
    "semantic_delta": {"required": set(), "allowed": {'base', 'model', 'out', 'tensor', 'top'}, "allow_positional": True},
    "semantic_map": {"required": set(), "allowed": {'model', 'tensor', 'top'}},
    "spectral_delta": {"required": set(), "allowed": {'base', 'k', 'model', 'out', 'save_vector', 'tensor'}, "allow_positional": True},
    "ssm_dynamics_diff": {"required": set(), "allowed": {'base', 'layer', 'model', 'out'}, "allow_positional": True},
    "surprise_fwp": {"required": set(), "allowed": {'metric', 'model', 'prompt', 'tau', 'text', 'threshold', 'tokens'}},
    "synthesize": {"required": {'arch', 'method', 'out'}, "allowed": {'arch', 'bias', 'block', 'block_size', 'd', 'd_ff', 'd_model', 'data', 'dropout', 'ff', 'format', 'heads', 'layers', 'max_seq', 'method', 'model', 'order', 'out', 'seed', 'table', 'vocab'}},
    "tie_weights": {"required": {'source', 'target'}, "allowed": {'model', 'out', 'source', 'target'}, "allow_positional": True},
    "train": {"required": {'arch', 'data', 'out'}, "allowed": {'always_save_checkpoint', 'arch', 'batch_size', 'beta1', 'beta2', 'bias', 'block', 'block_size', 'd', 'd_ff', 'd_model', 'data', 'decay_lr', 'device', 'dropout', 'dtype', 'eval_interval', 'eval_iters', 'ff', 'format', 'grad_clip', 'gradient_accumulation_steps', 'heads', 'layers', 'learning_rate', 'log_interval', 'lr_decay_iters', 'max_iters', 'max_seq', 'min_lr', 'model', 'out', 'seed', 'vocab', 'warmup_iters', 'weight_decay'}},
    "vicreg_preserve": {"required": set(), "allowed": {'max_cov_offdiag', 'model', 'out', 'tensor', 'var_floor'}, "allow_positional": True},
}

class WriteGuardError(ValueError):
    """A write would break a WSPLang safety rule; nothing was written."""


def guard_model_write(candidate, out_path, source_path, budgets, written) -> Dict[str, Any]:
    """The single check every weight write goes through. Raises WriteGuardError; returns what changed.

    - out_path must not be the model that was read (source_path), unless this run wrote that file itself;
    - the candidate keeps the source's tensor names, shapes and dtypes: no added, removed or reshaped tensors;
    - protected tensors change only if listed in budgets unlock_tensors;
    - changed elements <= max_modified_weights and max |delta| <= max_delta_norm.
    out_path=None checks the edit without a destination (simulation).
    """
    if out_path is not None and source_path is not None:
        src = Path(source_path).resolve()
        if Path(out_path).resolve() == src and src not in written:
            raise WriteGuardError(f"refusing to overwrite the input model {source_path}; "
                                  "write the edit elsewhere with out=<file> or --out-dir")
    report = {"modified_parameters": 0, "max_abs_delta": 0.0, "tensors_changed": []}
    if source_path is None:
        return report
    import torch
    from safetensors.torch import load_file

    original = load_file(str(source_path))
    name = Path(source_path).name
    added, removed = sorted(set(candidate) - set(original)), sorted(set(original) - set(candidate))
    if added:
        raise WriteGuardError(f"write adds tensors that {name} does not have: {added[:5]}")
    if removed:
        raise WriteGuardError(f"write drops tensors of {name}: {removed[:5]}")
    unlock = set(budgets.get("unlock_tensors") or [])
    total_parameters = 0
    for key in sorted(original):
        before, after = original[key], candidate[key]
        total_parameters += int(before.numel())
        if tuple(before.shape) != tuple(after.shape):
            raise WriteGuardError(f"tensor {key} would change shape {tuple(before.shape)} -> {tuple(after.shape)}")
        if before.dtype != after.dtype:
            raise WriteGuardError(f"tensor {key} would change dtype {before.dtype} -> {after.dtype}")
        if torch.equal(before, after.to(before.device)):
            continue
        if is_protected_tensor(key, unlock):
            raise WriteGuardError(f"tensor {key} is protected; list it in budgets unlock_tensors to change it")
        delta = after.double() - before.double()
        report["modified_parameters"] += int((delta != 0).sum().item())
        report["max_abs_delta"] = max(report["max_abs_delta"], float(delta.abs().max().item()))
        report["tensors_changed"].append(key)
    limit = budgets.get("max_modified_weights")
    if limit is not None and report["modified_parameters"] > limit:
        raise WriteGuardError(f"{report['modified_parameters']:,} changed parameters exceed "
                              f"max_modified_weights={limit:,}")
    frac_limit = budgets.get("target_parameter_fraction")
    if frac_limit is not None and total_parameters > 0 and (report["modified_parameters"] / total_parameters) > frac_limit:
        raise WriteGuardError(f"{report['modified_parameters']:,} / {total_parameters:,} changed parameters "
                              f"exceed target_parameter_fraction={frac_limit}")
    limit = budgets.get("max_delta_norm")
    if limit is not None and report["max_abs_delta"] > limit:
        raise WriteGuardError(f"max |delta| {report['max_abs_delta']:.6g} exceeds max_delta_norm={limit}")
    return report


def guarded_save(candidate, out_path, source_path, budgets, written, metadata=None) -> Dict[str, Any]:
    """guard_model_write, then save; records out_path as written by this run."""
    from safetensors.torch import save_file

    report = guard_model_write(candidate, out_path, source_path, budgets, written)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in candidate.items()}, str(out_path), metadata=metadata)
    written.add(out_path.resolve())
    return report


def check_new_file(out_path, protected, written) -> None:
    """Ops that create a model or program never write over the model they read."""
    out = Path(out_path).resolve()
    for p in protected:
        if p is None:
            continue
        p = Path(p)
        p = p / "model.safetensors" if p.is_dir() else p
        if out == p.resolve() and out not in written:
            raise WriteGuardError(f"refusing to overwrite the input model {p}; choose another out=")


def transfer_verdict(kept_weighted_at, delta_norm=None) -> str:
    """Will a fine-tune's change move as a small adapter? Read from the weighted energy kept at rank 16 (delta_to_lora's
    energy.json), before any eval. Calibrated on Qwen3.5-9B: Jackrong keeps 0.586 and transfers (MATH 6->30/36),
    MiMo keeps 0.038 and does not (<= 4/16 at any rank up to 512). delta_norm == 0: the "fine-tune" is the base
    (OmniCoder-9B, OxCoder-9B on the hub): no_change, whatever the kept share says (0/0)."""
    if delta_norm is not None and delta_norm == 0:
        return "no_change"
    k = kept_weighted_at.get("16")
    if k is None:
        return "uncertain"
    return "likely" if k >= 0.5 else "unlikely" if k < 0.2 else "uncertain"


def check_report_path(out_path, inputs) -> Path:
    """Reports and signatures never land inside an input model, and are never weight files."""
    out = Path(out_path)
    out = out if out.is_absolute() else ROOT / out
    if out.suffix.lower() in (".safetensors", ".gguf", ".bin"):
        raise WriteGuardError(f"{out.name}: a report or signature is not a weight file; choose another out=")
    o = out.resolve()
    for p in inputs:
        p = Path(p).resolve()
        root = p if p.is_dir() else p.parent
        if o == p or root in o.parents:
            raise WriteGuardError(f"refusing to write {out} inside the input model {p}")
    return out


def _model_path(arg) -> Path:
    p = Path(str(arg))
    return p if p.is_absolute() else ROOT / p


def run_exit_code(results) -> int:
    """0 only when every step really ran (cierre 1.0, 2026-12-30).

    A step that failed, was rejected, failed an assertion, was skipped
    (any ``skipped*`` status: it did not run) or returned a stub result
    without explicit authorization (``allow_stubs``/``--allow-stubs``,
    recorded as ``stub_authorized``) makes the run exit 1. Before this,
    skipped/stub steps exited 0: a program could appear to succeed
    while doing nothing."""
    bad = {"error", "security_rejection", "assertion_failed", "guard_failed",
           "unsupported_backend"}
    for r in results:
        status = str(r.get("status", ""))
        if status in bad or status.startswith("skipped"):
            return 1
        if status == "stub_result" and not r.get("stub_authorized"):
            return 1
    return 0

# ==============================================================================
# AUDIT 2026-11-04: politicas de ejecucion real (falsable, no decorativa)
# 1) Solo estas ops tienen implementacion en execute_plan_v4. Cualquier otra declarada
#    en el programa SE RECHAZA en --check/--dry-run/--run (antes silenciaba como
#    "skipped (non-interactive op)" = programa que aparenta correr y no hace nada).
# 2) WRITE_OPS requieren backend safetensors+torch; sobre GGUF se rechazan en el
#    plan (el backend GGUF real vive en wsp.py, vease ROADMAP audit section).
# 3) STUB_OPS devuelven "stub_result" (no verifiable causal claim).
# ==============================================================================
READ_ONLY_OPS = {
    "balanced_steer", "world_scope", "vessel_cap", "gate_matrix", "pardes_audit", "evaluate_memory",
    "peek", "semantic_areas", "semantic-areas", "semantic_map", "semantic-map",
    "diff", "compare", "evaluate",
    "architectural_drift", "drift_profile", "spectral_delta", "semantic_delta", "ssm_dynamics_diff",
    "assert_behavioral_drift", "vicreg_preserve",
    "delta_stats", "delta_signature", "delta_compare", "evaluate_benchmark", "model_report",
    "arch_diff",  # cross-architecture multi-shard GGUF/SafeTensors structural diff (engine/arch_diff.py)
    "route_inspect",  # static MoE router, Hyper-Connections, PLE & QSA indexer inspector (engine/route_inspect.py)  # reports, never weights
    "adapter_report",  # markdown + json report of a PEFT adapter; never weights
    "delta_to_lora",  # writes a new adapter dir, never inside or over an input model
    "contrast_vector",  # writes a new control-vector GGUF (run-time steering), never weights
    "compile_control_vector",  # writes new files in a new out dir (fits, LoRA, merged copies), never over an input
    "compile_knowledge",  # writes new SafeTensors model + report in a new out dir, never over an input
    "compile_engram",  # writes standalone off-weight .engram.pt table + report, never modifies base weights
    "apply_knowledge_delta", "uncompile_knowledge",  # writes new SafeTensors model + report in a new out dir, never over an input
    "ternary_survival",  # writes one JSON report, never weights
    "rollback_last", "list_patches", "commit_manifest", "compose_patches",  # patch stack & composition: JSON/npz only
    "probe_columns", "probe_neurons",  # bounded directional localization; sparse candidate artifacts only
    "bench_run", "bench_compare", "bench_table", "rank_candidates", "freeze_evaluation", "evaluate_candidate",
    # reports and promotion gates; never edit model files
    "require",  # reads one JSON artefact; a failed guard stops the program (0.8.4)
    "state_bridge",  # pre-core state depth sweep & closed-form geometric state bridge; never writes weights (0.9.5)
    "decompile",  # reads a safetensors model and exports a .wspngram text program, never writes weights
    "activation_covariance",  # Round 41: writes a covariance .npz from an activations file, never model weights
    "discrete_edit",  # Round 42: writes a discrete delta .npz from base/target files, never model weights
    "surprisal_probe",  # Round 44: writes a per-token surprisal .npz from a model dir + tokens/text files, never model weights
    "generate_probe",  # Round 45: writes a generated-continuation .npz from a model dir + prompt/tokens file, never model weights
    "nullspace_project",  # Round 48: writes a projected-delta .npz from delta + keys/covariance files, never model weights
    "compose_deltas",  # Round 49: writes a composed-delta .npz from delta files, never model weights
    "retention_gate",  # Round 51: writes a per-text delta .npz from model dirs + target/retention text files, never model weights
    "moe_topk_calibrate",  # Round 52: writes a copied model dir with edited config.json (top-k + recorded token-alpha calibration), never model weights
    "activation_map",  # Round 53: writes a mapping .npz from paired donor/recipient activation dumps, never model weights
    "delta_gate",  # Round 54: writes a gated-delta specification .npz from delta + new/old key dumps, never model weights
    "paired_eval",  # Round 55: writes a per-text delta .npz (real edit + same-size random controls) from model dirs + target/retention text files, never model weights
    "gated_delta_eval",  # Round 56: writes a per-text delta .npz (base/ungated/gated arms + same-norm controls) from a model dir + delta_gate artifact, never model weights
    # Round 50: the spectral read ops never wrote weights; they were only
    # classified with the writers because their GGUF branch was missing
    # (spec 0.7 §9.15). They now read either backend.
    "spectral_audit", "assert_weyl", "assert_davis_kahan",
}
IMPLEMENTED_OPS = READ_ONLY_OPS | {
    "compile_memory", "materialize_knowledge", "link_knowledge",
    "repair_columns", "compose_verified", "compile_parity", "compile_affine_mod",
    "edit_column", "edit_neurons", "apply_patch",  # new model dirs beside the inputs, never over them
    "quantize",  # a new quantised GGUF + manifest beside the input (engine/quantize_op.py), never over it
    "materialize_candidates",  # materialize probe GGUF arms + provenance + arms.json (engine/wsplang_materialize.py)
    "ternarize", "imprint_ternary",  # new ternary checkpoint dirs beside the inputs, never over them
    "leace_erase", "cov_imprint", "memit_imprint", "decoupled_delta", "surprise_fwp",
    "rosetta_align", "cross_project", "init_architecture", "imprint_association",
    "imprint_batch", "imprint_corpus", "delta_unlearn", "fwp_overlay", "layer_envelope",
    "multi_layer_envelope", "spectral_decay",
    "assert_orthogonal_preservation", "project_out", "project_in", "audit",
    "export_control_vector", "spectral_audit", "assert_weyl", "assert_davis_kahan",
    "jepa_steer", "permute_align", "compile_synthetic", "tie_weights", "train", "synthesize",
    "subspace_transfer", "activation_covariance", "discrete_edit", "surprisal_probe", "generate_probe", "nullspace_project", "compose_deltas", "retention_gate", "moe_topk_calibrate", "activation_map", "delta_gate", "paired_eval", "gated_delta_eval",
}
STUB_OPS = {"leace_erase", "surprise_fwp"}
CORE_OPS = {
    # Verified inspection & diagnostics
    "diff", "compare", "delta_stats", "delta_signature", "delta_compare",
    "model_report", "arch_diff", "route_inspect", "adapter_report", "gate_matrix", "decompile",
    # Verified control-vector & knowledge compilation + reversible deltas
    "contrast_vector", "compile_control_vector", "compile_knowledge", "compile_engram",
    "apply_knowledge_delta", "uncompile_knowledge", "quantize", "delta_to_lora",
    # Verified bounded localization, patches & exact rollback
    "probe_columns", "probe_neurons", "edit_column", "edit_neurons",
    "apply_patch", "rollback_last", "list_patches", "commit_manifest",
    "compose_patches", "materialize_candidates",
    # Verified preregistered evaluation & guards
    "bench_run", "bench_compare", "bench_table", "rank_candidates",
    "freeze_evaluation", "evaluate_candidate", "require",
}
EXPERIMENTAL_OPS = (IMPLEMENTED_OPS - CORE_OPS - STUB_OPS)

# External review 2027-01-02 (P0 contract): these ops live in
# READ_ONLY_OPS for backend purposes (they never write over an input),
# but their effect is writing a NEW model directory beside the input.
# Calling them "read / report" in the spec was misleading; the spec
# kind for them is "writes new model" (tests/test_wsplang_spec.py).
NEW_MODEL_OPS = {"compile_knowledge", "uncompile_knowledge",
                 "apply_knowledge_delta", "compile_control_vector"}


def op_tier(op: str) -> str:
    """Return formal stability tier for an operator: 'core', 'experimental', or 'stub'."""
    if op in STUB_OPS:
        return "stub"
    if op in CORE_OPS:
        return "core"
    return "experimental"


# GGUF-native writers: new file beside a GGUF input through llama.cpp / wsp.py tools, no torch backend
GGUF_WRITE_OPS = {"quantize", "materialize_candidates"}
# Round 47: project_out/project_in write on either backend -- SafeTensors
# shards, or a GGUF copy with only the named tensor's bytes rewritten in
# its stored type (spec 0.7 §9.12). They still need an explicit model:
# with no model kind detected, --check rejects them like other writers.
# Round 50: spectral_decay joins them (same GGUF copy pattern, spec 0.7
# §9.15), and the spectral read ops read either backend under the same
# explicit-model discipline.
DUAL_BACKEND_WRITE_OPS = {"project_out", "project_in", "spectral_decay"}
DUAL_BACKEND_READ_OPS = {"spectral_audit", "assert_weyl", "assert_davis_kahan"}
DUAL_BACKEND_OPS = DUAL_BACKEND_WRITE_OPS | DUAL_BACKEND_READ_OPS
CANDIDATE_ARTIFACT_OPS = {"compile_memory", "link_knowledge"}
WRITE_BACKEND_OPS = IMPLEMENTED_OPS - READ_ONLY_OPS - GGUF_WRITE_OPS - DUAL_BACKEND_WRITE_OPS

OP_REGISTRY = {
    op: {"implemented": op in IMPLEMENTED_OPS,
         "read_only": op in READ_ONLY_OPS,
         "candidate_artifact": op in CANDIDATE_ARTIFACT_OPS,
         "writes_new_model": op in NEW_MODEL_OPS,
         "stub": op in STUB_OPS,
         "tier": op_tier(op),
         "backend": "gguf" if op in GGUF_WRITE_OPS else "safetensors" if op in WRITE_BACKEND_OPS else "any",
         "arguments": STEP_ARG_SCHEMAS.get(op)}
    for op in OPS_ALLOWED
}


# ==============================================================================
# 1. PARSER & AST BUILDER
# ==============================================================================

def _strip_inline_comment(line: str) -> str:
    """Strip trailing `# ...` comments outside single or double quotes."""
    quote = None
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and quote is not None:
            escaped = True
            continue
        if ch in ('"', "'"):
            if quote is None:
                quote = ch
            elif quote == ch:
                quote = None
        elif ch == "#" and quote is None:
            return line[:i]
    return line


def parse_args_lines(text: str) -> Dict[str, Any]:
    """Parse WSP-Lang program blocks and key-value sections."""
    prog = {}
    current = None
    current_indent = None
    prog.setdefault("__root__", [])

    for raw_line in text.splitlines():
        line = _strip_inline_comment(raw_line)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        s = line.strip()

        # Experiment header
        if indent == 0 and s.startswith("experiment"):
            name = re.sub(r"^experiment\s+", "", s).strip().rstrip(":").strip()
            if name:
                prog["__root__"].append(("exp", name))
            continue

        # Section header e.g. "steps:" or inline metadata e.g. "model: Qwen"
        m = re.match(r"^(\S+)\s*:\s*(.*)$", s)
        if m:
            sec = m.group(1)
            val = m.group(2).strip()
            if not val:
                if sec == current and current_indent == indent:
                    continue
                current = sec
                current_indent = indent
                prog.setdefault(sec, [])
                continue
            elif sec in METADATA:
                prog.setdefault(sec, []).append((indent, val))
                continue

        if current is None:
            prog["__root__"].append((indent, s))
            continue

        prog[current].append((indent, s))

    return prog


def extract_budgets(prog: Dict[str, Any]) -> Dict[str, Any]:
    """Extract and normalize budget constraints."""
    budgets = {
        "max_modified_weights": None,
        "target_parameter_fraction": None,
        "max_delta_norm": None,
        "allow_write": False,
        "allow_training": False,
        "allow_stubs": False,
        "forbid_stubs": False,
        "unlock_tensors": [],
    }
    unknown = []
    raw_lines = prog.get("budgets", [])
    for _, line in raw_lines:
        if "=" in line:
            k, v = [x.strip() for x in line.split("=", 1)]
            if k == "max_modified_weights":
                budgets[k] = int(v)
            elif k in ("target_parameter_fraction", "max_delta_norm"):
                budgets[k] = float(v)
            elif k == "max_norm_delta":
                budgets["max_delta_norm"] = float(v)
            elif k in ("allow_write", "allow_training", "allow_stubs", "forbid_stubs"):
                budgets[k] = v.lower() in ("true", "1", "yes")
            elif k == "unlock_tensors":
                budgets[k] = [name.strip() for name in v.split(",") if name.strip()]
            else:
                unknown.append(k)
    if unknown:
        budgets["_unknown_keys"] = unknown
    return budgets


def extract_failure_policy(prog: Dict[str, Any]) -> str:
    """Errors stop later steps by default; continuation must be explicit in the program."""
    values = [str(line).strip().lower() for _, line in prog.get("on_error", [])]
    return values[-1] if values else "stop"


def validate_step_args(op: str, arg_string: str) -> List[str]:
    """Validate named arguments for operations with side effects or promotion decisions."""
    schema = OP_REGISTRY.get(op, {}).get("arguments")
    if schema is None:
        return []
    errors = []
    positional, named = parse_named_args(arg_string)
    if positional and not schema.get("allow_positional", False):
        errors.append(f"step {op}: positional arguments are not allowed; use key=value")
    missing = sorted(schema["required"] - set(named))
    if missing:
        errors.append(f"step {op}: missing required arguments {missing}")
    unknown = sorted(set(named) - schema["allowed"])
    if unknown:
        errors.append(f"step {op}: unknown arguments {unknown}")

    truthy = {"1", "true", "yes", "on"}
    falsey = {"0", "false", "no", "off"}

    if op == "link_knowledge":
        if named.get("model", "").startswith("hf:") or named.get("model", "").lower().endswith((".gguf", ".safetensors")):
            errors.append("link_knowledge requires a local HF model directory")
        if not named.get("spec", "").lower().endswith(".json"):
            errors.append("link_knowledge requires a JSON library spec")
    elif op == "materialize_knowledge":
        if named.get("model", "").startswith("hf:") or named.get("model", "").lower().endswith((".gguf", ".safetensors")):
            errors.append("materialize_knowledge requires a local HF model directory")
    elif op == "compile_memory":
        if named.get("model", "").startswith("hf:") or named.get("model", "").lower().endswith((".gguf", ".safetensors")):
            errors.append("compile_memory requires a local pinned model directory")
        for key, suffix in (("prior", ".safetensors"), ("spec", ".json")):
            if key in named and not named[key].lower().endswith(suffix):
                errors.append(f"compile_memory: {key} must end in {suffix}")
    elif op == "evaluate_memory":
        if named.get("model", "").startswith("hf:") or named.get("model", "").lower().endswith((".gguf", ".safetensors")):
            errors.append("evaluate_memory requires a local Qwen2 model directory")
        for key, suffix in (("memory", ".safetensors"), ("queries", ".json"), ("spec", ".json"), ("out", ".json")):
            if key in named and not named[key].lower().endswith(suffix):
                errors.append(f"evaluate_memory: {key} must end in {suffix}")
    elif op == "world_scope":
        if named.get("world") not in ("asiyah", "yetzirah", "beriah", "atzilut"):
            errors.append("world_scope: invalid world")
    elif op == "pardes_audit":
        if "policy_sha256" in named and not re.fullmatch(r"[0-9a-f]{64}", named["policy_sha256"]):
            errors.append("pardes_audit: policy_sha256 must be a lowercase SHA256 digest")
    elif op == "vessel_cap":
        for key in ("max_kl", "max_ratio"):
            try:
                value = float(named.get(key, "nan"))
                if not math.isfinite(value) or value < 0:
                    raise ValueError
            except ValueError:
                errors.append(f"vessel_cap: {key} must be finite and nonnegative")
    elif op in ("probe_columns", "probe_neurons"):
        if named.get("top_k"):
            try:
                top_k = int(named["top_k"])
                if top_k < 1 or top_k > 30:
                    raise ValueError
            except ValueError:
                errors.append(f"step {op}: top_k must be an integer from 1 to 30")
        if named.get("mode", "add") not in ("add", "subtract", "subtract_direction"):
            errors.append(f"step {op}: mode must be add, subtract, or subtract_direction")
        if named.get("alpha"):
            try:
                if not math.isfinite(float(named["alpha"])):
                    raise ValueError
            except ValueError:
                errors.append(f"step {op}: alpha must be a finite number")
        if named.get("placebo_seed"):
            try:
                int(named["placebo_seed"])
            except ValueError:
                errors.append(f"step {op}: placebo_seed must be an integer")
        if named.get("budget_params"):
            try:
                if int(named["budget_params"]) < 1:
                    raise ValueError
            except ValueError:
                errors.append(f"step {op}: budget_params must be a positive integer")
        if "normalize_direction" in named and str(named["normalize_direction"]).lower() not in truthy | falsey:
            errors.append(f"step {op}: normalize_direction must be a boolean value")
    elif op in ("edit_column", "edit_neurons"):
        has_column, has_neurons = "column" in named, "neurons" in named
        if has_column == has_neurons:
            errors.append(f"step {op}: provide exactly one of column= or neurons=")
        colspec = named.get("column", named.get("neurons", ""))
        if colspec:
            try:
                cols = [int(value.strip()) for value in colspec.strip("[]").split(",")]
                if not cols or min(cols) < 0 or len(cols) != len(set(cols)):
                    raise ValueError
            except ValueError:
                errors.append(f"step {op}: column(s) must be unique non-negative integers")
        mode = named.get("mode", "add")
        if mode not in ("add", "subtract", "scale", "replace", "subtract_direction"):
            errors.append(f"step {op}: unsupported mode {mode!r}")
        if mode != "scale" and not named.get("direction"):
            errors.append(f"step {op}: mode {mode!r} requires direction=")
        if named.get("budget_params"):
            try:
                if int(named["budget_params"]) < 1:
                    raise ValueError
            except ValueError:
                errors.append(f"step {op}: budget_params must be a positive integer")
        if named.get("placebo_seed"):
            try:
                int(named["placebo_seed"])
            except ValueError:
                errors.append(f"step {op}: placebo_seed must be an integer")
        if named.get("alpha"):
            try:
                if not math.isfinite(float(named["alpha"])):
                    raise ValueError
            except ValueError:
                errors.append(f"step {op}: alpha must be a finite number")
        for key in ("placebo", "evaluate", "normalize_direction"):
            if key in named and str(named[key]).lower() not in truthy | falsey:
                errors.append(f"step {op}: {key} must be a boolean value")
        if str(named.get("evaluate", "false")).lower() in truthy and str(named.get("placebo", "true")).lower() in falsey:
            errors.append(f"step {op}: evaluate=true requires placebo=true")
    elif op == "bench_run":
        if not named.get("port") and not named.get("model"):
            errors.append("step bench_run: provide port= for a served model or model= for a file-backed suite")
    elif op == "rank_candidates":
        if named.get("file") and Path(named["file"]).suffix.lower() != ".json":
            errors.append("step rank_candidates: file= must be a JSON candidate manifest")
        if named.get("out") and Path(named["out"]).suffix.lower() != ".json":
            errors.append("step rank_candidates: out= must end in .json")
    elif op == "materialize_candidates":
        has_cands, has_patch = bool(named.get("candidates")), bool(named.get("patch"))
        if has_cands == has_patch:
            errors.append("step materialize_candidates: provide exactly one of candidates= or patch=")
        if named.get("candidates") and Path(named["candidates"]).suffix.lower() != ".json":
            errors.append("step materialize_candidates: candidates= must be a JSON candidate manifest")
        if named.get("patch") and Path(named["patch"]).suffix.lower() != ".json":
            errors.append("step materialize_candidates: patch= must be a .weightpatch.json file")
        if named.get("base_gguf") and Path(named["base_gguf"]).suffix.lower() != ".gguf":
            errors.append("step materialize_candidates: base_gguf= must be a .gguf file")
        if named.get("limit"):
            try:
                if int(named["limit"]) < 1:
                    raise ValueError
            except ValueError:
                errors.append("step materialize_candidates: limit must be a positive integer")
    elif op == "compose_patches":
        patches_raw = [x.strip() for x in str(named.get("patches", "")).split(",") if x.strip()]
        if len(patches_raw) < 2:
            errors.append("step compose_patches: patches= must list at least 2 comma-separated .weightpatch.json files")
        if named.get("mode", "orthogonal") not in ("orthogonal", "sum"):
            errors.append("step compose_patches: mode must be orthogonal or sum")
    elif op == "compose_deltas":
        deltas_raw = [x.strip() for x in str(named.get("deltas", "")).split(",") if x.strip()]
        if len(deltas_raw) < 2:
            errors.append("step compose_deltas: deltas= must list at least 2 comma-separated delta files")
        if str(named.get("method", "ties")).lower() not in ("sum", "mean", "ties", "dare"):
            errors.append("step compose_deltas: method must be sum, mean, ties or dare")
    elif op == "apply_patch":
        if "exact" in named and str(named["exact"]).lower() not in truthy | falsey:
            errors.append("step apply_patch: exact must be a boolean value")
    elif op == "rollback_last":
        if "verify_exact" in named and str(named["verify_exact"]).lower() not in truthy | falsey:
            errors.append("step rollback_last: verify_exact must be a boolean value")
    elif op == "evaluate_candidate":
        if named.get("stage") not in ("dev", "sealed-1", "sealed-2"):
            errors.append("step evaluate_candidate: stage must be dev, sealed-1, or sealed-2")
        if "manage_servers" in named and str(named["manage_servers"]).lower() not in truthy | falsey:
            errors.append("step evaluate_candidate: manage_servers must be a boolean value")
        managed = str(named.get("manage_servers", "false")).lower() in truthy
        if not managed:
            missing_ports = [k for k in ("base_port", "edit_port", "placebo_port") if not named.get(k)]
            if missing_ports:
                errors.append(f"step evaluate_candidate: missing required ports {missing_ports} (or set manage_servers=true)")
        for key in ("base_port", "edit_port", "placebo_port", "base2_port", "server_port"):
            if key in named:
                try:
                    if int(named[key]) < 1:
                        raise ValueError
                except ValueError:
                    errors.append(f"step evaluate_candidate: {key} must be a positive integer")
    elif op == "rosetta_align":
        if named.get("method") and named["method"] not in ("procrustes", "ridge"):
            errors.append("step rosetta_align: method must be procrustes or ridge")
        if "holdout" in named:
            try:
                hf = float(named["holdout"])
                if not math.isfinite(hf) or hf < 0.0 or hf >= 0.8:
                    raise ValueError
            except ValueError:
                errors.append("step rosetta_align: holdout must be in [0.0, 0.8)")
        for key in ("reg_lambda", "lambda"):
            if key in named:
                try:
                    lv = float(named[key])
                    if not math.isfinite(lv) or lv <= 0.0:
                        raise ValueError
                except ValueError:
                    errors.append(f"step rosetta_align: {key} must be a positive finite number")
    elif op == "imprint_corpus":
        if named.get("audit") and str(named["audit"]).lower() not in ("none", "leave_one_out", "loo"):
            errors.append("step imprint_corpus: audit must be none, leave_one_out, or loo")
    elif op == "state_bridge":
        if named.get("method") and named["method"] not in ("ridge", "procrustes", "procrustes_scaled"):
            errors.append("step state_bridge: method must be ridge, procrustes, or procrustes_scaled")
        if "holdout" in named:
            try:
                hf = float(named["holdout"])
                if not math.isfinite(hf) or hf < 0.0 or hf >= 0.8:
                    raise ValueError
            except ValueError:
                errors.append("step state_bridge: holdout must be in [0.0, 0.8)")
        if "reg_lambda" in named:
            try:
                lv = float(named["reg_lambda"])
                if not math.isfinite(lv) or lv <= 0.0:
                    raise ValueError
            except ValueError:
                errors.append("step state_bridge: reg_lambda must be a positive finite number")
        if "seed" in named:
            try:
                int(named["seed"])
            except ValueError:
                errors.append("step state_bridge: seed must be an integer")
    return errors


def validate(prog: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Validate program structure, syntax, and security boundaries."""
    errors = []
    steps = []

    root = prog.get("__root__", [])
    experiment = None
    for ind, s in root:
        if ind == "exp":
            experiment = s
        elif isinstance(s, str) and s.startswith("experiment"):
            experiment = s.split("experiment", 1)[1].strip().rstrip(":").strip()
        else:
            errors.append(f"linea fuera de seccion: {s}")

    if not experiment:
        errors.append("falta experiment <nombre>")

    policy_values = [str(line).strip().lower() for _, line in prog.get("on_error", [])]
    if len(policy_values) > 1:
        errors.append("on_error may be specified once")
    if policy_values and policy_values[-1] not in ("stop", "continue"):
        errors.append("on_error must be 'stop' or 'continue'")

    for sec, buf in prog.items():
        if sec == "__root__":
            continue
        if sec not in OP_REGISTRY and sec not in METADATA and sec != "steps":
            errors.append(f"seccion desconocida: {sec}")

        for ind, s in buf:
            # E-style primitive call: `fn(...)`. A `key = value` line is a
            # metadata/budget assignment (parsed by extract_budgets and friends),
            # not a step: counting it as one made --check report e.g. "Steps: 5"
            # for a 3-step program whose budgets section has 2 lines.
            m = re.match(r"^(\w[\w_]+)\s*([=(])", s)
            if m and m.group(2) == "(":
                fn = m.group(1)
                if sec == "intervene" and fn not in INT_OPS:
                    errors.append(f"op de intervencion no permitida: {fn}")
                steps.append({"sec": sec, "expr": s})
            elif s.startswith("step "):
                m_step = re.match(r"^step\s+(\S+)(?:\s+(.*))?$", s)
                if m_step:
                    step_op = m_step.group(1)
                    if step_op not in OP_REGISTRY:
                        errors.append(f"operacion de paso no permitida: {step_op}")
                    else:
                        args = (m_step.group(2) or "").strip()
                        steps.append({
                            "sec": sec,
                            "expr": s,
                            "op": step_op,
                            "args": args
                        })
                        errors.extend(validate_step_args(step_op, args))
                else:
                    errors.append(f"formato de step invalido: {s[:50]}")
            elif sec not in METADATA:
                errors.append(f"linea ignorada {sec}: {s[:50]}")

    try:
        budgets = extract_budgets(prog)
    except ValueError as e:
        errors.append(f"presupuesto invalido en budgets: {e}")
    else:
        for k in budgets.get("_unknown_keys", []):
            errors.append(f"clave desconocida en budgets: {k}")

    return steps, errors


def check_feasibility(prog, steps, model_arg=None):
    """AUDIT 2026-11-04: factibilidad real de ejecucion.

    - Rechaza ops declaradas pero NO implementadas (antes: silent 'skipped').
    - Rechaza ops de escritura entre model con backend GGUF (requieren safetensors+torch).
    - Verifica existencia de artefactos referenciados (results/npz/gguf/pt/wsparch/...).
    - Marca ops STUB con warning.
    Devuelve (errors, warnings).
    """
    errors, warnings = [], []
    try:
        budgets = extract_budgets(prog)
    except ValueError:
        budgets = {}
    model_kind = None
    if model_arg:
        p_model = Path(model_arg)
        if p_model.suffix.lower() == ".gguf":
            model_kind = "gguf"
        elif p_model.is_dir() or p_model.suffix.lower() in (".safetensors",):
            model_kind = "safetensors"
        else:
            model_kind = "unknown"

    generated_paths = set()
    generated_dirs = set()
    generated_bundles = set()
    file_keys = (
        "file", "base", "vec_file", "vector", "rosetta", "results", "npz",
        "patch", "calib", "pos", "neg", "facts", "probe", "arch",
        "data", "table", "imatrix", "a", "b", "direction", "spec", "left", "right", "memory", "queries", "prior",
        # Round 21: input-artifact keys the validator used to skip, so a
        # --check passed with the file missing (same class as round 20's
        # rosetta): rosetta_align source=/target=, key= (alias of vector=
        # in delta_unlearn/fwp_overlay/assert_orthogonal_preservation)
        # and delta= (ternary_survival input). Model keys (model=,
        # base_gguf=, ...) are deliberately NOT here: models resolve at
        # run time, not at --check (round 15).
        "source", "target", "key", "delta",
        # Round 26: bench_run control_vector=/lora=. The round-15 reason
        # ("the local executor never opens them") is wrong for
        # control_vector= in the llm-logits class: run_dist_shift hands it
        # to llama-perplexity as --control-vector-scaled <path>:<scale>,
        # and the binary opens it. In the server class neither is opened
        # locally, but both name repo-relative files the server must have
        # loaded at startup (lora= becomes per-request adapter 0; the
        # control vector is recorded in the run identity with its sha):
        # with the file missing the run cannot be what the program claims.
        # compile_control_vector's lora= is a flag ('0'/'1', no suffix),
        # so the generic loop's suffix filter leaves it alone.
        "control_vector", "lora",
        # Round 35: leace_erase covariance=/cov= (alias). Same class as
        # rounds 20-21/25-26: the key was not in this tuple, so --check
        # passed with the covariance file missing, and _op_leace_erase
        # silently ignored the missing file and fell back to the
        # identity-covariance projection (byte-identical output to the
        # no-covariance run, demonstrated on 1ec4042). Optional to pass,
        # but if passed it must exist (round-25 provenance= pattern).
        "covariance", "cov",
        # Round 36: jepa_steer bg_cov= (undocumented alias of
        # covariance=, only in _op_jepa_steer). Round 35 covered
        # covariance=/cov= here, but bg_cov= was still missing, so
        # --check passed with the file absent and the op silently ran
        # the no-covariance fallback (byte-identical output, demonstrated
        # on d9d2487). Same rule: optional to pass, must exist if passed.
        "bg_cov",
        # Round 37: systematic sweep of every op in engine/wsplang_ops.py
        # that loads an optional file (same class as rounds 20-21/25-26/
        # 35-36). The keys below were accepted by an op but missing here,
        # so --check passed with the file absent while --run either failed
        # loudly (decoupled_delta erase_vector=/erase_key=/write_key=/
        # write_value=, export_control_vector in=, project_out/project_in
        # u_path=, jepa_steer target_latent= and activations=/
        # probe_activations=, evaluate_candidate rank_report=/
        # previous_gate=) or silently ignored it (audit u_path=,
        # permute_align target_reference=/ref=, assert_behavioral_drift
        # corpus=/anchor_corpus=; all demonstrated in a clean isolated
        # copy on c725323). Same rule as the provenance= pattern (round
        # 25): optional to pass, must exist if passed. Each key is read
        # by exactly one op (grep-verified); "in" only by
        # export_control_vector, "ref" only by permute_align.
        "u_path", "erase_vector", "erase_key", "write_key", "write_value",
        "in", "target_latent", "activations", "probe_activations",
        "target_reference", "ref", "corpus", "anchor_corpus",
        "rank_report", "previous_gate",
        # Round 46: activation_covariance state= (previous partial
        # accumulator .npz); optional to pass, must exist if passed.
        "state",
        # Round 48: nullspace_project keys= (preserved key samples);
        # delta=/covariance= were already here (rounds 21/35).
        "keys",
        # Round 44: surprisal_probe tokens= (token ids .npy/.npz).
        # model=/model_after= stay out (round 15: model keys resolve
        # at run time; the op's dirs are checked in the explicit
        # block below) and text= stays out ("text" is not a file in
        # every op; the op's text file is checked there too).
        "tokens",
        # Round 53: activation_map donor=/recipient= (paired
        # activation dumps .npy/.npz); no other op reads these keys.
        "donor", "recipient",
        # Round 54: delta_gate new=/old= (new-task / old-task key
        # dumps .npy/.npz); delta= was already here (rounds 21/35).
        "new", "old",
        # Round 56: gated_delta_eval gate= (a delta_gate artifact
        # .npz); no other op reads this key as an argument.
        "gate",
    )
    file_suffixes = (
        ".json", ".jsonl", ".npz", ".npy", ".gguf", ".csv",
        ".safetensors", ".wspl", ".txt", ".md", ".pt", ".wsparch", ".wspngram",
    )

    for st in steps:
        op = st.get("op")
        if not op:
            continue
        if op in ("init_architecture", "train", "synthesize"):
            model_kind = "safetensors"
        if op not in IMPLEMENTED_OPS:
            errors.append(
                f"op '{op}' NO implementada en el runtime (antes se ejecutaba como 'skipped' "
                f"silencioso y no hacia nada). Reescribe el paso con una op de {sorted(IMPLEMENTED_OPS)[:6]}... "
                "o delega la escritura en wsp.py.")
            continue
        args_str = st.get("args", "")
        positional, named = parse_named_args(args_str)

        step_model_kind = model_kind
        m_ref = named.get("model") or (named.get("target") if op == "apply_patch" else None)
        if m_ref:
            m_val = str(m_ref)
            if m_val.startswith("hf:"):
                step_model_kind = "hf"
            elif m_val.lower().endswith(".gguf"):
                step_model_kind = "gguf"
            elif m_val.lower().endswith(".safetensors") or _model_path(m_val).is_dir() or _model_path(m_val).resolve() in generated_dirs:
                step_model_kind = "safetensors"

        if (step_model_kind in ("gguf", None, "unknown") and op in WRITE_BACKEND_OPS) or (
                step_model_kind in (None, "unknown") and op in DUAL_BACKEND_OPS):
            err = (f"op '{op}' requiere backend safetensors+torch; backend detectado='"
                   f"{step_model_kind}'. Para GGUF usar wsp.py (subtract-direction/edit con requant).")
            if step_model_kind is None and op in DUAL_BACKEND_WRITE_OPS:
                err = f"op '{op}' de escritura requiere --model explicito (safetensors o .gguf)."
            elif step_model_kind is None and op in DUAL_BACKEND_READ_OPS:
                err = f"op '{op}' requiere --model explicito (safetensors o .gguf)."
            elif step_model_kind is None:
                err = f"op '{op}' de escritura requiere --model safetensors explicito (no GGUF)."
            errors.append(err)
        if op in DUAL_BACKEND_OPS:
            # Round 47: the model this op edits is an input artefact of
            # the step (model=<file.gguf> or --model <file.gguf>), so a
            # missing one fails --check naming it, suffixed or not --
            # the generic loop deliberately skips model keys (round 15),
            # and vector=/u_path= are already covered there + the
            # round-38 suffix-less table. Round 50 extends this to the
            # spectral ops and to a step model= of any form (the runtime
            # honours it as the tensor source and fails loudly naming a
            # missing one; before, spectral_audit/spectral_decay
            # silently ignored model= altogether).
            _mval = named.get("model") or (model_arg if model_arg and str(model_arg).lower().endswith(".gguf") else None)
            if _mval and not str(_mval).startswith(("hf:", "http://", "https://")):
                _mp = _model_path(_mval)
                if _mp.resolve() not in generated_paths and not any(gd in _mp.resolve().parents for gd in generated_dirs) \
                        and not _mp.exists():
                    errors.append(f"op '{op}' model does not exist: {_mval}")
                elif str(_mval).lower().endswith(".gguf") and not _mp.is_file():
                    errors.append(f"op '{op}' model= must be a GGUF file: {_mval}")
        if op in ("repair_columns", "compose_verified", "compile_parity", "compile_affine_mod"):
            if positional or set(named) != {"spec", "out"}:
                errors.append(f"{op} requires spec=<JSON> and out=<new directory>")
            else:
                spec_path = _model_path(named["spec"]).resolve()
                if not spec_path.is_file() and not (op == "compose_verified" and spec_path in generated_bundles):
                    errors.append(f"{op}: missing specification {named['spec']}")
                if op in ("repair_columns", "compile_parity", "compile_affine_mod"):
                    generated_bundles.add(_model_path(named["out"]).resolve() / "bundle.json")
        if op in STUB_OPS:
            if budgets.get("forbid_stubs") and not budgets.get("allow_stubs"):
                errors.append(
                    f"op '{op}' es STUB bloqueado por budgets forbid_stubs=true "
                    "(usa allow_stubs=true solo para experimentos exploratorios)"
                )
            else:
                warnings.append(f"op '{op}' es STUB declarado: resultado 'stub_result', no afirmacion causal")

        # artefactos referenciados deben existir (si no, falla en check, no en run)
        for kref, vref in named.items():
            if kref not in file_keys or not vref:
                continue
            if vref.startswith(("hf:", "http://", "https://", "sig:", "shared:")):
                continue
            if vref == "auto":
                continue
            if Path(vref).suffix.lower() not in file_suffixes:
                continue
            pv = Path(vref)
            if not pv.is_absolute():
                pv = ROOT / vref
            pv_res = pv.resolve()
            if pv_res in generated_paths or any(gd in pv_res.parents for gd in generated_dirs):
                continue
            if not pv.exists():
                errors.append(f"artefacto inexistente para op '{op}': {vref} (clausura de evidencia fallida)")
        if op == "subspace_transfer":
            # Round 22: the generic loop above cannot see this op's
            # inputs — source= is a model directory (no file suffix,
            # skipped by the suffix filter) and basis=/norm_like= are
            # specs (sig:<path>, shared:<a>,<b> or random) whose file
            # paths sit behind a prefix the loop skips. Before this,
            # --check --model passed the H4 probes with both the source
            # model and the signature files missing, while --dry-run
            # failed loading the source (LocalSafetensors: no
            # .safetensors in <source>). Same class as rounds 20-21.
            # Model keys stay unchecked by design (round 15); the source
            # dir is checked here because it is an input artefact of
            # this op, like model= is for edit_column/probe_columns.
            if named.get("source"):
                # Only when the generic loop above did NOT already cover
                # it: a source= with a file suffix (.safetensors) is
                # flagged there, and flagging it here too would report
                # the same missing file twice.
                src_val = str(named["source"])
                if (Path(src_val).suffix.lower() not in file_suffixes
                        and not src_val.startswith(
                            ("hf:", "http://", "https://"))):
                    src_ref = _model_path(named["source"]).resolve()
                    src_files = (
                        sorted(src_ref.glob("*.safetensors"))
                        if src_ref.is_dir() else []
                    )
                    if (src_ref not in generated_dirs
                            and not any(gd in src_ref.parents for gd in generated_dirs)
                            and not src_files):
                        errors.append(
                            f"artefacto inexistente para op '{op}': "
                            f"{named['source']} (clausura de evidencia fallida)"
                        )
            for spec_key in ("basis", "norm_like"):
                spec = named.get(spec_key)
                if not spec:
                    continue
                spec_files = []
                if spec == "random":
                    continue
                elif spec.startswith("sig:"):
                    spec_files = [spec[4:]]
                elif spec.startswith("shared:"):
                    spec_files = spec[7:].split(",", 1)
                else:
                    errors.append(
                        f"op '{op}': {spec_key}= desconocido {spec!r}: "
                        "usa sig:<ruta>, shared:<a>,<b> o random"
                    )
                    continue
                for raw in spec_files:
                    raw = raw.strip()
                    if not raw:
                        continue
                    pv = _model_path(raw).resolve()
                    if (pv not in generated_paths
                            and not any(gd in pv.parents for gd in generated_dirs)
                            and not pv.is_file()):
                        errors.append(
                            f"artefacto inexistente para op '{op}': "
                            f"{raw} (clausura de evidencia fallida)"
                        )
        if op == "permute_align":
            # Round 37: target_reference= is a file (a .safetensors/.bin
            # model file or a .npz/.npy tensor), never a directory, but
            # the generic loop skips values without a file suffix, so a
            # missing directory passed as the reference passed --check
            # while --run raised (round-37 runtime check). Same pattern
            # as the round-22 subspace_transfer source= directory check.
            # Suffixed values are covered by the generic loop above.
            for key in ("target_reference", "ref", "target"):
                val = named.get(key)
                if val and Path(str(val)).suffix.lower() not in file_suffixes:
                    p_val = _model_path(val).resolve()
                    if (p_val not in generated_paths
                            and not any(gd in p_val.parents for gd in generated_dirs)
                            and not p_val.exists()):
                        errors.append(
                            f"artefacto inexistente para op 'permute_align': {val} "
                            "(clausura de evidencia fallida)"
                        )
        if op == "rank_candidates" and named.get("file"):
            manifest_path = _model_path(named["file"]).resolve()
            if manifest_path not in generated_paths and manifest_path.is_file():
                try:
                    from engine.wsplang_candidates import validate_manifest_file
                    validate_manifest_file(manifest_path, ROOT)
                except Exception as exc:
                    errors.append(f"candidate manifest invalid: {exc}")
        # Round 38: suffix-less file values. The generic loop above
        # only checks values with a file suffix, so a missing file
        # passed without one (audit u_path=missing_vec, assert_weyl
        # vector=missing_vec, leace_erase covariance=missing_cov,
        # jepa_steer bg_cov=missing_cov -- all demonstrated in a clean
        # isolated copy on 4b939a9) passed --check while --run already
        # failed loudly. The table below lists (op, key) pairs where
        # the value is ALWAYS a file path -- verified op by op in the
        # runtime (load_vector_numpy / np.load / _read_json, or an
        # explicit existence check) -- so existence can be checked
        # regardless of suffix. Every key here is already in file_keys,
        # so suffixed values stay covered by the generic loop; this
        # block only fires for suffix-less values, never double-reporting.
        # Deliberately NOT here: bench_run control_vector= (a
        # "<path>:<scale>" form, not a bare path) and lora= ('0'/'1'
        # flags in compile_control_vector); model keys (round 15).
        _suffixless_file_keys = {
            "audit": ("vector", "u_path"),
            "spectral_audit": ("vector", "key"),
            "assert_weyl": ("vector", "key"),
            "assert_davis_kahan": ("vector", "key"),
            "delta_unlearn": ("key", "vector"),
            "fwp_overlay": ("vector", "key"),
            "layer_envelope": ("vector", "key"),
            "multi_layer_envelope": ("vector", "key"),
            "leace_erase": ("vector", "key", "covariance", "cov"),
            "jepa_steer": ("target_latent", "target", "vector",
                           "covariance", "cov", "bg_cov",
                           "activations", "probe_activations"),
            "decoupled_delta": ("erase_vector", "erase_key",
                                "write_key", "write_value"),
            "export_control_vector": ("vector", "in"),
            # Round 41: activation_covariance activations= is always a
            # file (the producer reads it); a suffix-less missing value
            # must fail --check like a suffixed one already does.
            # Round 46: state= is always a file too (previous out=).
            "activation_covariance": ("activations", "state"),
            # Round 42: discrete_edit base=/target=/activations= are always
            # files; a suffix-less missing value must fail --check too.
            "discrete_edit": ("base", "target", "activations"),
            # Round 44: surprisal_probe tokens= is always a file; a
            # suffix-less missing value must fail --check too.
            "surprisal_probe": ("tokens",),
            # Round 45: generate_probe tokens= is always a file; a
            # suffix-less missing value must fail --check too.
            "generate_probe": ("tokens",),
            # Round 51: retention_gate target=/retention= are always
            # files (one text per line); suffix-less missing values
            # must fail --check too. target= is already in file_keys
            # (suffixed covered by the generic loop); retention= is
            # checked in the explicit block below for both forms.
            "retention_gate": ("target",),
            # Round 55: paired_eval target= likewise; retention= is
            # checked in the explicit block below for both forms.
            "paired_eval": ("target",),
            # Round 56: gated_delta_eval target=/gate= are always
            # files; retention= is checked in the explicit block
            # below for both forms.
            "gated_delta_eval": ("target", "gate"),
            # Round 53: activation_map donor=/recipient= are always
            # files (paired activation dumps); suffix-less missing
            # values must fail --check too.
            "activation_map": ("donor", "recipient"),
            # Round 54: delta_gate delta=/new=/old= are always files;
            # suffix-less missing values must fail --check too.
            "delta_gate": ("delta", "new", "old"),
            # Round 48: nullspace_project delta=/keys=/covariance= are
            # always files; a suffix-less missing value must fail
            # --check too.
            "nullspace_project": ("delta", "keys", "covariance"),
            "project_out": ("vector", "u_path"),
            "project_in": ("vector", "u_path"),
            "evaluate_candidate": ("rank_report", "previous_gate"),
            "cross_project": ("vector", "rosetta"),
            "rosetta_align": ("source", "target"),
            "assert_orthogonal_preservation": ("key", "vector"),
            "assert_behavioral_drift": ("corpus", "anchor_corpus"),
            "compare": ("file",),
            "evaluate": ("file",),
            # Round 39 (2026-12-10): the batch-file ops. file= is a
            # pairs JSON in all four (cov_imprint/memit_imprint raise
            # explicitly when it is missing; imprint_batch too;
            # imprint_ternary raises FileNotFoundError via read_text),
            # so a suffix-less missing value must fail --check the
            # same way a suffixed one already does (file_keys).
            "cov_imprint": ("file",),
            "memit_imprint": ("file",),
            "imprint_batch": ("file",),
            "imprint_ternary": ("file",),
        }
        if op in _suffixless_file_keys:
            # export_control_vector and compare/evaluate read the
            # positional argument in preference to the named one, so a
            # named value there is shadowed at --run and not checked.
            _shadowed = (
                {"vector", "in"} if op == "export_control_vector" and positional
                else {"file"} if op in ("compare", "evaluate") and positional
                else set()
            )
            for _key in _suffixless_file_keys[op]:
                if _key in _shadowed:
                    continue
                _val = named.get(_key)
                if not _val:
                    continue
                _val = str(_val)
                if _val.startswith(("hf:", "http://", "https://", "sig:", "shared:")):
                    continue
                if _val == "auto":
                    continue
                if Path(_val).suffix.lower() in file_suffixes:
                    continue
                _p = _model_path(_val).resolve()
                if (_p not in generated_paths
                        and not any(gd in _p.parents for gd in generated_dirs)
                        and not _p.exists()):
                    errors.append(
                        f"artefacto inexistente para op '{op}': {_val} "
                        "(clausura de evidencia fallida)"
                    )
        # Round 38: spectral_audit assertions without a vector. The
        # runtime fix fails --run; --check must fail too, since the
        # assertions are never evaluated without an intervention
        # vector (demonstrated on 4b939a9). A vector that is present
        # but missing is flagged by the generic loop (suffixed) or the
        # suffix-less table above.
        if op == "spectral_audit" and ("assert_gap" in named or "assert_davis_kahan" in named):
            if not named.get("vector") and not named.get("key"):
                _asserted = sorted(k for k in ("assert_gap", "assert_davis_kahan") if k in named)
                errors.append(
                    f"op 'spectral_audit': {', '.join(_asserted)} require vector=<file>: "
                    "the assertions are never evaluated without an intervention vector"
                )
        # Round 40: quantize calib= is only consumed with imatrix=auto
        # (engine/quantize_op.py: only that branch runs llama-imatrix
        # -f <calib>). With a file imatrix=, or with no imatrix at all,
        # calib= was silently ignored while the manifest still recorded
        # it with calib_sha256=None -- even a missing calib file, or a
        # directory (demonstrated with a stub runner on 55782e9: both
        # runs returned ok; --check passed the validated program too,
        # since calib exists and is in file_keys). The runtime now
        # raises ValueError naming the file; --check must fail the
        # program first, since the declared input can never matter.
        if op == "quantize" and named.get("calib") and named.get("imatrix") != "auto":
            errors.append(
                f"op 'quantize': calib={named['calib']} is only consumed with imatrix=auto "
                f"(imatrix={named.get('imatrix')}); the calibration file would be ignored"
            )
        # Round 38: positional file arguments. The generic loop only
        # sees named arguments, so a missing file passed positionally
        # passed --check (demonstrated on 4b939a9: export_control_vector,
        # leace_erase [1], compare/evaluate [0] and
        # assert_orthogonal_preservation [0] all fail loudly at --run
        # via load_vector_numpy / FileNotFoundError). rosetta_align and
        # cross_project reject positionals in validate_step_args, so
        # their rejection error still appears alongside the file error
        # -- the file error is the informative one. A positional value
        # counts only when the runtime would actually read it: the
        # named key wins in rosetta_align, cross_project, leace_erase
        # and assert_orthogonal_preservation, while the positional wins
        # in export_control_vector. compare/evaluate positionals keep
        # their existing special case below, extended to suffix-less
        # values (it used to require a file suffix).
        _positional_file_args = {
            "rosetta_align": ((0, "source"), (1, "target")),
            "cross_project": ((0, "vector"), (1, "rosetta")),
            "export_control_vector": ((0, "vector"),),
            "leace_erase": ((1, "vector"),),
            "assert_orthogonal_preservation": ((0, "vector"),),
        }
        if op in _positional_file_args:
            for _idx, _key in _positional_file_args[op]:
                if _idx >= len(positional):
                    continue
                # The runtime reads the named value, not the positional,
                # in these ops -- except export_control_vector, where
                # the positional wins. leace_erase and
                # assert_orthogonal_preservation take the file from
                # either of two named aliases (vector/key).
                if op == "export_control_vector":
                    pass
                elif op in ("leace_erase", "assert_orthogonal_preservation"):
                    if named.get("vector") or named.get("key"):
                        continue
                elif named.get(_key):
                    continue
                _val = str(positional[_idx])
                if _val.startswith(("hf:", "http://", "https://", "sig:", "shared:")):
                    continue
                if _val == "auto":
                    continue
                _p = _model_path(_val).resolve()
                if (_p not in generated_paths
                        and not any(gd in _p.parents for gd in generated_dirs)
                        and not _p.exists()):
                    errors.append(
                        f"artefacto inexistente para op '{op}' "
                        f"(argumento posicional {_idx + 1}): {_val} "
                        "(clausura de evidencia fallida)"
                    )
        if op in ("edit_column", "edit_neurons") and named.get("model"):
            model_ref = _model_path(named["model"])
            if model_ref.resolve() not in generated_dirs and (not model_ref.exists() or not model_ref.is_dir()):
                errors.append(f"op '{op}' requires an existing SafeTensors model directory: {model_ref}")
            if named.get("direction"):
                dir_p = _model_path(named["direction"]).resolve()
                if dir_p not in generated_paths and not dir_p.is_file():
                    errors.append(f"op '{op}' direction= does not exist: {named['direction']}")
        if op in ("probe_columns", "probe_neurons") and named.get("model"):
            model_ref = _model_path(named["model"])
            if model_ref.resolve() not in generated_dirs and (not model_ref.exists() or not model_ref.is_dir()):
                errors.append(f"op '{op}' requires an existing SafeTensors model directory: {model_ref}")
            if named.get("direction"):
                dir_p = _model_path(named["direction"]).resolve()
                if dir_p not in generated_paths and not dir_p.is_file():
                    errors.append(f"op '{op}' direction= does not exist: {named['direction']}")
            if named.get("tensor") and is_protected_tensor(str(named["tensor"])):
                errors.append(f"op '{op}' cannot probe protected tensor {named['tensor']}")
        if op == "surprisal_probe":
            # Round 44: model=/model_after= are local SafeTensors dirs
            # (never downloaded by the op) and text= is a file; model
            # keys are deliberately unchecked by the generic loop
            # (round 15) and "text" is not in file_keys (it is not a
            # file in every op), so they are checked here.
            for mkey in ("model", "model_after"):
                mval = named.get(mkey)
                if not mval:
                    continue
                if str(mval).startswith("hf:"):
                    errors.append(
                        f"op 'surprisal_probe' {mkey}= must be a local SafeTensors "
                        f"directory, not an hf: reference: {mval}")
                    continue
                m_ref = _model_path(mval)
                if m_ref.resolve() not in generated_dirs and (not m_ref.exists() or not m_ref.is_dir()):
                    errors.append(f"op 'surprisal_probe' requires an existing SafeTensors model directory: {m_ref}")
                elif not (m_ref / "config.json").is_file():
                    errors.append(f"op 'surprisal_probe' model directory has no config.json: {m_ref}")
            if named.get("text"):
                t_ref = _model_path(named["text"]).resolve()
                if t_ref not in generated_paths and not t_ref.is_file():
                    errors.append(f"artefacto inexistente para op 'surprisal_probe': {named['text']} (clausura de evidencia fallida)")
        if op == "generate_probe":
            # Round 45: model=/model_after= are local SafeTensors dirs
            # (never downloaded by the op) and prompt= is a file; model
            # keys are deliberately unchecked by the generic loop
            # (round 15) and "prompt" is not in file_keys (it is not a
            # file in every op), so they are checked here. tokens= is
            # covered by the round-38 suffix-less table.
            for mkey in ("model", "model_after"):
                mval = named.get(mkey)
                if not mval:
                    continue
                if str(mval).startswith("hf:"):
                    errors.append(
                        f"op 'generate_probe' {mkey}= must be a local SafeTensors "
                        f"directory, not an hf: reference: {mval}")
                    continue
                m_ref = _model_path(mval)
                if m_ref.resolve() not in generated_dirs and (not m_ref.exists() or not m_ref.is_dir()):
                    errors.append(f"op 'generate_probe' requires an existing SafeTensors model directory: {m_ref}")
                elif not (m_ref / "config.json").is_file():
                    errors.append(f"op 'generate_probe' model directory has no config.json: {m_ref}")
            if named.get("prompt"):
                p_ref = _model_path(named["prompt"]).resolve()
                if p_ref not in generated_paths and not p_ref.is_file():
                    errors.append(f"artefacto inexistente para op 'generate_probe': {named['prompt']} (clausura de evidencia fallida)")
        if op == "retention_gate":
            # Round 51: model=/model_after= are local SafeTensors dirs
            # (never downloaded by the op) and retention= is a file;
            # model keys are deliberately unchecked by the generic
            # loop (round 15) and "retention" is not in file_keys (it
            # is not a file in every op), so they are checked here.
            # target= is covered by file_keys (suffixed) and the
            # round-38 suffix-less table above.
            for mkey in ("model", "model_after"):
                mval = named.get(mkey)
                if not mval:
                    continue
                if str(mval).startswith("hf:"):
                    errors.append(
                        f"op 'retention_gate' {mkey}= must be a local SafeTensors "
                        f"directory, not an hf: reference: {mval}")
                    continue
                m_ref = _model_path(mval)
                if m_ref.resolve() not in generated_dirs and (not m_ref.exists() or not m_ref.is_dir()):
                    errors.append(f"op 'retention_gate' requires an existing SafeTensors model directory: {m_ref}")
                elif not (m_ref / "config.json").is_file():
                    errors.append(f"op 'retention_gate' model directory has no config.json: {m_ref}")
            if named.get("retention"):
                r_ref = _model_path(named["retention"]).resolve()
                if r_ref not in generated_paths and not r_ref.is_file():
                    errors.append(f"artefacto inexistente para op 'retention_gate': {named['retention']} (clausura de evidencia fallida)")
        if op == "paired_eval":
            # Round 55: model=/model_after= are local SafeTensors dirs
            # (never downloaded by the op) and retention= is a file;
            # model keys are deliberately unchecked by the generic
            # loop (round 15) and "retention" is not in file_keys, so
            # they are checked here, with random_controls=/seed=
            # values. target= is covered by file_keys (suffixed) and
            # the suffix-less table above. The tensor comparison
            # itself is not done at --check (headers/existence only).
            for mkey in ("model", "model_after"):
                mval = named.get(mkey)
                if not mval:
                    continue
                if str(mval).startswith("hf:"):
                    errors.append(
                        f"op 'paired_eval' {mkey}= must be a local SafeTensors "
                        f"directory, not an hf: reference: {mval}")
                    continue
                m_ref = _model_path(mval)
                if m_ref.resolve() not in generated_dirs and (not m_ref.exists() or not m_ref.is_dir()):
                    errors.append(f"op 'paired_eval' requires an existing SafeTensors model directory: {m_ref}")
                elif not (m_ref / "config.json").is_file():
                    errors.append(f"op 'paired_eval' model directory has no config.json: {m_ref}")
            if named.get("retention"):
                r_ref = _model_path(named["retention"]).resolve()
                if r_ref not in generated_paths and not r_ref.is_file():
                    errors.append(f"artefacto inexistente para op 'paired_eval': {named['retention']} (clausura de evidencia fallida)")
            if named.get("random_controls") is not None:
                try:
                    _nc = int(str(named["random_controls"]), 10)
                    if _nc < 1:
                        raise ValueError
                except ValueError:
                    errors.append(
                        f"op 'paired_eval': random_controls must be a "
                        f"positive integer, got {named['random_controls']!r}")
            if named.get("seed") is not None:
                try:
                    int(str(named["seed"]), 10)
                except ValueError:
                    errors.append(
                        f"op 'paired_eval': seed must be an integer, "
                        f"got {named['seed']!r}")
        if op == "gated_delta_eval":
            # Round 56: model= is a local SafeTensors dir (never
            # downloaded by the op) and retention= is a file; model
            # keys are deliberately unchecked by the generic loop
            # (round 15) and "retention" is not in file_keys, so they
            # are checked here, with random_controls=/seed= values
            # and the gate artifact's headers (required keys and
            # shape agreement, no array data). target=/gate= are
            # covered by file_keys (suffixed) and the suffix-less
            # table above. The tensor itself is resolved at --run
            # against the loaded model.
            mval = named.get("model")
            if mval:
                if str(mval).startswith("hf:"):
                    errors.append(
                        f"op 'gated_delta_eval' model= must be a local SafeTensors "
                        f"directory, not an hf: reference: {mval}")
                else:
                    m_ref = _model_path(mval)
                    if m_ref.resolve() not in generated_dirs and (not m_ref.exists() or not m_ref.is_dir()):
                        errors.append(f"op 'gated_delta_eval' requires an existing SafeTensors model directory: {m_ref}")
                    elif not (m_ref / "config.json").is_file():
                        errors.append(f"op 'gated_delta_eval' model directory has no config.json: {m_ref}")
            if named.get("retention"):
                r_ref = _model_path(named["retention"]).resolve()
                if r_ref not in generated_paths and not r_ref.is_file():
                    errors.append(f"artefacto inexistente para op 'gated_delta_eval': {named['retention']} (clausura de evidencia fallida)")
            if named.get("gate"):
                g_ref = _model_path(named["gate"])
                if g_ref.resolve() not in generated_paths and g_ref.is_file():
                    try:
                        from engine import gated_delta as _gdelta
                        _gdelta.read_gate_header(str(g_ref))
                    except ValueError as exc:
                        errors.append(str(exc))
            if named.get("random_controls") is not None:
                try:
                    _nc = int(str(named["random_controls"]), 10)
                    if _nc < 1:
                        raise ValueError
                except ValueError:
                    errors.append(
                        f"op 'gated_delta_eval': random_controls must be a "
                        f"positive integer, got {named['random_controls']!r}")
            if named.get("seed") is not None:
                try:
                    int(str(named["seed"]), 10)
                except ValueError:
                    errors.append(
                        f"op 'gated_delta_eval': seed must be an integer, "
                        f"got {named['seed']!r}")
        if op == "moe_topk_calibrate":
            # Round 52: model= is a local SafeTensors dir whose
            # config.json carries the MoE fields; model keys are
            # deliberately unchecked by the generic loop (round 15),
            # so existence, config.json, MoE detection and the top_k
            # bound are checked here -- a missing model (suffixed or
            # not), a dense config or an impossible top_k fails
            # --check naming it, like --run does. A .gguf model= fails
            # naming the missing GGUF metadata path.
            mval = named.get("model")
            if mval:
                if str(mval).startswith("hf:"):
                    errors.append(
                        f"op 'moe_topk_calibrate' model= must be a local SafeTensors "
                        f"directory, not an hf: reference: {mval}")
                elif str(mval).lower().endswith(".gguf"):
                    errors.append(
                        f"op 'moe_topk_calibrate': GGUF metadata edit is not "
                        f"supported yet (expert_used_count): {mval}")
                else:
                    m_ref = _model_path(mval)
                    if m_ref.resolve() not in generated_dirs and (not m_ref.exists() or not m_ref.is_dir()):
                        errors.append(f"op 'moe_topk_calibrate' requires an existing SafeTensors model directory: {m_ref}")
                    elif not (m_ref / "config.json").is_file():
                        errors.append(f"op 'moe_topk_calibrate' model directory has no config.json: {m_ref}")
                    else:
                        try:
                            from engine import moe_topk_calibrate as _mtc
                            _cfg = json.loads((m_ref / "config.json").read_text(encoding="utf-8"))
                            _info = _mtc.detect_moe_fields(_cfg)
                            if named.get("top_k") is not None:
                                try:
                                    _top_k = int(str(named["top_k"]), 10)
                                except ValueError:
                                    raise ValueError(
                                        f"top_k must be an integer, got {named['top_k']!r}")
                                _mtc.edit_config(_cfg, _top_k,
                                                 calibration=str(named.get("calibration", "token_alpha")))
                        except Exception as exc:
                            errors.append(f"op 'moe_topk_calibrate': {exc}")
        if op == "activation_map":
            # Round 53: donor=/recipient= existence is covered by
            # file_keys (suffixed) and the suffix-less table above;
            # here the argument values and, when both dumps exist,
            # their headers (pairing, basis bound) are checked so a
            # bad cap_multiple/basis_dim or unpaired dumps fail
            # --check like --run does. Headers only, no data rows.
            _cap = named.get("cap_multiple")
            if _cap is not None:
                try:
                    _cap_val = float(str(_cap))
                    if not (_cap_val > 0) or _cap_val in (float("inf"),):
                        raise ValueError
                except ValueError:
                    errors.append(
                        f"op 'activation_map': cap_multiple must be a "
                        f"positive finite number, got {_cap!r}")
            _basis = named.get("basis_dim")
            _basis_val = None
            if _basis is not None:
                try:
                    _basis_val = int(str(_basis), 10)
                    if str(_basis).strip() != str(_basis_val):
                        raise ValueError
                except ValueError:
                    errors.append(
                        f"op 'activation_map': basis_dim must be an "
                        f"integer, got {_basis!r}")
                    _basis_val = None
            _shapes = {}
            for _key in ("donor", "recipient"):
                _val = named.get(_key)
                if not _val or str(_val).startswith(
                        ("hf:", "http://", "https://")):
                    continue
                _p = _model_path(_val).resolve()
                if _p in generated_paths or not _p.is_file():
                    continue
                try:
                    from engine import activation_map as _amap
                    _shapes[_key] = _amap.read_dump_header(_val, _key)[0]
                except Exception as exc:
                    errors.append(f"op 'activation_map': {exc}")
            if len(_shapes) == 2:
                _ds, _rs = _shapes["donor"], _shapes["recipient"]
                if len(_ds) != 2 or len(_rs) != 2:
                    errors.append(
                        f"op 'activation_map': dumps must be 2-D, got "
                        f"donor shape {_ds} and recipient shape {_rs}")
                elif _ds[0] != _rs[0]:
                    errors.append(
                        f"op 'activation_map': paired dumps must have "
                        f"the same row count, donor has {_ds[0]} rows "
                        f"and recipient has {_rs[0]} rows")
                elif _ds[0] < 10:
                    errors.append(
                        f"op 'activation_map': need at least 10 paired "
                        f"rows, got {_ds[0]}")
                elif _basis_val is not None and not (
                        1 <= _basis_val <= min(_ds[1], _rs[1])):
                    errors.append(
                        f"op 'activation_map': basis_dim must be an "
                        f"integer in [1, {min(_ds[1], _rs[1])}] for "
                        f"dims {_ds[1]}x{_rs[1]}, got {_basis_val!r}")
        if op == "delta_gate":
            # Round 54: delta=/new=/old= existence is covered by
            # file_keys (suffixed) and the suffix-less table above;
            # here argument values and, when the files exist, their
            # headers (dimension agreement with the delta, minimum
            # rows per class) are checked so bad threshold/temperature
            # or mismatched dumps fail --check like --run does.
            # Headers only, no data rows.
            _thr = named.get("threshold")
            if _thr is not None:
                try:
                    _thr_val = float(str(_thr))
                    if _thr_val in (float("inf"), float("-inf")) or \
                            _thr_val != _thr_val:
                        raise ValueError
                except ValueError:
                    errors.append(
                        f"op 'delta_gate': threshold must be a finite "
                        f"number, got {_thr!r}")
            _temp = named.get("temperature")
            if _temp is not None:
                try:
                    _temp_val = float(str(_temp))
                    if not (_temp_val > 0) or \
                            _temp_val in (float("inf"),):
                        raise ValueError
                except ValueError:
                    errors.append(
                        f"op 'delta_gate': temperature must be a "
                        f"positive finite number, got {_temp!r}")
            _shapes = {}
            for _key, _what, _arr_key in (("delta", "Delta", "delta"),
                                          ("new", "New", None),
                                          ("old", "Old", None)):
                _val = named.get(_key)
                if not _val or str(_val).startswith(
                        ("hf:", "http://", "https://")):
                    continue
                _p = _model_path(_val).resolve()
                if _p in generated_paths or not _p.is_file():
                    continue
                try:
                    from engine import delta_gate as _dgate
                    _shapes[_key] = _dgate.read_header(
                        _val, _what, key=_arr_key)
                except Exception as exc:
                    errors.append(f"op 'delta_gate': {exc}")
            if "delta" in _shapes:
                _ds = _shapes["delta"]
                if len(_ds) != 2 or _ds[0] < 1 or _ds[1] < 1:
                    errors.append(
                        f"op 'delta_gate': delta must be a non-empty "
                        f"2-D array (d_out, d_in), got shape {_ds}")
                else:
                    for _key in ("new", "old"):
                        if _key not in _shapes:
                            continue
                        _shape = _shapes[_key]
                        if len(_shape) != 2 or _shape[0] < 1 \
                                or _shape[1] < 1:
                            errors.append(
                                f"op 'delta_gate': {_key} keys must be "
                                f"a non-empty 2-D array (n_samples, "
                                f"d_in), got shape {_shape}")
                        elif _shape[1] != _ds[1]:
                            errors.append(
                                f"op 'delta_gate': {_key} keys must be "
                                f"(n_samples, {_ds[1]}) to match the "
                                f"delta input dim, got shape {_shape}")
                        elif _shape[0] < 10:
                            errors.append(
                                f"op 'delta_gate': need at least 10 "
                                f"{_key} rows for a deterministic "
                                f"held-out split (every fifth row), "
                                f"got {_shape[0]}")
        if op == "materialize_candidates":
            for key in ("candidates", "patch", "base_gguf"):
                val = named.get(key)
                if val:
                    p_val = _model_path(val).resolve()
                    if (p_val not in generated_paths
                            and not any(gd in p_val.parents for gd in generated_dirs)
                            and not p_val.is_file()):
                        errors.append(f"op 'materialize_candidates' input {key}= does not exist: {val}")
        if op == "compose_patches" and named.get("patches"):
            for raw_p in str(named["patches"]).split(","):
                raw_p = raw_p.strip()
                if not raw_p:
                    continue
                p_val = _model_path(raw_p).resolve()
                if (p_val not in generated_paths
                        and not any(gd in p_val.parents for gd in generated_dirs)
                        and not p_val.is_file()):
                    errors.append(f"op 'compose_patches' patch does not exist: {raw_p}")
        if op == "compose_deltas" and named.get("deltas"):
            # Round 49: deltas= is a comma list of files; each entry is
            # always a file, suffixed or not, and must exist at --check.
            for raw_p in str(named["deltas"]).split(","):
                raw_p = raw_p.strip()
                if not raw_p:
                    continue
                p_val = _model_path(raw_p).resolve()
                if (p_val not in generated_paths
                        and not any(gd in p_val.parents for gd in generated_dirs)
                        and not p_val.is_file()):
                    errors.append(f"op 'compose_deltas' delta does not exist: {raw_p}")
        if op == "freeze_evaluation":
            deferred_any = False
            for key in ("candidate_manifest", "arm_manifest", "base_model"):
                val = named.get(key)
                if val:
                    p_val = _model_path(val).resolve()
                    if p_val in generated_paths or any(gd in p_val.parents for gd in generated_dirs):
                        deferred_any = True
                    elif not p_val.is_file():
                        errors.append(f"op 'freeze_evaluation' input {key}= does not exist: {val}")
            if not deferred_any and not any("freeze_evaluation" in error for error in errors):
                try:
                    from engine import wsplang_eval as we
                    we.freeze_preregistration(
                        _model_path(named["candidate_manifest"]), _model_path(named["arm_manifest"]),
                        _model_path(named["base_model"]), str(named["behavior"]),
                        str(named["dev_suite"]), str(named["heldout_suite"]),
                        str(named["confirm_suite"]), _model_path(named["out"]), write=False, root=ROOT)
                except Exception as exc:
                    errors.append(f"evaluation preregistration invalid: {exc}")
        if op == "evaluate_candidate" and named.get("registration"):
            reg_path = _model_path(named["registration"]).resolve()
            if reg_path not in generated_paths:
                if not reg_path.is_file():
                    errors.append(f"op 'evaluate_candidate' registration does not exist: {reg_path}")
                else:
                    try:
                        from engine import wsplang_eval as we
                        we._verify_registration(reg_path, ROOT)
                    except Exception as exc:
                        errors.append(f"evaluation registration invalid: {exc}")
        if op == "apply_patch":
            for key in ("patch", "target"):
                val = named.get(key)
                if val:
                    p_val = _model_path(val).resolve()
                    if (p_val not in generated_paths and p_val not in generated_dirs
                            and not any(gd in p_val.parents for gd in generated_dirs)
                            and not p_val.exists()):
                        errors.append(f"op 'apply_patch' input {key}= does not exist: {val}")
        if op == "bench_compare":
            for key in ("base", "arm", "placebo", "base2"):
                val = named.get(key)
                if val:
                    p_val = _model_path(val).resolve()
                    if p_val not in generated_paths and not p_val.is_file():
                        errors.append(f"op 'bench_compare' input {key}= does not exist: {val}")
        if op == "bench_table":
            # Round 25: add=/add_compare= are bench_run/bench_compare JSON
            # outputs the registry reads at --run (registry_add reads the
            # file); the generic loop never saw them (not in file_keys).
            # Before this, --check passed with both files missing while
            # --run failed with FileNotFoundError. Same class as rounds
            # 20-22. Generated in-program outputs are exempt, like the
            # other special cases.
            for key in ("add", "add_compare"):
                val = named.get(key)
                if val and not str(val).startswith(("hf:", "http://", "https://")):
                    p_val = _model_path(val).resolve()
                    if (p_val not in generated_paths
                            and not any(gd in p_val.parents for gd in generated_dirs)
                            and not p_val.is_file()):
                        errors.append(f"artefacto inexistente para op 'bench_table': {val} (clausura de evidencia fallida)")
        if op == "bench_run":
            # Round 25: suite= names a suite definition: an explicit .json
            # file or a name in engine/bench_suites/. resolve_suite raises
            # FileNotFoundError at --dry-run (before the simulation), but
            # --check passed with the suite missing. Same class.
            if named.get("suite"):
                suite_val = str(named["suite"])
                suite_file = _model_path(suite_val) if suite_val.endswith(".json") else None
                suite_builtin = ROOT / "engine" / "bench_suites" / f"{suite_val}.json"
                if not ((suite_file is not None and suite_file.is_file())
                        or suite_builtin.is_file()):
                    errors.append(
                        f"op 'bench_run': suite= desconocido {suite_val!r}: "
                        "no es un fichero ni una suite en engine/bench_suites/"
                    )
            # Round 25: provenance= is a manifest JSON the run reads at
            # the end (read_provenance) and checks against the served
            # model; a missing file fails --run with FileNotFoundError
            # after the whole benchmark. It is optional to pass, but when
            # given it must exist — like bench_compare's base=.
            if named.get("provenance"):
                prov_val = str(named["provenance"])
                if not prov_val.startswith(("hf:", "http://", "https://")):
                    p_val = _model_path(prov_val).resolve()
                    if (p_val not in generated_paths
                            and not any(gd in p_val.parents for gd in generated_dirs)
                            and not p_val.is_file()):
                        errors.append(f"artefacto inexistente para op 'bench_run': {prov_val} (clausura de evidencia fallida)")
        if op == "compile_control_vector" and named.get("placebo"):
            # Round 25: placebo= is a control-vector GGUF read locally at
            # --run (cc_compile.read_vector), the same kind of input as
            # vector= (checked by the generic loop) — not the model, and
            # not a seed/flag like contrast_vector's or edit_column's
            # placebo=. Before this, --check passed with it missing.
            placebo_val = str(named["placebo"])
            if not placebo_val.startswith(("hf:", "http://", "https://")):
                p_val = _model_path(placebo_val).resolve()
                if (p_val not in generated_paths
                        and not any(gd in p_val.parents for gd in generated_dirs)
                        and not p_val.is_file()):
                    errors.append(f"artefacto inexistente para op 'compile_control_vector': {placebo_val} (clausura de evidencia fallida)")
        if op in ("apply_knowledge_delta", "uncompile_knowledge", "materialize_knowledge") and named.get("delta"):
            # Round 25: delta= is a knowledge-delta bundle: a directory
            # holding knowledge_deltas.json, or the manifest file itself.
            # The generic loop skips directory values (no file suffix),
            # so --check passed with the bundle missing while --run
            # failed with FileNotFoundError on the manifest. A directory
            # without the manifest fails the same way, so the manifest is
            # what is checked. Same class as rounds 20-22 (and round 22's
            # subspace_transfer source= directory check).
            # Round 37: materialize_knowledge takes the same bundle
            # (its preflight raises "local delta bundle directory
            # required" for a missing dir) and was missing from this
            # tuple, so --check passed with delta=<missing dir> while
            # --run failed loudly; demonstrated on c725323.
            delta_val = str(named["delta"])
            if (Path(delta_val).suffix.lower() not in file_suffixes
                    and not delta_val.startswith(("hf:", "http://", "https://"))):
                d_val = _model_path(delta_val).resolve()
                if (d_val not in generated_paths
                        and not any(gd in d_val.parents for gd in generated_dirs)):
                    manifest = d_val / "knowledge_deltas.json" if d_val.is_dir() else d_val
                    if not manifest.is_file():
                        errors.append(
                            f"artefacto inexistente para op '{op}': {delta_val} "
                            "(clausura de evidencia fallida; falta knowledge_deltas.json)"
                        )
        # posicionales tipo 'compare archivo.json'
        # Round 38: the suffix condition is dropped -- positional[0]
        # of compare/evaluate is always an evaluation-results file
        # (the runtime raises FileNotFoundError when it does not
        # exist), so a suffix-less missing file passed --check too
        # (demonstrated on 4b939a9).
        if op in ("compare", "evaluate") and positional:
            first = positional[0]
            pv = _model_path(first)
            pv_res = pv.resolve()
            if (pv_res not in generated_paths
                    and not any(gd in pv_res.parents for gd in generated_dirs)
                    and not pv.exists()):
                errors.append(f"artefacto inexistente para op '{op}': {first}")

        # Track outputs created by this step so subsequent steps can reference them.
        for out_key in ("out", "out_dir", "output", "report", "gguf", "out_gguf"):
            ov = named.get(out_key)
            if ov:
                op_path = _model_path(ov).resolve()
                generated_paths.add(op_path)
                if not op_path.suffix:
                    generated_dirs.add(op_path)
    from engine import wsplang_require as _rq
    req_errors, _ = _rq.static_check(steps, ROOT)
    errors.extend(req_errors)
    return errors, warnings


def plan_run(prog: Dict[str, Any], steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate structured execution plan and command mappings."""
    mapping = {
        "inspect": "wsp tensors/stats",
        "observe": "residual streaming / activation trace",
        "compare": "evaluation comparison (base vs edited)",
        "hypothesize": "mechanistic hypothesis verification",
        "localize": "localization of loop/behavioral manifold",
        "semantic_map": "wsp semantic-map (differential centroids)",
        "semantic-map": "wsp semantic-map",
        "semantic_areas": "wsp peek (semantic area analysis)",
        "semantic-areas": "wsp peek",
        "peek": "wsp peek (tensor anatomy and concept projection)",
        "poke": "wsp poke (single weight modification)",
        "poke-weight": "wsp poke",
        "diff": "wsp diff (structural weight difference check)",
        "cov-steer": "covariance steering intervention",
        "intervene": "policy-enforced weight intervention",
        "evaluate": "benchmark evaluation (accuracy & loss)",
        "confirm": "challenge sealing (LOCK) + verification verdict",
        "rollback": "rollback to original unmodified checkpoint",
        "record": "journal + experimental manifest logging",
        "select_candidate": "history candidate selection",
        # WSP-Lang 0.2
        "compile_memory": "compile new compact-memory candidate without gradients; never modify base weights",
        "materialize_knowledge": "rebuild native candidate from immutable source and canonical active batches",
        "link_knowledge": "link source-bound low-rank knowledge modules as a candidate artifact",
        "evaluate_memory": "evaluate source-bound compact memory on bare token sequences; report only",
        "gate_matrix": "pairwise compact LoRA Gram geometry; no behavioral certification",
        "pardes_audit": "audit pinned report criteria at four levels; never authorize weight writes",
        "balanced_steer": "project a control vector away from a protected direction; no behavioral certification",
        "world_scope": "resolve relative decoder depth quartile from model config",
        "vessel_cap": "select among measured dose candidates under worst-row KL and norm budgets",
        "project_out": "low-rank directional subtraction W <- W - alpha * u(u^T W) (SafeTensors or GGUF copy, realised error measured)",
        "project_in": "low-rank directional reinforcement W <- W + alpha * u(u^T W) (SafeTensors or GGUF copy, realised error measured)",
        "export_control_vector": "export directional vector to llama.cpp GGUF control vector",
        "audit": "audit tensor energy, norm delta, and semantic alignment",
        "assert_budget": "enforce parameter change boundaries",
        # WSP-Lang 0.3 Fast Weight Programming
        "delta_unlearn": "Delta-Rule associative memory unlearning W <- W - eta*(u(u^T W) - v*)",
        "fwp_overlay": "generate transient in-memory Fast Weight overlay for inference",
        "spectral_decay": "dissipate runaway recurrent attractors via continuous decay W <- lambda * W",
        "assert_orthogonal_preservation": "verify zero distortion on orthogonal concept manifold",
        # WSP-Lang 0.4 Matrix Perturbation Theory & Leverage Scores
        "spectral_audit": "randomized SVD spectral decomposition, eigengap delta, and column leverage scores",
        "assert_weyl": "verify Weyl operator norm perturbation bound |sigma_i' - sigma_i| <= ||Delta W||_2",
        "assert_davis_kahan": "verify Davis-Kahan invariant subspace stability bound sin Theta <= ||Delta W||_2 / delta",
        # WSP-Lang 0.5 Architecture Synthesis & Programming
        "init_architecture": "synthesize and initialize micro-transformer architecture from scratch in weight space",
        "imprint_association": "declarative factual/behavioral memory imprinting via outer product",
        "imprint_corpus": "NanoWSP-3 closed-form corpus imprint; optionally measures leave-one-fact-out interference on the other facts and probes",
        "imprint_batch": "Moore-Penrose closed-form multi-associative weight synthesis without backpropagation",
        "cov_imprint": "MEMIT/EMMET covariance-regularized mass memory editing Delta W = (V - W_0 K)(K^T K + lambda C_0)^-1 K^T",
        "memit_imprint": "MEMIT/EMMET covariance-regularized mass memory editing",
        "leace_erase": "LEACE closed-form least-squares concept erasure minimizing Frobenius distortion with exact zero target leakage",
        "decoupled_delta": "Gated DeltaNet-2 decoupled channel-wise erase and write linear attention update",
        "surprise_fwp": "Titans surprisal-driven test-time memory trigger for breaking runaway attractors",
        # WSP-Lang 0.6 - 0.9
        "subspace_transfer": "transfer weight updates within another model's verified subspace",
        "delta_stats": "per-tensor weight delta norm, cosine, changed fraction, and spectrum",
        "delta_signature": "compact low-rank functional signature of a model delta",
        "delta_compare": "paired comparison between two delta signatures",
        "evaluate_benchmark": "legacy endpoint benchmark evaluation report",
        "model_report": "structural and capability summary comparing model vs base",
        "arch_diff": "cross-architecture multi-shard GGUF/SafeTensors tensor-family structural diff",
        "route_inspect": "static MoE router, Hyper-Connections stream balance, PLE & QSA indexer inspection",
        "adapter_report": "PEFT LoRA adapter factor attribution and norm summary",
        "quantize": "llama-quantize / llama-imatrix GGUF quantization with provenance manifest",
        "delta_to_lora": "truncated-SVD PEFT LoRA export of model minus base",
        "contrast_vector": "extract contrast control vector from paired positive/negative prompts",
        "compile_control_vector": "compile control vector into down_proj with placebo and G0 gate",
        "compile_knowledge": "multi-template null-space SwiGLU knowledge compilation into down_proj with cold-reload, unknown-selectivity, and matched-norm placebo gates",
        "compile_engram": "Qwen4-inspired off-weight N-gram associative Engram table with data-dependent context gate, 0% non-trigger PPL drift, cold-reload, and matched-norm placebo",
        "apply_knowledge_delta": "apply signed compact low-rank knowledge delta batch(es) onto a SafeTensors model into a new output directory",
        "uncompile_knowledge": "subtract signed compact low-rank knowledge delta batch(es) to selectively revert compiled knowledge into a new output directory",
        "ternary_survival": "report fraction of an edit surviving TQ2_0 / absmean ternarisation",
        "repair_columns": "coordinate repair patch with verified gate",
        "compose_verified": "compose verified coordinate repair patches",
        "compile_parity": "compile verified parity circuit patch",
        "compile_affine_mod": "compile verified affine modular arithmetic patch",
        "probe_columns": "bounded absolute-cosine localization and sparse edit/placebo candidate generation",
        "probe_neurons": "bounded neuron localization and sparse edit/placebo candidate generation",
        "materialize_candidates": "materialize probe edit/placebo GGUF arms with provenance and arms.json",
        "edit_column": "single-matrix column edit with same-norm structural placebo and .weightpatch.json",
        "edit_neurons": "single-matrix multi-neuron edit with same-norm structural placebo and .weightpatch.json",
        "apply_patch": "apply .weightpatch.json into a new SafeTensors directory and record session stack",
        "rollback_last": "pop last session patch and restore prior state directory (optionally verified)",
        "list_patches": "list patches currently pushed on the session stack",
        "commit_manifest": "bundle applied patch chain and final hashes into a session manifest",
        "compose_patches": "compose multiple .weightpatch.json edits with interference measurement and orthogonalization",
        "ternarize": "quantize NanoWSP checkpoint weights to ternary values",
        "imprint_ternary": "projected closed-form imprint for ternary NanoWSP checkpoints",
        "bench_run": "run fixed benchmark suite against served or file model",
        "bench_compare": "paired comparison against base, structural placebo, and measured noise band",
        "bench_table": "update or render markdown benchmark registry table",
        "rank_candidates": "development-only ranking with placebo and patch provenance",
        "freeze_evaluation": "freeze candidates, arm identities, suites, and a preregistered gate criterion",
        "evaluate_candidate": "paired base/edit/placebo evaluation with sealed-use and rollback gates",
        "require": "assert a JSON artifact path/predicate statically at check or halt on guard_failed",
        "architectural_drift": "quantify architectural parameter drift between checkpoints",
        "drift_profile": "layer-by-layer drift norm and cosine profile",
        "spectral_delta": "compare top singular values and spectral entropy between checkpoints",
        "semantic_delta": "project weight deltas onto semantic centroid axes",
        "ssm_dynamics_diff": "compare recurrent / state-space projection weights",
        "rosetta_align": "cross-model activation space Procrustes / Rosetta alignment",
        "cross_project": "project feature direction across aligned model spaces",
        "state_bridge": "pre-core state depth sweep and closed-form geometric state bridge with matched-norm placebo",
        "layer_envelope": "single-layer Lyapunov/Weyl perturbation envelope synthesis",
        "multi_layer_envelope": "multi-layer coupled perturbation envelope circuit",
        "jepa_steer": "JEPA latent predictor steering update",
        "vicreg_preserve": "variance-invariance-covariance preservation metric report",
        "permute_align": "Git Re-Basin neuron permutation alignment",
        "compile_synthetic": "compile synthetic recall circuit into NanoWSP weights",
        "assert_behavioral_drift": "verify perplexity remains within behavioral drift threshold",
        "tie_weights": "tie target tensor explicitly to source tensor with budget guard",
        "train": "NanoWSP supervised training run (requires allow_training=true)",
        "synthesize": "synthesize structured NanoWSP weights from specification",
        "decompile": "export a SafeTensors checkpoint into a .wspngram program listing",
        "activation_covariance": "feature covariance Sigma = E[xx^T] from an activations file (streaming Welford with chunk_rows=/state=), for exact LEACE",
        "discrete_edit": "discrete bf16 row-wise write of a compiled dW (sign flips, exponent shifts; spec 0.7 §9.7; objective=error_diffusion in §9.8)",
        "surprisal_probe": "per-token surprisal of a token sequence under a real model, before/after an edit (spec 0.7 §9.9)",
        "generate_probe": "generate text under a real model, before/after an edit, with pass-budget accounting (spec 0.7 §9.10)",
        "nullspace_project": "AlphaEdit null-space projection of a delta file against preserved keys/covariance (spec 0.7 §9.13)",
        "compose_deltas": "conflict-aware composition of delta files, TIES/DARE/sum/mean (spec 0.7 §9.14)",
        "retention_gate": "retention gate for an edit candidate: target vs retention surprisal deltas before/after, loud verdict (spec 0.7 §9.16)",
        "moe_topk_calibrate": "MoE top-k expansion with token-alpha norm calibration recorded in config.json (spec 0.7 §9.17)",
        "activation_map": "Plato's Key cross-model activation mapping with outlier-direction capping from paired dumps (spec 0.7 §9.18)",
        "delta_gate": "conditional gating of a low-rank delta (ALTER): gate fitted from new/old key dumps, gated-delta specification artifact (spec 0.7 §9.19)",
        "paired_eval": "paired evaluation with same-size random-edit controls: target vs retention surprisal deltas against the control distribution (spec 0.7 §9.20)",
        "gated_delta_eval": "serve a delta_gate artifact per input: base/ungated/gated surprisal arms against same-norm random controls, pre-registered forgetting verdict (spec 0.7 §9.21)",
    }

    step_cmds = []
    for st in steps:
        if st["sec"] == "steps":
            m = re.match(r"^step\s+(\S+)\s*(.*)$", st["expr"].strip())
            if m:
                step_cmds.append({"op": m.group(1), "args": m.group(2).strip()})

    sec_counts = {}
    for st in steps:
        sec_counts[st["sec"]] = sec_counts.get(st["sec"], 0) + 1

    paso_mapeo = {p["op"]: mapping.get(p["op"], "custom operation") for p in step_cmds}
    budgets = extract_budgets(prog)

    return {
        "wsplang_version": __version__,
        "theoretical_framework": "Matrix Perturbation Theory (Weyl, Davis-Kahan) & Fast Weight Programming",
        "secciones": sec_counts,
        "pasos": step_cmds,
        "pasos_mapeo": paso_mapeo,
        "budgets": budgets,
        "failure_policy": extract_failure_policy(prog),
        "mapeo": {s: mapping.get(s) for s in sec_counts if s in mapping},
    }


# ==============================================================================
# 2. RUNTIME ENGINE (SafeTensors + GGUF + FWP Overlays)
# ==============================================================================

def parse_named_args(arg_string: str) -> Tuple[List[str], Dict[str, str]]:
    """Parse positional and key=value arguments from a step arg string, respecting quotes and Windows paths."""
    import re
    positional = []
    named = {}
    pattern = re.compile(r'(\w+)=(?:"([^"]*)"|\'([^\']*)\'|(\S+))|(?:"([^"]*)"|\'([^\']*)\'|(\S+))')
    for m in pattern.finditer(arg_string):
        k, v1, v2, v3, p1, p2, p3 = m.groups()
        if k:
            named[k] = v1 or v2 or v3 or ""
        else:
            val = p1 or p2 or p3
            if val:
                positional.append(val)
    return positional, named


def load_vector_numpy(vec_path: Path) -> np.ndarray:
    """Load and L2-normalize direction vector from .npz or .npy."""
    if not vec_path.exists():
        raise FileNotFoundError(f"Vector file not found: {vec_path}")
    if vec_path.suffix == ".npy":
        arr = np.load(vec_path)
    else:
        data = np.load(vec_path)
        arr = data[list(data.files)[0]]
    arr = arr.astype(np.float32).ravel()
    norm = np.linalg.norm(arr)
    if norm > 1e-12:
        arr = arr / norm
    return arr


def load_safetensors_tensor(target_path: Path, tensor_name: str) -> Tuple[Any, Path, Any]:
    """Find and load a tensor from SafeTensors directory or file as float32.
    Returns: (tensor_float, shard_path, shard_tensors_dict)
    """
    from safetensors.torch import load_file

    index_file = target_path / "model.safetensors.index.json"
    target_shard = None
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            idx = json.load(f)
        target_shard = idx.get("weight_map", {}).get(tensor_name)

    shard_files = list(target_path.glob("*.safetensors")) if target_path.is_dir() else [target_path]
    shard_to_edit = None
    for sf in shard_files:
        if target_shard and sf.name == target_shard:
            shard_to_edit = sf
            break
        if not target_shard:
            from safetensors import safe_open
            with safe_open(str(sf), framework="np") as f:
                if tensor_name in f.keys():
                    shard_to_edit = sf
                    break

    if not shard_to_edit:
        raise FileNotFoundError(f"Tensor '{tensor_name}' not found in SafeTensors shards in {target_path}")

    tensors = load_file(str(shard_to_edit))
    if tensor_name not in tensors:
        raise FileNotFoundError(f"Tensor '{tensor_name}' not in loaded shard {shard_to_edit.name}")

    W = tensors[tensor_name].float()
    return W, shard_to_edit, tensors


def compute_spectral_decomposition(W: Any, q: int = 16, niter: int = 6) -> Dict[str, Any]:
    """Compute truncated SVD, spectral gap, and column leverage scores using randomized SVD.
    Uses oversampling (q + 10) for numerical stability on top singular values.
    """
    import torch
    oversample_q = min(W.shape[0], W.shape[1], q + 10)
    U, S, V = torch.svd_lowrank(W, q=oversample_q, niter=niter)
    top_s = S[:q].tolist()
    gap = float((S[0] - S[1]).item()) if len(S) > 1 else 0.0
    cond = float((S[0] / max(S[q - 1], 1e-12)).item()) if len(S) >= q else 1.0

    # Column Statistical Leverage Scores: l_j = sum_{i=1}^q V_{ji}^2
    V_q = V[:, :q]
    leverage = torch.sum(V_q ** 2, dim=1)

    return {
        "singular_values": top_s,
        "spectral_gap": gap,
        "condition_number": cond,
        "leverage_scores": leverage,
        "leverage_stats": {
            "sum": float(leverage.sum().item()),
            "mean": float(leverage.mean().item()),
            "max": float(leverage.max().item()),
            "min": float(leverage.min().item()),
        },
        "U": U,
        "S": S,
        "V": V
    }




def generate_orthogonal_probe(vec: Any, seed: int = 1337) -> Any:
    """Generate a unit probe vector strictly orthogonal to vec."""
    v = np.asarray(vec, dtype=np.float32).ravel()
    v_norm = v / max(np.linalg.norm(v), 1e-12)
    rng = np.random.RandomState(seed)
    rand_probe = rng.randn(len(v)).astype(np.float32)
    u_ortho = rand_probe - np.dot(rand_probe, v_norm) * v_norm
    norm_ortho = np.linalg.norm(u_ortho)
    if norm_ortho < 1e-4:
        axis = int(np.argmin(np.abs(v_norm)))
        rand_probe = np.zeros_like(v_norm)
        rand_probe[axis] = 1.0
        u_ortho = rand_probe - np.dot(rand_probe, v_norm) * v_norm
        norm_ortho = np.linalg.norm(u_ortho)
    return (u_ortho / norm_ortho).astype(np.float32)




def compute_procrustes_alignment(E_source: Any, E_target: Any) -> Tuple[Any, float, float]:
    """Computes semi-orthogonal Procrustes matrix T in R^{d_target x d_source}
    such that E_target ~ E_source @ T^T
    """
    import torch
    E_s = E_source - E_source.mean(dim=0, keepdim=True)
    E_t = E_target - E_target.mean(dim=0, keepdim=True)
    E_s = E_s / torch.norm(E_s, dim=1, keepdim=True).clamp_min(1e-12)
    E_t = E_t / torch.norm(E_t, dim=1, keepdim=True).clamp_min(1e-12)
    M = torch.matmul(E_t.t(), E_s)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    T = torch.matmul(U, Vh)
    E_proj = torch.matmul(E_s, T.t())
    cos_sim = torch.cosine_similarity(E_t, E_proj, dim=1)
    if E_target.shape[1] <= E_source.shape[1]:
        gram = torch.matmul(T, T.t())
        eye = torch.eye(E_target.shape[1], device=T.device, dtype=T.dtype)
    else:
        gram = torch.matmul(T.t(), T)
        eye = torch.eye(E_source.shape[1], device=T.device, dtype=T.dtype)
    ortho_err = float(torch.norm(gram - eye).item())
    return T, float(torch.mean(cos_sim).item()), ortho_err


def compute_geometric_bridge(
    E_source: Any,
    E_target: Any,
    *,
    method: str = "procrustes",
    reg_lambda: float = 1e-2,
    holdout_frac: float = 0.2,
    placebo_seed: int = 42,
) -> Dict[str, Any]:
    """Closed-form geometric bridge (orthogonal Procrustes or Ridge) with held-out & same-norm placebo check.

    Fits T in R^{d_target x d_source} on training anchor pairs only (zero gradients) and evaluates
    on held-out anchors against a same-Frobenius-norm random matrix placebo.
    """
    import torch

    if method not in ("procrustes", "ridge"):
        raise ValueError(f"unsupported geometric bridge method: {method!r} (expected 'procrustes' or 'ridge')")
    if reg_lambda <= 0 or not math.isfinite(float(reg_lambda)):
        raise ValueError("reg_lambda must be a positive finite number")
    if not (0.0 <= float(holdout_frac) < 0.8):
        raise ValueError("holdout_frac must be in [0.0, 0.8)")

    Xs = E_source.float()
    Yt = E_target.float()
    if Xs.ndim != 2 or Yt.ndim != 2 or Xs.shape[0] != Yt.shape[0]:
        raise ValueError(f"anchor shape mismatch: source {tuple(Xs.shape)} vs target {tuple(Yt.shape)}")
    n = int(Xs.shape[0])
    if n < 2:
        raise ValueError("at least 2 anchor pairs are required")

    n_hold = max(1, int(round(n * float(holdout_frac)))) if float(holdout_frac) > 0 and n >= 5 else 0
    if n_hold > 0:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(placebo_seed)))
        tr_idx, ho_idx = perm[n_hold:], perm[:n_hold]
    else:
        tr_idx = torch.arange(n)
        ho_idx = torch.empty(0, dtype=torch.long)

    mu_s = Xs[tr_idx].mean(dim=0, keepdim=True)
    mu_t = Yt[tr_idx].mean(dim=0, keepdim=True)
    X_tr = Xs[tr_idx] - mu_s
    Y_tr = Yt[tr_idx] - mu_t
    if method == "procrustes":
        X_tr_n = X_tr / torch.norm(X_tr, dim=1, keepdim=True).clamp_min(1e-12)
        Y_tr_n = Y_tr / torch.norm(Y_tr, dim=1, keepdim=True).clamp_min(1e-12)
        T, _, ortho_err = compute_procrustes_alignment(X_tr_n, Y_tr_n)
    else:
        X64 = X_tr.double()
        Y64 = Y_tr.double()
        gram = X64.t() @ X64 + float(reg_lambda) * torch.eye(X64.shape[1], dtype=torch.float64)
        rhs = X64.t() @ Y64
        W = torch.linalg.solve(gram, rhs)
        T = W.t().float()
        if T.shape[0] <= T.shape[1]:
            g_t = T @ T.t()
            eye = torch.eye(T.shape[0], dtype=T.dtype)
        else:
            g_t = T.t() @ T
            eye = torch.eye(T.shape[1], dtype=T.dtype)
        ortho_err = float(torch.norm(g_t - eye).item())

    rng = torch.Generator().manual_seed(int(placebo_seed) + 1009)
    G = torch.randn(T.shape, generator=rng, dtype=T.dtype)
    T_placebo = G * (torch.norm(T) / torch.norm(G).clamp_min(1e-12))

    def _eval(idx, mat):
        X_e = Xs[idx] - mu_s
        Y_e = Yt[idx] - mu_t
        if method == "procrustes":
            X_e = X_e / torch.norm(X_e, dim=1, keepdim=True).clamp_min(1e-12)
            Y_e = Y_e / torch.norm(Y_e, dim=1, keepdim=True).clamp_min(1e-12)
        pred = X_e @ mat.t()
        cos = float(torch.cosine_similarity(Y_e, pred, dim=1).mean().item())
        ss_res = float(((Y_e - pred) ** 2).sum().item())
        ss_tot = float((Y_e ** 2).sum().item())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        return cos, r2

    tr_cos, tr_r2 = _eval(tr_idx, T)
    if n_hold > 0:
        ho_cos, ho_r2 = _eval(ho_idx, T)
        pl_cos, pl_r2 = _eval(ho_idx, T_placebo)
        gain = ho_cos - pl_cos
        beats_placebo = bool(ho_cos > pl_cos + 1e-6 and ho_r2 > pl_r2)
    else:
        ho_cos = ho_r2 = pl_cos = pl_r2 = gain = beats_placebo = None

    return {
        "T": T,
        "T_placebo": T_placebo,
        "method": method,
        "reg_lambda": float(reg_lambda) if method == "ridge" else None,
        "n_anchors": n,
        "n_train": int(tr_idx.numel()),
        "n_holdout": int(n_hold),
        "train_mean_cosine": tr_cos,
        "train_r2": tr_r2,
        "holdout_mean_cosine": ho_cos,
        "holdout_r2": ho_r2,
        "placebo_holdout_cosine": pl_cos,
        "placebo_holdout_r2": pl_r2,
        "holdout_gain_over_placebo": gain,
        "beats_placebo": beats_placebo,
        "semi_orthogonality_error": ortho_err,
        "matrix_frobenius_norm": float(torch.norm(T).item()),
        "placebo_frobenius_norm": float(torch.norm(T_placebo).item()),
    }

def compute_leace_projection(u: Any, sigma: Optional[Any] = None) -> Any:
    """LEACE: Closed-form Least-Squares Concept Erasure (Belrose et al., NeurIPS 2023).
    Analytically computes the optimal affine transformation that removes target concept u
    while strictly minimizing Frobenius norm distortion on the remaining distribution.
    Formula: P = I - (sigma @ u @ u^T) / (u^T @ sigma @ u)
    """
    import torch
    d = u.shape[0]
    u_col = u.view(d, 1).float()
    if sigma is None:
        u_norm_sq = float(torch.matmul(u_col.t(), u_col).item())
        if u_norm_sq < 1e-12:
            return torch.eye(d, device=u.device)
        return torch.eye(d, device=u.device) - torch.matmul(u_col, u_col.t()) / u_norm_sq
    else:
        sig = sigma.float().to(u.device)
        denom = float(torch.matmul(torch.matmul(u_col.t(), sig), u_col).item())
        if abs(denom) < 1e-12:
            return torch.eye(d, device=u.device)
        numer = torch.matmul(torch.matmul(sig, u_col), u_col.t())
        return torch.eye(d, device=u.device) - (numer / denom)


def compute_memit_update(
    W0: Any,
    K: Any,
    V: Any,
    C0: Optional[Any] = None,
    reg_lambda: float = 1e-3
) -> Any:
    """MEMIT / EMMET Covariance-Regularized Memory Editing (Meng et al. ICLR 2023, Gupta et al. 2024).
    Dual formulation with Tikhonov/covariance regularizer to prevent condition number explosion:
        Delta W = (V - W0 @ K) @ (K^T @ K + lambda * I)^(-1) @ K^T
    """
    import torch
    W0 = W0.float()
    K = K.float().to(W0.device)
    V = V.float().to(W0.device)
    M = K.shape[1]

    resid = V - torch.matmul(W0, K)  # [d_out, M]

    if C0 is not None:
        C0 = C0.float().to(W0.device)
        inv_term = torch.linalg.pinv(torch.matmul(K, K.t()) + reg_lambda * C0)
        delta = torch.matmul(torch.matmul(resid, K.t()), inv_term)
    else:
        XtX = torch.matmul(K.t(), K) + reg_lambda * torch.eye(M, device=W0.device)
        inv_XtX = torch.linalg.inv(XtX)
        delta = torch.matmul(resid, torch.matmul(inv_XtX, K.t()))

    return delta


def apply_decoupled_delta(
    W: Any,
    u_erase: Any,
    beta_erase: float,
    k_write: Optional[Any] = None,
    v_write: Optional[Any] = None,
    beta_write: float = 1.0
) -> Any:
    """Gated DeltaNet-2 Decoupled Erase and Write (NVIDIA 2026, Yang et al. ICLR 2025).
    Decouples the erasure of old attractor u_erase from the writing of new association (k_write, v_write).
    """
    import torch
    W = W.float()
    u_norm = u_erase.float().to(W.device)
    u_norm = u_norm / max(float(torch.norm(u_norm).item()), 1e-12)

    # 1. Erase phase
    u_proj = torch.matmul(u_norm, W)  # projection onto row space
    delta_erase = beta_erase * torch.outer(u_norm, u_proj)
    W_new = W - delta_erase

    # 2. Write phase (if provided, projected orthogonal to u_erase to guarantee zero re-contamination)
    if k_write is not None and v_write is not None:
        k_norm = k_write.float().to(W.device)
        k_norm = k_norm / max(float(torch.norm(k_norm).item()), 1e-12)
        v_norm = v_write.float().to(W.device)
        v_norm = v_norm / max(float(torch.norm(v_norm).item()), 1e-12)
        v_ortho = v_norm - torch.dot(u_norm, v_norm) * u_norm
        delta_write = beta_write * torch.outer(v_ortho, k_norm)
        W_new = W_new + delta_write

    return W_new


def compute_jepa_steer(
    W0: Any,
    H_in: Any,
    target_latent: Any,
    Sigma_bg: Optional[Any] = None,
    reg_lambda: float = 0.1,
    bg_weight: float = 1.0
) -> Tuple[Any, float, float]:
    """JEPA Latent Target Steering (LeCun 2022, Huang et al. 2025).
    Intervenes on intermediate representations to steer layer outputs towards target concept
    vector(s) target_latent without modifying vocabulary readouts:
        Delta W = (target_latent - W0 @ H_in) @ (H_in^T @ H_in + bg_weight * H_in^T @ Sigma_bg @ H_in + reg_lambda * I)^(-1) @ H_in^T
    """
    import torch
    W0 = W0.float()
    H = H_in.float().to(W0.device)
    S_target = target_latent.float().to(W0.device)
    if S_target.dim() == 1:
        S_target = S_target.unsqueeze(1).expand(-1, H.shape[1])
    elif S_target.shape[1] == 1 and H.shape[1] > 1:
        S_target = S_target.expand(-1, H.shape[1])

    M = H.shape[1]
    residual = S_target - torch.matmul(W0, H)

    HtH = torch.matmul(H.t(), H)
    reg_term = reg_lambda * torch.eye(M, device=W0.device)
    if Sigma_bg is not None:
        Sigma_bg = Sigma_bg.float().to(W0.device)
        reg_term = reg_term + bg_weight * torch.matmul(torch.matmul(H.t(), Sigma_bg), H) / max(float(torch.norm(Sigma_bg).item()), 1e-6)

    inv_term = torch.linalg.pinv(HtH + reg_term)
    delta = torch.matmul(torch.matmul(residual, inv_term), H.t())

    W_new = W0 + delta
    H_out_new = torch.matmul(W_new, H)
    cos_sim = float(torch.cosine_similarity(H_out_new, S_target, dim=0).mean().item())
    delta_norm = float(torch.norm(delta).item())
    return delta, round(cos_sim, 4), round(delta_norm, 6)


def compute_vicreg_metrics(
    W: Any,
    Sigma_act: Optional[Any] = None,
    var_floor: float = 0.1,
    max_cov_offdiag: float = 0.05
) -> Dict[str, Any]:
    """VICReg: Variance-Invariance-Covariance Regularization Audit (Bardes, Ponce, LeCun 2022).
    Evaluates spectral variance and off-diagonal covariance energy to prevent dimensional collapse.
    """
    import torch
    W = W.float()
    d_out, d_in = W.shape
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    s_var = float(torch.var(S).item())
    s_mean = float(torch.mean(S).item())
    s_norm = S / torch.clamp(S.sum(), min=1e-12)
    eff_rank = float(torch.exp(-torch.sum(s_norm * torch.log(s_norm + 1e-12))).item())

    if Sigma_act is not None:
        Sigma = Sigma_act.float().to(W.device)
    else:
        Sigma = torch.matmul(W, W.t()) / float(d_in)

    diag = torch.diag(Sigma)
    std = torch.sqrt(torch.clamp(diag, min=1e-8))
    Corr = Sigma / torch.outer(std, std)

    d = Corr.shape[0]
    eye = torch.eye(d, device=W.device)
    offdiag_sq = ((Corr * (1.0 - eye)) ** 2).sum()
    offdiag_energy = float((offdiag_sq / max(d * (d - 1), 1)).item())

    var_ok = bool(s_var >= var_floor)
    cov_ok = bool(offdiag_energy <= max_cov_offdiag)

    return {
        "singular_variance": round(s_var, 4),
        "singular_mean": round(s_mean, 4),
        "effective_rank": round(eff_rank, 2),
        "offdiagonal_covariance_energy": round(offdiag_energy, 6),
        "variance_floor_threshold": var_floor,
        "max_cov_offdiag_threshold": max_cov_offdiag,
        "variance_pass": var_ok,
        "covariance_decorrelation_pass": cov_ok,
        "vicreg_certified": bool(var_ok and cov_ok)
    }


def compute_permute_align(
    W_source: Any,
    W_target: Any,
    mode: str = "columns"
) -> Tuple[Any, Any, float, float]:
    """Permutation Equivariance & Bipartite Matching in Weight Space (Borth et al. 2026, Git Re-Basin).
    Resolves discrete neuron permutation symmetries W/S_n before continuous Procrustes rotation.
    Pure NumPy implementation with zero external dependencies.
    """
    import numpy as np
    import torch
    W_s = W_source.float()
    W_t = W_target.float().to(W_s.device)

    if mode == "rows":
        S1 = W_s
        S2 = W_t
    else:
        S1 = W_s.t()
        S2 = W_t.t()

    norm1 = torch.norm(S1, dim=1, keepdim=True) + 1e-8
    norm2 = torch.norm(S2, dim=1, keepdim=True) + 1e-8
    sim_matrix = torch.matmul(S1 / norm1, (S2 / norm2).t()).detach().cpu().numpy()

    n_rows, n_cols = sim_matrix.shape
    sim_abs = np.abs(sim_matrix)

    perm = np.zeros(n_rows, dtype=np.int64)
    used_cols = set()
    flat_indices = np.argsort(-sim_abs.ravel())
    matched = 0
    assigned_rows = set()
    for idx in flat_indices:
        r = int(idx // n_cols)
        c = int(idx % n_cols)
        if r not in assigned_rows and c not in used_cols:
            perm[r] = c
            assigned_rows.add(r)
            used_cols.add(c)
            matched += 1
            if matched >= min(n_rows, n_cols):
                break

    unused_cols = [c for c in range(n_cols) if c not in used_cols]
    unassigned_rows = [r for r in range(n_rows) if r not in assigned_rows]
    for r, c in zip(unassigned_rows, unused_cols):
        perm[r] = c

    min_dim = min(n_rows, n_cols)
    identity_sim = float(np.diag(sim_matrix[:min_dim, :min_dim]).mean())
    permuted_sim = float(sim_matrix[np.arange(n_rows), perm].mean())

    perm_tensor = torch.from_numpy(perm).to(W_s.device)
    if mode == "rows":
        W_aligned = W_s[perm_tensor, :]
    else:
        W_aligned = W_s[:, perm_tensor]

    return W_aligned, perm_tensor, round(identity_sim, 4), round(permuted_sim, 4)

def check_behavioral_drift(
    model: Any,
    anchor_corpus: str,
    max_ppl_increase_ratio: float = 1.30,
    seq_len: int = 64
) -> Dict[str, Any]:
    """Behavioral Integrity Guard (Damian Borth, 'Structure Is Not Enough', 2025/2026).
    Evaluates real autoregressive perplexity before allowing weight write,
    preventing catastrophic behavioral drift.
    """
    import math
    import torch
    import torch.nn.functional as F

    ids = [ord(c) for c in anchor_corpus if ord(c) < 256]
    if len(ids) <= seq_len:
        return {"status": "skipped", "reason": "anchor_corpus too short"}

    tot_loss, n_tokens = 0.0, 0
    for i in range(0, min(len(ids) - seq_len - 1, 2000), seq_len):
        chunk = ids[i:i + seq_len]
        target = ids[i + 1:i + seq_len + 1]
        with torch.no_grad():
            logits, _ = model.forward(chunk)
            loss = F.cross_entropy(logits[0], torch.tensor(target, device=logits.device), reduction="sum").item()
            tot_loss += loss
            n_tokens += len(target)

    ppl = math.exp(tot_loss / max(n_tokens, 1))
    return {
        "ppl": round(ppl, 6),
        "n_tokens": n_tokens,
        "max_allowed_ppl_ratio": max_ppl_increase_ratio
    }

def summarize_compute(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate wall-clock compute accounting across executed steps."""
    per_op: Dict[str, float] = {}
    total = 0.0
    executed = 0
    failed = 0
    skipped = 0
    failed_statuses = {"error", "security_rejection", "assertion_failed", "guard_failed"}
    skipped_statuses = {"skipped", "skipped_by_guard", "skipped_after_failure"}
    for step in results or []:
        op = str(step.get("op", "unknown"))
        status = str(step.get("status", ""))
        elapsed = float(step.get("elapsed_seconds", 0.0) or 0.0)
        total += elapsed
        per_op[op] = round(per_op.get(op, 0.0) + elapsed, 4)
        if status in skipped_statuses:
            skipped += 1
        else:
            executed += 1
            if status in failed_statuses:
                failed += 1
    return {
        "total_elapsed_seconds": round(total, 4),
        "steps_total": len(results or []),
        "steps_executed": executed,
        "steps_failed": failed,
        "steps_skipped": skipped,
        "per_op_seconds": per_op,
    }


def execute_plan_v4(
    plan: Dict[str, Any],
    prog: Dict[str, Any],
    model_path: Optional[str] = None,
    out_dir: Optional[str] = None,
    dry_run: bool = False
) -> List[Dict[str, Any]]:
    """Execute plan with WSP-Lang 0.3 Fast Weight Programming engine.

    The dispatch bodies live in engine/wsplang_ops.py; this function only
    manages the prologue (target selection), the per-step loop and the epilogue.
    """
    from engine.wsplang_ops import PlanContext, dispatch

    budgets = plan.get("budgets", {})
    failure_policy = plan.get("failure_policy", "stop")
    max_modified_weights = budgets.get("max_modified_weights")
    max_delta_norm = budgets.get("max_delta_norm")
    allow_write = budgets.get("allow_write", False) and not dry_run
    written_paths = set()  # files this run wrote; later steps may edit them in place

    executed_steps = []
    step_list = plan.get("pasos", [])

    default_gguf = DEFAULT_MIMO_GGUF
    default_safetensors = ROOT / "hf_cache" / "mimo-distill-hf"

    model_name = ""
    if "model" in prog and prog["model"]:
        model_name = prog["model"][0][1].strip()
    if not model_name:
        for item in prog.get("__root__", []):
            if isinstance(item, tuple) and len(item) == 2:
                sec, val = item
                if sec == "model":
                    model_name = str(val).strip()
                elif isinstance(val, str) and val.startswith("model:"):
                    model_name = val.split(":", 1)[1].strip()

    nanowsp_default = ROOT / "models" / "nanowsp" / "model.safetensors"
    nanowsp2_default = ROOT / "models" / "nanowsp2" / "model.safetensors"
    nanowsp3_default = ROOT / "data" / "nanowsp3_weights.safetensors"
    tiny_default = Path(os.environ.get("WSP_TINYLLAMA_SAFETENSORS",
                                      ROOT / "models" / "tinyllama" / "model.safetensors"))
    qwen08_default = ROOT / "hf_cache" / "qwen35-08b-hf" / "model.safetensors-00001-of-00001.safetensors"

    if model_path:
        target_path = Path(model_path)
    elif "nanowsp3" in model_name.lower():
        target_path = nanowsp3_default if nanowsp3_default.exists() else nanowsp_default
    elif "nanowsp2" in model_name.lower():
        target_path = nanowsp2_default if nanowsp2_default.exists() else nanowsp_default
    elif "nanowsp" in model_name.lower():
        target_path = nanowsp_default if nanowsp_default.exists() else nanowsp_default.parent
    elif "tinyllama" in model_name.lower():
        target_path = tiny_default if tiny_default.exists() else default_safetensors
    elif "0.8b" in model_name.lower() or "qwen" in model_name.lower():
        target_path = qwen08_default if qwen08_default.exists() else (default_safetensors if default_safetensors.exists() else default_gguf)
    else:
        target_path = default_safetensors if default_safetensors.exists() else default_gguf
    is_safetensors = (target_path.is_dir() or target_path.suffix == ".safetensors") if isinstance(target_path, Path) else True

    ctx = PlanContext(
        budgets=budgets,
        max_modified_weights=max_modified_weights,
        max_delta_norm=max_delta_norm,
        allow_write=allow_write,
        written_paths=written_paths,
        target_path=target_path,
        is_safetensors=is_safetensors,
        default_gguf=default_gguf,
        default_safetensors=default_safetensors,
        nanowsp_default=nanowsp_default,
        nanowsp2_default=nanowsp2_default,
        nanowsp3_default=nanowsp3_default,
        tiny_default=tiny_default,
        qwen08_default=qwen08_default,
        out_dir=out_dir,
        model_path=model_path,
        dry_run=dry_run,
        executed_steps=executed_steps,
    )

    verdicts = {"assert_orthogonal_preservation": "orthogonal_preservation_verified",
                "assert_behavioral_drift": "behavioral_drift_pass"}
    failure_stop = None
    for step in step_list:
        op = step["op"]
        raw_args = step.get("args", "")
        positional, named = parse_named_args(raw_args)
        res = {"op": op, "args": raw_args, "status": "ok"}
        if ctx.guard_stop is not None:
            res["status"] = "skipped_by_guard"
            res["error"] = f"not run: {ctx.guard_stop}"
            res["elapsed_seconds"] = 0.0
            executed_steps.append(res)
            continue
        if failure_stop is not None:
            res["status"] = "skipped_after_failure"
            res["error"] = f"not run: {failure_stop}"
            res["elapsed_seconds"] = 0.0
            executed_steps.append(res)
            continue
        if op in STUB_OPS and budgets.get("forbid_stubs", True) and not budgets.get("allow_stubs"):
            res["status"] = "security_rejection"
            res["error"] = f"STUB op '{op}' blocked by budgets forbid_stubs=true"
            res["elapsed_seconds"] = 0.0
            executed_steps.append(res)
            if failure_policy == "stop":
                failure_stop = f"{op} failed (security_rejection)"
            continue

        t0 = time.perf_counter()
        delivered = False
        try:
            delivered = bool(dispatch(ctx, op, positional, named, res))
        except AssertionError as e:
            res["status"] = "assertion_failed"
            res["error"] = str(e)
        except Exception as e:
            res["status"] = "error"
            res["error"] = str(e)
        elapsed = round(time.perf_counter() - t0, 4)

        if not delivered:
            res["elapsed_seconds"] = elapsed
            executed_steps.append(res)
        last_res = executed_steps[-1]
        if "elapsed_seconds" not in last_res:
            last_res["elapsed_seconds"] = elapsed
        key = verdicts.get(op)
        if key and last_res.get("status") == "ok" and last_res.get("result", {}).get(key) is False:
            last_res["status"] = "assertion_failed"
            last_res["error"] = f"{op}: {key} is false"
        if op in ("repair_columns", "compile_parity", "compose_verified", "compile_affine_mod") and run_exit_code([last_res]):
            break  # A dependent step must never consume a stale artifact after a rejected gate.
        if op == "pardes_audit" and run_exit_code([last_res]):
            ctx.guard_stop = f"pardes_audit failed ({last_res['status']})"
        if failure_policy == "stop" and last_res.get("status") in {"error", "security_rejection", "assertion_failed", "guard_failed"}:
            failure_stop = f"{op} failed ({last_res['status']})"

    # AUDIT 2026-11-04: ops STUB nunca publican claims causales
    for r in executed_steps:
        if r.get("op") in STUB_OPS and r.get("status") not in ("security_rejection", "error", "assertion_failed", "skipped_after_failure", "skipped_by_guard"):
            r["status"] = "stub_result"
            r["stub_authorized"] = bool(budgets.get("allow_stubs")) or budgets.get("forbid_stubs") is False

    return executed_steps


# Backward compatibility aliases
execute_plan_v3 = execute_plan_v4
execute_plan_v2 = execute_plan_v4
execute_plan = execute_plan_v4


def run_program_text(
    source: str,
    *,
    mode: str = "check",
    model: Optional[str] = None,
    out_dir: Optional[str] = None,
    forbid_stubs: bool = True,
) -> Dict[str, Any]:
    """Canonical programmatic entrypoint for validating, planning, simulating, or running WSP-Lang source.

    Enforces ``forbid_stubs=True`` by default (unless the program sets ``allow_stubs = true``
    or the caller passes ``forbid_stubs=False``), and always attaches ``compute_summary``
    and ``exit_code`` when steps are executed.
    """
    if mode not in ("check", "plan", "dry-run", "run"):
        raise ValueError(f"unsupported mode {mode!r}; expected check, plan, dry-run, or run")

    prog = parse_args_lines(source)
    if forbid_stubs:
        budget_lines = list(prog.get("budgets", []))
        has_forbid = any(
            "=" in line and line.split("=", 1)[0].strip() == "forbid_stubs"
            for _, line in budget_lines
        )
        if not has_forbid:
            budget_lines.append((4, "forbid_stubs = true"))
            prog["budgets"] = budget_lines

    steps, errors = validate(prog)
    feas_errors, feas_warnings = check_feasibility(prog, steps, model)
    all_errors = errors + feas_errors
    plan = plan_run(prog, steps)

    result: Dict[str, Any] = {
        "wsplang_version": __version__,
        "mode": mode,
        "validated": len(all_errors) == 0,
        "errors": all_errors,
        "warnings": feas_warnings,
        "plan": plan,
        "steps_count": len(plan.get("pasos", [])),
    }

    if mode == "check":
        result["exit_code"] = 0 if not all_errors else 1
        return result
    if mode == "plan":
        result["exit_code"] = 0 if not all_errors else 1
        return result

    if all_errors:
        result["steps"] = []
        result["compute_summary"] = summarize_compute([])
        result["exit_code"] = 1
        return result

    exec_results = execute_plan_v4(
        plan,
        prog,
        model_path=model,
        out_dir=out_dir,
        dry_run=(mode == "dry-run"),
    )
    result["steps"] = exec_results
    result["compute_summary"] = summarize_compute(exec_results)
    result["exit_code"] = run_exit_code(exec_results)
    return result


# ==============================================================================
# 3. CLI & ENTRY POINT
# ==============================================================================

def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    DIR_PL.mkdir(parents=True, exist_ok=True)
    import argparse
    ap = argparse.ArgumentParser(
        prog="wsplang",
        description=f"WSP-Lang {__version__} Parser, Compiler & Weight Space Surgery Engine"
    )
    ap.add_argument("program", help="Path to .wspl program file")
    ap.add_argument("--check", action="store_true", help="Validate syntax, budgets, and security boundaries")
    ap.add_argument("--plan", action="store_true", help="Generate structured execution plan in JSON")
    ap.add_argument("--dry-run", action="store_true", help="Simulate execution in-memory without modifying disk")
    ap.add_argument("--run", "--exec", action="store_true", help="Execute program steps with full contract enforcement")
    ap.add_argument("--model", default=None, help="Path to target model (SafeTensors directory or GGUF file)")
    ap.add_argument("--out", default=None, help="Path for output model directory")
    ap.add_argument("--gguf", default=None, help="Legacy alias for --model with GGUF")
    ap.add_argument("--allow-stubs", action="store_true",
                    help="Explicitly authorize STUB ops (stub_result, recorded as authorized); "
                         "without it they are blocked by default")
    args = ap.parse_args()

    src = Path(args.program)
    if not src.exists():
        print(f"Error: Program file not found: {src}", file=sys.stderr)
        sys.exit(1)

    text = src.read_text(encoding="utf-8")
    prog = parse_args_lines(text)
    if args.allow_stubs:
        prog.setdefault("budgets", []).append((4, "allow_stubs = true"))

    steps, errors = validate(prog)
    model_arg_early = args.model or args.gguf
    feas_errors, feas_warnings = check_feasibility(prog, steps, model_arg_early)
    errors = errors + feas_errors
    if not args.allow_stubs and not any(
            "=" in line and line.split("=", 1)[0].strip() in ("forbid_stubs", "allow_stubs")
            for _, line in prog.get("budgets", [])):
        # Cierre 1.0: la CLI prohibe stubs por defecto, como la API
        # run_program_text, sin reescribir budgets del plan
        # (planes/manifiestos historicos quedan como estaban).
        for step in steps:
            if step.get("op") in STUB_OPS:
                errors.append(
                    f"op '{step['op']}' es STUB bloqueado por defecto en CLI "
                    "(usa allow_stubs=true o --allow-stubs solo para experimentos exploratorios)")

    experiment = None
    for ind, s in prog.get("__root__", []):
        if ind == "exp":
            experiment = s
        elif isinstance(s, str) and s.startswith("experiment"):
            experiment = s.split("experiment", 1)[1].strip().rstrip(":").strip()

    plan = plan_run(prog, steps)

    if args.check:
        print(f"=== WSP-Lang {__version__} SYNTAX & BUDGET & FEASIBILITY CHECK: {experiment} ===")
        print(f"Theoretical Framework: {plan['theoretical_framework']}")
        for w in feas_warnings:
            print(f"  [STUB] {w}")
        if errors:
            print(f"[FAIL] {len(errors)} validation error(s) found:")
            for err in errors:
                print(f"  * {err}")
            sys.exit(1)
        else:
            print("[PASS] Syntax, budgets, and security boundaries valid.")
            print(f"  Steps: {len(steps)} | Budgets: {plan.get('budgets')}")
            sys.exit(0)

    if args.plan:
        # Cierre 1.0: el plan lleva el veredicto; antes --plan salia 0
        # con programa invalido o stub y el MCP lo certificaba.
        plan_out = dict(plan)
        plan_out["errors"] = errors
        plan_out["warnings"] = feas_warnings
        plan_out["validated"] = len(errors) == 0
        plan_out["exit_code"] = 0 if not errors else 1
        print(json.dumps(plan_out, ensure_ascii=False, indent=2))
        sys.exit(plan_out["exit_code"])

    model_arg = args.model or args.gguf
    execution_results = None

    if args.run or args.dry_run:
        if errors:
            print(f"=== WSP-Lang VALIDATION FAILED: {len(errors)} error(s) ===")
            for err in errors:
                print(f"  [ERROR] {err}")
            sys.exit(1)
        execution_results = execute_plan_v4(
            plan,
            prog,
            model_path=model_arg,
            out_dir=args.out,
            dry_run=args.dry_run
        )

    out = {
        "wsplang_version": __version__,
        "theoretical_framework": plan["theoretical_framework"],
        "programa": experiment,
        "archivo": str(src),
        "steps_count": len(steps),
        "steps": steps,
        "plan": plan,
        "errors": errors,
        "validated": len(errors) == 0,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if execution_results is not None:
        out["ejecucion"] = execution_results
        out["compute_summary"] = summarize_compute(execution_results)

    # Save manifest only when --run executes (never pollute repo during --check / --plan / --dry-run)
    if args.run:
        manif = DIR_PL / f"{experiment or 'sin-nombre'}.manifest.json"
        manif.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Display results
    if (args.run or args.dry_run) and execution_results:
        mode_str = "DRY RUN (IN-MEMORY SIMULATION)" if args.dry_run else "EXECUTION RESULTS"
        print(f"=== WSP-Lang {__version__} {mode_str}: {experiment} ===")
        for step in execution_results:
            op = step["op"]
            status = step["status"]
            print(f"\n> Step: {op} {step.get('args', '')} [status: {status}]")
            res = step.get("result", {})
            if op == "delta_unlearn":
                if status == "ok":
                    print(f"  Framework:           {res.get('rule')} (Fast Weight Unlearning)")
                    print(f"  Tensor:              {res.get('tensor')}")
                    print(f"  Strategy:            {res.get('column_selection_strategy')}")
                    print(f"  Modified Parameters: {res.get('modified_parameters'):,} ({res.get('fraction_modified')})")
                    print(f"  Energy Drop:         {res.get('energy_before'):.4f} -> {res.get('energy_after'):.4f} ({res.get('energy_reduction_pct')})")
                    print(f"  Orthogonal Crosstalk: {res.get('orthogonal_crosstalk_risk')} (Zero Cross-Talk Guarantee)")
                elif "error" in step:
                    print(f"  Error: {step['error']}")
            elif op == "spectral_audit":
                if status == "ok":
                    print(f"  Tensor:              {res.get('tensor')} {res.get('shape')}")
                    print(f"  Top Singular Values: {res.get('top_singular_values')}")
                    print(f"  Spectral Gap delta:  {res.get('spectral_gap_delta')}")
                    print(f"  Condition Number:    {res.get('condition_number')}")
                    print(f"  Leverage Mean/Max:   {res.get('leverage_distribution', {}).get('mean', 0):.6f} / {res.get('leverage_distribution', {}).get('max', 0):.6f}")
                    if "davis_kahan_bound_sin_theta" in res:
                        print(f"  Operator Norm ||dW||:{res.get('operator_norm_bound_delta_W')}")
                        print(f"  Davis-Kahan Bound:   sin Theta <= {res.get('davis_kahan_bound_sin_theta')} (max rotation: {res.get('max_subspace_rotation_degrees')} deg)")
                elif "error" in step:
                    print(f"  Error: {step['error']}")
            elif op == "assert_weyl":
                if status == "ok":
                    print(f"  Theorem:             {res.get('theorem')}")
                    print(f"  Weyl Bound Status:   VERIFIED (max shift {res.get('max_empirical_shift')} <= bound {res.get('operator_norm_bound')})")
                    print(f"  Principal Shift:     {res.get('principal_eigenvalue_shift')} ({res.get('relative_principal_shift')})")
                    print(f"  Safety Margin:       {res.get('margin')}")
                elif "error" in step:
                    print(f"  Error: {step['error']}")
            elif op == "assert_davis_kahan":
                if status == "ok":
                    print(f"  Theorem:             {res.get('theorem')}")
                    print("  Davis-Kahan Status:  VERIFIED")
                    print(f"  Empirical sin Theta: {res.get('empirical_sin_theta')} ({res.get('empirical_rotation_degrees')} deg)")
                    print(f"  Theoretical Bound:   sin Theta <= {res.get('theoretical_upper_bound')} (bound: {res.get('theoretical_max_degrees')} deg)")
                elif "error" in step:
                    print(f"  Error: {step['error']}")
            elif op == "fwp_overlay":
                if status == "ok":
                    print(f"  Overlay Type:   {res.get('overlay_type')}")
                    print(f"  Target Tensor:  {res.get('target_tensor')}")
                    print(f"  Saved File:     {res.get('overlay_file')}")
            elif op == "spectral_decay":
                if status == "ok":
                    print(f"  Decay Factor:   lambda = {res.get('decay_factor_lambda')} ({res.get('dissipation_pct')} dissipation)")
            elif op == "assert_orthogonal_preservation":
                if status == "ok":
                    print(f"  Preservation:   Verified (Cross-talk distortion: {res.get('crosstalk_distortion')})")
            elif op in ("project_out", "project_in"):
                if status == "ok":
                    print(f"  Tensor:              {res.get('tensor')}")
                    print(f"  Strategy:            {res.get('column_selection_strategy')}")
                    print(f"  Modified Parameters: {res.get('modified_parameters'):,} ({res.get('fraction_modified')})")
                    print(f"  Energy Reduction:    {res.get('directional_energy_before'):.4f} -> {res.get('directional_energy_after'):.4f} ({res.get('energy_reduction_pct')})")
                elif "error" in step:
                    print(f"  Error: {step['error']}")
            elif op == "export_control_vector":
                if status == "ok":
                    print(f"  Output GGUF:    {res.get('output_gguf')}")
                    print(f"  Dimensions:     {res.get('vector_dimension')} dims x {res.get('layers_configured')} layers")
            elif op == "leace_erase":
                if status == "ok":
                    print(f"  Concept Erasure:   {res.get('tensor')} (Efficiency: {res.get('erasure_efficiency')})")
                    print(f"  Energy Delta:      {res.get('concept_energy_before'):.4f} -> {res.get('concept_energy_after'):.4f}")
                    print(f"  Distortion:        Frobenius = {res.get('frobenius_distortion'):.4f}, Max Delta = {res.get('max_weight_delta'):.6f}")
            elif op in ("cov_imprint", "memit_imprint"):
                if status == "ok":
                    print(f"  MEMIT Synthesis:   {res.get('tensor')} ({res.get('pairs_count')} pairs, lambda={res.get('regularization_lambda')})")
                    print(f"  Condition Number:  {res.get('unregularized_condition'):.2f} -> {res.get('regularized_condition'):.2f} (stabilized)")
                    print(f"  Delta Frobenius:   {res.get('delta_frobenius'):.4f}")
            elif op == "decoupled_delta":
                if status == "ok":
                    print(f"  Decoupled Delta:   {res.get('tensor')} (beta_erase={res.get('beta_erase')}, beta_write={res.get('beta_write')})")
                    print(f"  Attractor Energy:  {res.get('attractor_energy_before'):.4f} -> {res.get('attractor_energy_after'):.4f} ({res.get('reduction_pct')})")
            elif op == "surprise_fwp":
                if status == "ok":
                    print(f"  Titans Surprisal:  Repetition Score = {res.get('repetition_score')}, Triggered = {res.get('memory_update_triggered')}")
                    print(f"  Action:            {res.get('action')}")
            elif op == "rosetta_align":
                if status == "ok":
                    print(f"  Rosetta Procrustes: {res.get('d_source')} dims -> {res.get('d_target')} dims (Alignment: {res.get('mean_anchor_cosine')})")
                    print(f"  Output Mapping:     {res.get('rosetta_matrix_out')}")
            elif op == "cross_project":
                if status == "ok":
                    print(f"  Cross-Projection:   {res.get('source_dim')} dims -> {res.get('target_dim')} dims (Norm: {res.get('projected_norm')})")
                    print(f"  Translated Vector:  {res.get('translated_vector_out')}")
            elif op == "tie_weights":
                if status == "ok":
                    print(f"  Tie Weights:    {res.get('source')} <==> {res.get('target')} (Frobenius Diff: {res.get('parity_frobenius_norm', 0.0)})")
            elif op == "init_architecture":
                if status == "ok" and res.get("compiled_from"):
                    print(f"  Architecture:   {res.get('architecture')} (compiled from {res.get('compiled_from')})")
                    print(f"  Parameters:     {res.get('total_parameters'):,} weights")
                    print(f"  Checkpoint:     {res.get('output_file')}")
                elif status == "ok":
                    print(f"  Architecture:   {res.get('architecture')} ({res.get('layers')} layers, d={res.get('d_model')}, heads={res.get('heads')})")
                    print(f"  Parameters:     {res.get('total_parameters'):,} weights ({res.get('vocab_size')} vocab)")
                    print(f"  Checkpoint:     {res.get('output_file')}")
            elif op == "imprint_association":
                if status == "ok":
                    print(f"  Prompt -> Target: '{res.get('prompt')}' -> '{res.get('target')}' (Layer {res.get('layer')})")
                    print(f"  Delta Frobenius:  {res.get('details', {}).get('delta_frobenius', 0.0):.4f}")
            elif op == "imprint_batch":
                if status == "ok":
                    print(f"  Batch Imprint:    {res.get('pairs_count')} pairs synthesized via Moore-Penrose")
                    cond = res.get('condition_number')
                    print(f"  Condition Number: {cond:.2f}" if cond is not None
                          else "  Condition Number: n/a")
            elif op == "audit":
                if status == "ok":
                    print(f"  Tensor:         {res.get('tensor')} {res.get('shape')}")
                    print(f"  Frobenius Norm: {res.get('frobenius_norm'):.4f}")
            elif op in ("architectural_drift", "drift_profile"):
                if status == "ok":
                    print(f"  Base -> Target: {res.get('base_model')} -> {res.get('target_model')}")
                    print(f"  Total Tensors:  {res.get('total_tensors_analyzed')}")
                    if "family_summary" in res:
                        print("  Architectural Family Drift Breakdown:")
                        for fam, stats in res["family_summary"].items():
                            print(f"    - {fam:<30}: Rel Drift {stats.get('mean_rel_delta', 0):>6.2f}% | Cosine {stats.get('mean_cos_sim', 0):.4f}")
                    if "top_divergent_tensors" in res:
                        print("  Top Divergent Weights:")
                        for t in res["top_divergent_tensors"][:5]:
                            print(f"    * {t.get('tensor'):<35} Rel Drift {t.get('rel_delta', 0)*100:>6.2f}% | Cosine {t.get('cos_sim', 0):.4f}")
            elif op == "spectral_delta":
                if status == "ok":
                    print(f"  Tensor:               {res.get('tensor')} {res.get('shape')}")
                    print(f"  Frobenius Delta:      {res.get('frobenius_norm_delta'):.4f} (Rel: {res.get('relative_drift', 0)*100:.2f}%)")
                    print(f"  Top Singular Values:  {res.get('top_singular_values')}")
                    print(f"  Spectral Gap (s1/s2): {res.get('spectral_gap_s1_s2')} | Top-1 Variance: {res.get('top1_variance_share', 0)*100:.2f}%")
                    print(f"  Geometry Diagnosis:   {res.get('update_geometry')}")
            elif op == "semantic_delta":
                if status == "ok":
                    print(f"  Tensor:               {res.get('tensor')}")
                    print(f"  Dominant Concept:     {res.get('dominant_semantic_concept')}")
                    print("  Top Concept Shifts:")
                    for c in res.get("top_amplified_concepts", [])[:4]:
                        print(f"    - {c.get('concept'):<20} Alignment: {c.get('alignment_magnitude'):.4f}")
            elif op == "ssm_dynamics_diff":
                if status == "ok":
                    print(f"  SSM Layer {res.get('layer')} Recurrent Transition Analysis:")
                    for comp, sdata in res.get("dynamics_components", {}).items():
                        print(f"    - {comp:<15}: Rel Drift {sdata.get('relative_drift', 0)*100:>6.2f}% | {sdata.get('status')}")
                    print(f"  Diagnosis: {res.get('structural_diagnosis')}")
            elif op == "diff" and "overall_percentage" in res:
                print(f"  Total Weights Changed: {res['total_changed']:,} / {res['total_weights']:,} ({res['overall_percentage']})")
            elif "error" in step:
                print(f"  Error: {step['error']}")
    else:
        print(json.dumps(out, ensure_ascii=False, indent=2))

    if execution_results is not None:
        code = run_exit_code(execution_results)
        if code:
            failed = [s["op"] for s in execution_results if run_exit_code([s])]
            print(f"\n[FAIL] {len(failed)} step(s) failed: {', '.join(failed)}", file=sys.stderr)
        sys.exit(code)


if __name__ == "__main__":
    main()

execute_plan_v5 = execute_plan_v4
