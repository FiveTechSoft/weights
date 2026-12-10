"""test_wsplang_stub_ops.py — Round 35: audit of the two declared stub ops.

- `leace_erase`: the op already computes exact LEACE when a covariance
  file is supplied, and the identity-covariance projection otherwise
  (exact zero leakage in both branches; the weight-Gram proxy lives in
  `nanowsp2_runtime.leace_erase_concept`, not in this op). What was
  broken: a missing `covariance=`/`cov=` file was silently ignored at
  --check (the key was not in `file_keys`) and at run (the op fell back
  to the identity projection with byte-identical output to the
  no-covariance run). Both holes are closed here and pinned by tests.
- `surprise_fwp`: a lexical repetition heuristic, not neural Titans
  surprisal, and it synthesises no live overlay. The spec does not
  define the surprisal metric, the threshold units, or the overlay
  semantics, so the heuristic is pinned as-is, not re-implemented.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import wsplang  # noqa: E402


def _fixture(tmp_path):
    """Mirror tests/test_wsplang_v5.py: W [64, 128], u 64-dim, cov [64, 64]."""
    np.random.seed(42)
    torch.manual_seed(42)
    u_raw = np.random.randn(64).astype(np.float32)
    u_vec = u_raw / np.linalg.norm(u_raw)
    u_file = tmp_path / "u_concept.npz"
    np.savez(u_file, u=u_vec)
    cov = np.diag(np.linspace(0.5, 4.0, 64).astype(np.float32))
    cov_file = tmp_path / "cov.npz"
    np.savez(cov_file, cov=cov)
    W = torch.randn(64, 128, dtype=torch.float32)
    save_file({"layers.1.mlp_out.weight": W.clone()}, str(tmp_path / "model.safetensors"))
    return u_vec, u_file, cov_file


def _run_leace(tmp_path, extra_args, out_name):
    code = f"""experiment test_leace_stub:
budgets:
    allow_write = true
    allow_stubs = true
steps:
    step leace_erase layers.1.mlp_out.weight vector={tmp_path}/u_concept.npz {extra_args}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(
        plan, prog, model_path=str(tmp_path),
        out_dir=str(tmp_path / out_name), dry_run=False,
    )


def test_leace_erase_missing_covariance_fails_check(tmp_path):
    """Round 35: covariance=/cov= was missing from file_keys, so --check
    passed with the file absent (same class as rounds 20-21/25-26)."""
    for key in ("covariance", "cov"):
        code = f"""experiment test_leace_missing_cov:
budgets:
    allow_write = true
    allow_stubs = true
steps:
    step leace_erase layers.1.mlp_out.weight vector={tmp_path}/u_concept.npz {key}={tmp_path}/missing_cov.npz
"""
        prog = wsplang.parse_args_lines(code)
        steps, _ = wsplang.validate(prog)
        errors, _warnings = wsplang.check_feasibility(prog, steps)
        assert any(
            "artefacto inexistente" in e and "missing_cov.npz" in e
            for e in errors
        ), f"{key}= missing file not flagged: {errors}"


def test_leace_erase_missing_covariance_fails_run(tmp_path):
    """Round 35: the op silently ignored a missing covariance file and
    ran the identity-covariance fallback (byte-identical output to the
    no-covariance run on 1ec4042). Now it errors naming the file."""
    _fixture(tmp_path)
    results = _run_leace(tmp_path, f"cov={tmp_path}/missing_cov.npz", "leace_missing_out")
    assert len(results) == 1
    assert results[0]["status"] == "error"
    assert "Covariance file not found" in results[0]["error"]
    assert "missing_cov.npz" in results[0]["error"]


def test_leace_erase_covariance_is_consumed(tmp_path):
    """A supplied covariance changes the erased weights (it is not
    ignored) while keeping exact zero leakage, as the spec requires."""
    u_vec, _u_file, _cov_file = _fixture(tmp_path)
    res_cov = _run_leace(tmp_path, f"covariance={tmp_path}/cov.npz", "leace_cov_out")
    res_plain = _run_leace(tmp_path, "", "leace_plain_out")
    assert res_cov[0]["status"] == "stub_result"
    assert res_plain[0]["status"] == "stub_result"
    W_cov = load_file(str(tmp_path / "leace_cov_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    W_plain = load_file(str(tmp_path / "leace_plain_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    assert float(np.max(np.abs(W_cov - W_plain))) > 0.1
    assert float(np.linalg.norm(u_vec @ W_cov)) < 1e-5
    assert float(np.linalg.norm(u_vec @ W_plain)) < 1e-5
    assert res_cov[0]["result"]["erasure_efficiency"] == "100.0000%"


def test_leace_erase_without_covariance_is_exact_zero_leakage(tmp_path):
    """The no-covariance fallback is LEACE with Sigma = I: exact zero
    leakage (u^T W_new ~ 0), optimal only under isotropic features.
    It is not the weight-Gram proxy — that lives in
    nanowsp2_runtime.leace_erase_concept."""
    u_vec, _u_file, _cov_file = _fixture(tmp_path)
    results = _run_leace(tmp_path, "", "leace_iso_out")
    assert results[0]["status"] == "stub_result"
    assert results[0]["execution_state"] == "executed"
    assert results[0]["result"]["erasure_efficiency"] == "100.0000%"
    W_new = load_file(str(tmp_path / "leace_iso_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    assert float(np.linalg.norm(u_vec @ W_new)) < 1e-5


def _run_surprise(prompt, threshold, metric):
    code = f"""experiment test_surprise_stub:
budgets:
    allow_stubs = true
steps:
    step surprise_fwp prompt="{prompt}" threshold={threshold} metric={metric}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(plan, prog, dry_run=True)


def test_surprise_fwp_metric_is_recorded_not_used(tmp_path):
    """metric= is stored in the result but does not change the trigger:
    the op never computes neural surprisal, whatever metric is named."""
    rep = "ls app ls app ls app ls app"
    r_entropy = _run_surprise(rep, 2.0, "repetition_entropy")[0]
    r_surprise = _run_surprise(rep, 2.0, "perplexity_surprise")[0]
    assert r_entropy["status"] == "stub_result"
    assert r_entropy["result"]["metric"] == "repetition_entropy"
    assert r_surprise["result"]["metric"] == "perplexity_surprise"
    for key in ("repetition_score", "unique_ratio", "threshold",
                "memory_update_triggered", "action"):
        assert r_entropy["result"][key] == r_surprise["result"][key]


def test_surprise_fwp_threshold_clamps_at_one(tmp_path):
    """Threshold semantics as implemented (undocumented in the spec):
    threshold >= 1.0 clamps to a 0.5 repetition ratio, so threshold=2.0
    (the spec example) behaves exactly like threshold=0.5."""
    rep = "ls app ls app ls app ls app"
    r_2 = _run_surprise(rep, 2.0, "repetition_entropy")[0]
    r_05 = _run_surprise(rep, 0.5, "repetition_entropy")[0]
    assert r_2["result"]["threshold"] == r_05["result"]["threshold"] == 0.5
    assert r_2["result"]["memory_update_triggered"] is True
    assert r_2["result"]["action"] == "flag_repetition_detected"
    # Below 1.0 the threshold is used as given: 0.75 repetition triggers
    # at 0.3 but not at 0.9.
    assert _run_surprise(rep, 0.3, "repetition_entropy")[0]["result"]["memory_update_triggered"] is True
    assert _run_surprise(rep, 0.9, "repetition_entropy")[0]["result"]["memory_update_triggered"] is False


def test_surprise_fwp_produces_no_overlay(tmp_path):
    """The stub only flags: it writes no overlay file and hooks into no
    live generation loop (fwp_overlay itself only exports an .npz
    artifact, never patched into generation)."""
    results = _run_surprise("ls app ls app ls app ls app", 2.0, "repetition_entropy")
    assert len(results) == 1
    assert results[0]["status"] == "stub_result"
    assert results[0]["execution_state"] == "heuristic_trigger_only"
    assert "overlay_file" not in results[0]["result"]
    assert results[0]["result"]["action"] == "flag_repetition_detected"
