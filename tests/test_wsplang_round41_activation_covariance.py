"""test_wsplang_round41_activation_covariance.py — Round 41: the covariance
producer that unlocks exact LEACE.

Background (rounds 35-36, spec 0.5 §2.1): `leace_erase` is exact when a
covariance file is supplied, and falls back to Sigma = I otherwise
(leakage exactly zero in both branches, but optimality only under
isotropic features). What blocked calling it "exact LEACE" without
qualification was that no op produced Sigma = E[xx^T] from activations.
The new op `activation_covariance` does that from an activations file
(rows are samples, (n, d)); the repo still has no forward-pass
activation extraction from a real model, so activations are supplied as
a file, exactly as `jepa_steer` already does with `activations=` /
`probe_activations=`.

Semantics pinned here (spec 0.7 §9.6): by default Sigma = (X^T X) / n,
uncentred, as §2.1 defines E[xx^T]; `centered=true` subtracts the sample
mean first (population second moment of the centred data, divided by n).
The output .npz has `covariance` as its first key — the key `leace_erase`
reads — plus `n_samples`, `dim` and `centered`.

One correction to an intuition, pinned by test 4: with the true Sigma
the Frobenius distortion of W can be LARGER than with Sigma = I (on the
round-35 fixture: 12.3527 vs 11.3012, leakage ~2e-6 in both, max |dW| =
0.4290), and so can the expected distortion E_x[||P x - x||^2] (2.61 vs
2.19 on the same fixture). What the true Sigma adds is not less
distortion but the LEACE condition itself: P Sigma u = 0 — the erased
representation is uncorrelated with the concept score, so the concept
cannot be linearly recovered from it (||P_Sigma Sigma u|| ~ 2e-7 vs
||P_I Sigma u|| ~ 0.96); the Sigma = I version only zeroes u^T W.
Stated precisely: P_Sigma minimises E_x[||P x - x||^2] among maps
satisfying P Sigma u = 0, not among maps that merely satisfy
u^T P x = 0 (the latter alone is minimised by the isotropic
projection). The §2.1 optimality sentence is corrected in this sense
by the round-41 note there — and that is what the tests assert.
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
    """Mirror tests/test_wsplang_stub_ops.py (W [64, 128], u 64-dim) plus
    activations X (256, 64) drawn from N(0, Sigma_true)."""
    np.random.seed(42)
    torch.manual_seed(42)
    u_raw = np.random.randn(64).astype(np.float32)
    u_vec = u_raw / np.linalg.norm(u_raw)
    u_file = tmp_path / "u_concept.npz"
    np.savez(u_file, u=u_vec)
    W = torch.randn(64, 128, dtype=torch.float32)
    save_file({"layers.1.mlp_out.weight": W.clone()}, str(tmp_path / "model.safetensors"))
    sigma_true = np.diag(np.linspace(0.5, 4.0, 64).astype(np.float64))
    rng = np.random.default_rng(42)
    X = rng.multivariate_normal(np.zeros(64), sigma_true, size=256)
    acts_npz = tmp_path / "acts.npz"
    np.savez(acts_npz, activations=X.astype(np.float32))
    acts_npy = tmp_path / "acts.npy"
    np.save(acts_npy, X.astype(np.float32))
    # Return X as the float32-rounded values the op actually reads, so
    # the direct (X^T X) / n computation matches bit-for-bit.
    return u_vec, X.astype(np.float32).astype(np.float64), sigma_true


def _run_prog(tmp_path, steps_text, out_name, dry_run=False):
    code = f"""experiment test_round41:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert not errors, f"Validation errors: {errors}"
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v4(
        plan, prog, model_path=str(tmp_path),
        out_dir=str(tmp_path / out_name), dry_run=dry_run,
    )


def _check_prog(tmp_path, steps_text):
    code = f"""experiment test_round41_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


def test_sigma_matches_direct_computation_npz(tmp_path):
    """Round 41: Sigma from a .npz activations file equals (X^T X) / n."""
    _u, X, _sig = _fixture(tmp_path)
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npz out={tmp_path}/cov.npz",
                        "prod_npz_out")
    assert len(results) == 1
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[0]["result"]["n_samples"] == 256
    assert results[0]["result"]["dim"] == 64
    assert results[0]["result"]["centered"] is False
    assert results[0]["result"]["written_to_disk"] is True
    with np.load(tmp_path / "cov.npz") as data:
        assert data.files[0] == "covariance"
        sigma = data["covariance"]
    assert sigma.shape == (64, 64)
    assert np.allclose(sigma, (X.T @ X) / X.shape[0], rtol=1e-9, atol=1e-12)


def test_sigma_matches_direct_computation_npy(tmp_path):
    """Round 41: same computation from a .npy activations file."""
    _u, X, _sig = _fixture(tmp_path)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npy out={tmp_path}/cov_npy.npz",
              "prod_npy_out")
    with np.load(tmp_path / "cov_npy.npz") as data:
        sigma = data["covariance"]
    assert np.allclose(sigma, (X.T @ X) / X.shape[0], rtol=1e-9, atol=1e-12)


def test_centered_sigma(tmp_path):
    """Round 41: centered=true subtracts the sample mean first (divided
    by n, the population second moment of the centred data)."""
    _u, X, _sig = _fixture(tmp_path)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npz out={tmp_path}/cov_c.npz centered=true",
              "prod_c_out")
    with np.load(tmp_path / "cov_c.npz") as data:
        sigma = data["covariance"]
        assert int(data["centered"]) == 1
    Xc = X - X.mean(axis=0, keepdims=True)
    assert np.allclose(sigma, (Xc.T @ Xc) / X.shape[0], rtol=1e-9, atol=1e-12)


def test_produced_sigma_consumed_by_leace_erase(tmp_path):
    """Round 41, end to end in ONE program: the producer writes the .npz
    and leace_erase consumes it as covariance= (the producer's out= is
    registered in generated_paths, so --check passes the second step).
    Leakage stays < 1e-5, and the produced Sigma enforces the LEACE
    condition P Sigma u = 0, which the Sigma = I projection does not —
    while the Frobenius distortion of W itself is larger with the true
    Sigma, as the spec note says."""
    u_vec, X, _sigma_true = _fixture(tmp_path)
    steps = (f"    step activation_covariance activations={tmp_path}/acts.npz out={tmp_path}/cov_prod.npz\n"
             f"    step leace_erase layers.1.mlp_out.weight vector={tmp_path}/u_concept.npz "
             f"covariance={tmp_path}/cov_prod.npz")
    errors, _warnings = _check_prog(tmp_path, steps)
    assert not errors, f"--check must pass the producer->leace chain: {errors}"
    results = _run_prog(tmp_path, steps, "e2e_out")
    assert len(results) == 2
    assert results[0]["execution_state"] == "artifact_exported"
    assert results[1]["status"] == "stub_result"
    assert results[1]["result"]["erasure_efficiency"] == "100.0000%"
    # The produced Sigma is the direct computation on the same X.
    with np.load(tmp_path / "cov_prod.npz") as data:
        sigma_prod = data["covariance"]
    assert np.allclose(sigma_prod, (X.T @ X) / X.shape[0], rtol=1e-9, atol=1e-12)
    W_cov = load_file(str(tmp_path / "e2e_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    assert float(np.linalg.norm(u_vec @ W_cov)) < 1e-5
    # Sigma = I comparison run.
    res_plain = _run_prog(tmp_path,
                          f"    step leace_erase layers.1.mlp_out.weight vector={tmp_path}/u_concept.npz",
                          "e2e_iso_out")
    assert res_plain[0]["status"] == "stub_result"
    W_plain = load_file(str(tmp_path / "e2e_iso_out" / "model.safetensors"))["layers.1.mlp_out.weight"].numpy()
    assert float(np.linalg.norm(u_vec @ W_plain)) < 1e-5
    assert float(np.max(np.abs(W_cov - W_plain))) > 0.1  # they really differ (round 35: 0.429)
    # The LEACE condition itself: P Sigma u = 0 — the erased
    # representation is uncorrelated with the concept score, so the
    # concept cannot be linearly recovered from it. The Sigma = I
    # projection only zeroes u^T W; it leaves ||P_I Sigma u|| ~ 1.
    u_t = torch.from_numpy(u_vec).float()
    P_cov = wsplang.compute_leace_projection(u_t, sigma=torch.from_numpy(sigma_prod).float())
    P_I = wsplang.compute_leace_projection(u_t, sigma=None)
    sig_t = torch.from_numpy(sigma_prod).float()
    assert float(torch.norm(P_cov @ sig_t @ u_t)) < 1e-5
    assert float(torch.norm(P_I @ sig_t @ u_t)) > 0.1


def test_first_key_is_covariance(tmp_path):
    """Round 41: leace_erase reads the FIRST key of the .npz, so the
    producer must put `covariance` first (before n_samples/dim)."""
    _u, _X, _sig = _fixture(tmp_path)
    _run_prog(tmp_path,
              f"    step activation_covariance activations={tmp_path}/acts.npz out={tmp_path}/cov_keys.npz",
              "prod_keys_out")
    with np.load(tmp_path / "cov_keys.npz") as data:
        assert data.files[0] == "covariance"
        assert set(data.files) == {"covariance", "n_samples", "dim", "centered"}


def test_missing_activations_fails_check_suffixed(tmp_path):
    """Round 41: activations= is in file_keys, so --check fails with the
    file absent (rounds 35-40 file discipline)."""
    _u, _X, _sig = _fixture(tmp_path)
    errors, _warnings = _check_prog(
        tmp_path,
        f"    step activation_covariance activations={tmp_path}/missing_acts.npz out={tmp_path}/cov.npz")
    assert any("artefacto inexistente" in e and "missing_acts.npz" in e for e in errors), errors


def test_missing_activations_fails_check_suffixless(tmp_path):
    """Round 41: same, without a file suffix (round-38 suffix-less table)."""
    _u, _X, _sig = _fixture(tmp_path)
    errors, _warnings = _check_prog(
        tmp_path,
        f"    step activation_covariance activations={tmp_path}/missing_acts out={tmp_path}/cov.npz")
    assert any("artefacto inexistente" in e and "missing_acts" in e for e in errors), errors


def test_missing_activations_fails_run(tmp_path):
    """Round 41: --run errors naming the file instead of silently
    producing nothing."""
    _u, _X, _sig = _fixture(tmp_path)
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/missing_acts.npz out={tmp_path}/cov.npz",
                        "prod_missing_out")
    assert len(results) == 1
    assert results[0]["status"] == "error"
    assert "Activations file not found" in results[0]["error"]
    assert "missing_acts.npz" in results[0]["error"]


def test_invalid_activations_fails_run(tmp_path):
    """Round 41: a non-2-D activations file, and one with non-finite
    values, both fail in --run instead of writing a bogus Sigma."""
    _u, _X, _sig = _fixture(tmp_path)
    bad_1d = tmp_path / "acts_1d.npz"
    np.savez(bad_1d, activations=np.random.randn(64).astype(np.float32))
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={bad_1d} out={tmp_path}/cov.npz",
                        "prod_bad1_out")
    assert results[0]["status"] == "error"
    assert "2-D" in results[0]["error"]
    bad_nan = tmp_path / "acts_nan.npz"
    arr = np.random.randn(16, 64).astype(np.float32)
    arr[3, 5] = np.nan
    np.savez(bad_nan, activations=arr)
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={bad_nan} out={tmp_path}/cov.npz",
                        "prod_badnan_out")
    assert results[0]["status"] == "error"
    assert "non-finite" in results[0]["error"]


def test_dry_run_simulated(tmp_path):
    """Round 41: with dry_run the op reports simulated and writes
    nothing (fwp_overlay precedent)."""
    _u, _X, _sig = _fixture(tmp_path)
    results = _run_prog(tmp_path,
                        f"    step activation_covariance activations={tmp_path}/acts.npz out={tmp_path}/cov_dry.npz",
                        "prod_dry_out", dry_run=True)
    assert len(results) == 1
    assert results[0]["status"] == "simulated"
    assert results[0]["execution_state"] == "simulated"
    assert results[0]["result"]["written_to_disk"] is False
    assert not (tmp_path / "cov_dry.npz").exists()
