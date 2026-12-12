"""Round 48: AlphaEdit null-space projection of a delta file (spec 0.7 §9.13).

nullspace_project takes an existing delta (d_out, d_in) and constrains it
to the null space of a preserved set given as keys= samples (n, d_in) or
covariance= Sigma (d_in, d_in), reusing engine/nullspace_write.py's
projector. Every claim is measured on the written array: projector
nullity, delta survival and preserved perturbation before vs after.
Fixtures are tiny synthetic matrices.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "engine"))

from engine import wsplang  # noqa: E402


def _fixtures(tmp_path: Path, seed: int = 48, d_in: int = 64, d_out: int = 16,
              n: int = 40, rank: int = 8):
    """Preserved keys living in a known low-rank subspace (anisotropic,
    like real activations): exact null space has dimension d_in - rank."""
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.standard_normal((d_in, rank)))
    K = (rng.standard_normal((n, rank)) * np.linspace(4.0, 1.0, rank)) @ basis.T
    dW = rng.standard_normal((d_out, d_in)) * 0.01
    delta = tmp_path / "delta.npz"
    keys = tmp_path / "keys.npz"
    np.savez(delta, delta=dW)
    np.savez(keys, keys=K)
    return dW, K, basis, delta, keys


def _run(delta: Path, out: Path, extra: str, dry_run: bool = False):
    code = f"""experiment round48:
budgets:
    allow_write = true
steps:
    step nullspace_project delta={delta} {extra} out={out}
"""
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == []
    plan = wsplang.plan_run(prog, steps)
    return wsplang.execute_plan_v2(plan, prog, dry_run=dry_run)[0]


def _check(code: str):
    prog = wsplang.parse_args_lines(code)
    steps, errors = wsplang.validate(prog)
    assert errors == []
    return wsplang.check_feasibility(prog, steps)


def test_projection_nulls_preserved_keys(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    out = tmp_path / "out.npz"
    res = _run(delta, out, f"keys={keys} variance_keep=0.999999")
    r = res["result"]
    assert r["preserved_rank"] == 8
    assert r["kept_dim"] == 64 - 8
    assert r["projector_nullity"] < 1e-6
    assert r["preserved_perturbation_ratio"] < 1e-6
    assert r["preserved_perturbation_before"] > 0
    written = np.load(out)
    assert list(written.files)[0] == "delta"
    dW_proj = written["delta"]
    # Independent check: the written delta does not move preserved keys.
    assert np.linalg.norm(dW_proj @ K.T) < 1e-6 * np.linalg.norm(dW @ K.T)
    # And it is exactly the projection: removed part lies in span(basis).
    removed = dW - dW_proj
    assert np.linalg.norm(removed - (removed @ basis) @ basis.T) < 1e-9


def test_delta_survival_measured(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    out = tmp_path / "out.npz"
    r = _run(delta, out, f"keys={keys} variance_keep=0.999999")["result"]
    # Isotropic delta, 8 of 64 input dims removed: survival ~ sqrt(56/64).
    assert 0.8 < r["delta_survival_ratio"] < 1.0
    # Projection identity: cosine == survival ratio.
    assert r["delta_cosine"] == pytest.approx(r["delta_survival_ratio"], abs=1e-9)
    written = np.load(out)["delta"]
    assert np.linalg.norm(written) == pytest.approx(r["delta_norm_after"], rel=1e-12)


def test_covariance_path_matches_keys(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    sigma = (K.T @ K) / K.shape[0]
    cov = tmp_path / "sigma.npz"
    np.savez(cov, covariance=sigma)
    out_k, out_c = tmp_path / "out_k.npz", tmp_path / "out_c.npz"
    rk = _run(delta, out_k, f"keys={keys} variance_keep=0.999999")["result"]
    rc = _run(delta, out_c, f"covariance={cov} variance_keep=0.999999")["result"]
    assert rc["source"] == "covariance"
    assert rc["preserved_rank"] == rk["preserved_rank"] == 8
    assert rc["preserved_perturbation_ratio"] < 1e-6
    dk, dc = np.load(out_k)["delta"], np.load(out_c)["delta"]
    assert np.linalg.norm(dk - dc) < 1e-9 * np.linalg.norm(dk)


def test_variance_keep_threshold_effect(tmp_path):
    # Isotropic keys: no low-rank structure to exploit, so a lower
    # variance_keep preserves less and the perturbation ratio stays
    # visibly non-zero -- measured, not hidden.
    rng = np.random.default_rng(7)
    d_in, d_out, n = 64, 16, 200
    K = rng.standard_normal((n, d_in))
    dW = rng.standard_normal((d_out, d_in)) * 0.01
    delta, keys = tmp_path / "delta.npz", tmp_path / "keys.npz"
    np.savez(delta, delta=dW)
    np.savez(keys, keys=K)
    loose = _run(delta, tmp_path / "loose.npz",
                 f"keys={keys} variance_keep=0.5")["result"]
    tight = _run(delta, tmp_path / "tight.npz",
                 f"keys={keys} variance_keep=0.99 max_preserve_frac=1.0")["result"]
    assert loose["preserved_rank"] < tight["preserved_rank"]
    assert loose["preserved_perturbation_ratio"] > tight["preserved_perturbation_ratio"]
    assert loose["delta_survival_ratio"] > tight["delta_survival_ratio"]
    assert tight["preserved_variance_frac"] >= 0.99
    # With the default cap the rank stops at 0.75 * d_in and the kept
    # variance falls short of variance_keep -- reported, not hidden.
    capped = _run(delta, tmp_path / "capped.npz",
                  f"keys={keys} variance_keep=0.99")["result"]
    assert capped["preserved_rank"] == 48
    assert capped["preserved_variance_frac"] < 0.99


def test_max_preserve_frac_caps_rank(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path, rank=40)
    r = _run(delta, tmp_path / "out.npz",
             f"keys={keys} variance_keep=1.0 max_preserve_frac=0.25")["result"]
    assert r["preserved_rank"] == 16  # capped at 0.25 * 64
    assert r["kept_dim"] == 48


def test_rank_deficient_and_duplicate_keys(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path, rank=4)
    K_dup = np.vstack([K, K, K[:5]])  # duplicated rows, still rank 4
    keys_dup = tmp_path / "keys_dup.npz"
    np.savez(keys_dup, keys=K_dup)
    r = _run(delta, tmp_path / "out.npz",
             f"keys={keys_dup} variance_keep=0.999999")["result"]
    assert r["preserved_rank"] == 4
    assert r["preserved_perturbation_ratio"] < 1e-6


def test_missing_files_fail_check_and_run(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    out = tmp_path / "out.npz"
    for missing_arg, present in (
            (f"delta={tmp_path}/nope_delta.npz keys={keys}", "nope_delta"),
            (f"delta={delta} keys={tmp_path}/nope_keys.npz", "nope_keys"),
            (f"delta={delta} covariance={tmp_path}/nope_cov.npz", "nope_cov")):
        code = f"""experiment round48:
steps:
    step nullspace_project {missing_arg} out={out}
"""
        errors, _ = _check(code)
        assert any(present in e for e in errors), errors
        prog = wsplang.parse_args_lines(
            code.replace("steps:", "budgets:\n    allow_write = true\nsteps:"))
        steps, errors = wsplang.validate(prog)
        assert errors == []
        res = wsplang.execute_plan_v2(wsplang.plan_run(prog, steps), prog)[0]
        assert res["status"] == "error" and present in res["error"]


def test_missing_suffixless_files_fail_check(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    for missing_arg, present in (
            (f"delta={tmp_path}/nope_delta keys={keys}", "nope_delta"),
            (f"delta={delta} keys={tmp_path}/nope_keys", "nope_keys"),
            (f"delta={delta} covariance={tmp_path}/nope_cov", "nope_cov")):
        code = f"""experiment round48:
steps:
    step nullspace_project {missing_arg} out={tmp_path}/out.npz
"""
        errors, _ = _check(code)
        assert any(present in e for e in errors), errors


def test_shape_mismatch_fails_loudly(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    bad_keys = tmp_path / "bad_keys.npz"
    np.savez(bad_keys, keys=np.zeros((10, 32)))
    res = _run(delta, tmp_path / "out.npz", f"keys={bad_keys}")
    assert res["status"] == "error" and "keys must be" in res["error"]
    bad_cov = tmp_path / "bad_cov.npz"
    np.savez(bad_cov, covariance=np.eye(32))
    res = _run(delta, tmp_path / "out.npz", f"covariance={bad_cov}")
    assert res["status"] == "error" and "covariance must be" in res["error"]


def test_bad_args_fail_loudly(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    out = tmp_path / "out.npz"
    res = _run(delta, out, f"keys={keys} covariance={keys}")
    assert res["status"] == "error" and "exactly one of" in res["error"]
    res = _run(delta, out, "")
    assert res["status"] == "error" and "exactly one of" in res["error"]
    for extra in (f"keys={keys} variance_keep=0",
                  f"keys={keys} variance_keep=1.5",
                  f"keys={keys} variance_keep=abc",
                  f"keys={keys} max_preserve_frac=0",
                  f"keys={keys} max_preserve_frac=2"):
        res = _run(delta, out, extra)
        assert res["status"] == "error" and "nullspace_project" in res["error"]


def test_nonfinite_fails_loudly(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    bad = tmp_path / "bad_delta.npz"
    dW_bad = dW.copy()
    dW_bad[0, 0] = np.inf
    np.savez(bad, delta=dW_bad)
    res = _run(bad, tmp_path / "out.npz", f"keys={keys}")
    assert res["status"] == "error" and "non-finite" in res["error"]


def test_dry_run_writes_nothing_but_measures(tmp_path):
    dW, K, basis, delta, keys = _fixtures(tmp_path)
    out = tmp_path / "out.npz"
    res = _run(delta, out, f"keys={keys} variance_keep=0.999999", dry_run=True)
    assert res["execution_state"] == "simulated"
    assert res["result"]["written_to_disk"] is False
    assert res["result"]["preserved_perturbation_ratio"] < 1e-6
    assert not out.exists()
