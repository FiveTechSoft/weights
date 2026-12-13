"""test_wsplang_round53_activation_map.py — Round 53: Plato's Key
cross-model activation mapping with outlier-direction capping.

Background: Latent One (X post 2026-12-12) fitted a rotation at
layer 18 mapping Qwen3-8B hidden states into Qwen3-1.7B (13-dim
basis); one direction was at least 12,551x stronger than any other,
set by 8 of 155 facts with >100x hidden-state norms and carrying no
transferred answers, and capping it to the next direction's size
improved answer transfer 23.3 -> 25.6/34 mean across seeds (random
rotations flip 0). WSP-Lang had activation_covariance (rounds
41/46), spectral ops, retention_gate (51) and probes (44/45), but no
op could fit a donor->recipient map from paired dumps, report its
spectrum dominance and leverage, or cap a dominant direction
(round53/demo53_gap.py).

Semantics pinned here (spec 0.7 §9.18): `activation_map` reads
paired donor=/recipient= dumps (.npy, or first array of .npz; row i
pairs with row i), centres by fit-split medians, fits the orthogonal
Procrustes rotation of the cross-covariance (basis_dim= optionally
truncates to its top components), and writes out= .npz whose first
key is `rotation`. cap_multiple= attenuates dominant-direction
gains g_i = min(1, cap_multiple * s_{i+1} / s_i); without it the
artifact is the plain rotation. Held-out rows are every fifth row;
residuals are relative Frobenius, uncapped and capped. Missing
dumps fail --check (suffixed and suffix-less) and --run naming them;
unpaired rows, non-finite data and bad basis_dim/cap_multiple fail
loudly; dry run reads headers only. No transfer gain is claimed:
activation extraction and live patching are still missing.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import activation_map as amap  # noqa: E402
from engine import wsplang  # noqa: E402

PLANTED = [3, 57, 121, 200, 288, 355]


def _planted(seed=53, n=400, d1=64, d2=48):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d1, d2)))
    X = rng.normal(size=(n, d1))
    Y = X @ Q + 0.05 * rng.normal(size=(n, d2))
    a = rng.normal(size=d1)
    a /= np.linalg.norm(a)
    b = rng.normal(size=d2)
    b /= np.linalg.norm(b)
    for i in PLANTED:
        X[i] += 120.0 * a
        Y[i] += 120.0 * b
    return X, Y, Q


def _dumps(tmp_path, X, Y, suffix=".npy"):
    donor = tmp_path / f"donor{suffix}"
    recipient = tmp_path / f"recipient{suffix}"
    if suffix == ".npz":
        np.savez(donor, activations=X)
        np.savez(recipient, activations=Y)
    else:
        np.save(donor, X)
        np.save(recipient, Y)
    return donor, recipient


def _run_prog(tmp_path, steps_text, out_name="prod_out", dry_run=False):
    code = f"""experiment test_round53:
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
        out_dir=str(tmp_path / out_name), dry_run=dry_run)


def _check_prog(tmp_path, steps_text):
    code = f"""experiment test_round53_check:
budgets:
    allow_write = true
    allow_stubs = true
steps:
{steps_text}
"""
    prog = wsplang.parse_args_lines(code)
    steps, _ = wsplang.validate(prog)
    return wsplang.check_feasibility(prog, steps, model_arg=str(tmp_path))


# --- library maths ----------------------------------------------------

def test_identity_and_rotation_recovery():
    """Round 53: self-map is the identity and a planted rotation is
    recovered exactly (no noise, full basis, n > d)."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 32))
    fit = amap.fit_activation_map(X, X.copy())
    assert np.allclose(fit["rotation"], np.eye(32), atol=1e-10)
    assert fit["heldout_residual"] < 1e-10
    Q, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    fit = amap.fit_activation_map(X, X @ Q)
    # Median centering is not linear, so recovery is approximate
    # (mean centering would be exact but lets outlier rows shift the
    # origin -- the rows this op exists to audit).
    assert np.allclose(fit["rotation"], Q, atol=0.01)
    assert fit["heldout_residual"] < 0.05


def test_cap_gains_formula_and_bounds():
    """Round 53: gains are min(1, cap_multiple * s_next / s), in
    (0, 1], last gain 1; a multiple above the dominance is a no-op;
    bad multiples fail loudly."""
    s = np.array([1000.0, 10.0, 9.0, 1.0])
    g = amap.cap_gains(s, 1.0)
    assert np.allclose(g, [0.01, 0.9, 1.0 / 9.0, 1.0])
    assert np.all((g > 0) & (g <= 1.0))
    assert np.allclose(amap.cap_gains(s, 1000.0), np.ones(4))
    assert np.allclose(amap.dominance_ratios(s), [100.0, 10.0 / 9.0, 9.0])
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="cap_multiple"):
            amap.cap_gains(s, bad)


def test_planted_outlier_dominance_leverage_and_capping():
    """Round 53: 6 planted rows with >100x norms dominate the
    spectrum (>100x), hold almost all top-direction leverage, and
    capping at the next direction's size improves held-out residual
    (measured 0.348 -> 0.316) while fit residual worsens -- the
    Latent One pattern in miniature."""
    X, Y, _ = _planted()
    uncapped = amap.fit_activation_map(X, Y)
    capped = amap.fit_activation_map(X, Y, cap_multiple=1.0)
    assert uncapped["dominance_ratios"][0] > 100.0
    assert uncapped["cap_applied"] is False
    assert capped["cap_applied"] is True
    assert capped["gains"][0] < 0.01
    lev = capped["leverage_donor"]
    assert set(lev["top_rows"][:6]) == set(PLANTED)
    assert sum(lev["top_shares"][:6]) > 0.95
    assert lev["rows_to_half"] <= 6
    assert capped["heldout_residual"] < capped["heldout_residual_uncapped"]
    assert capped["fit_residual"] > capped["fit_residual_uncapped"]
    assert np.allclose(capped["rotation_uncapped"],
                       uncapped["rotation"], atol=1e-12)


def test_basis_dim_truncation():
    """Round 53: basis_dim truncates spectrum/gains and the map rank;
    out-of-range basis_dim fails loudly naming the bound."""
    X, Y, _ = _planted()
    fit = amap.fit_activation_map(X, Y, basis_dim=13, cap_multiple=1.0)
    assert fit["singular_values"].shape == (13,)
    assert fit["gains"].shape == (13,)
    assert fit["rotation"].shape == (64, 48)
    assert np.linalg.matrix_rank(fit["rotation"]) <= 13
    for bad in (0, 49, -1):
        with pytest.raises(ValueError, match="basis_dim"):
            amap.fit_activation_map(X, Y, basis_dim=bad)


def test_library_rejects_unpaired_nonfinite_and_tiny():
    """Round 53: unpaired row counts, non-finite data and fewer than
    10 paired rows fail loudly naming the problem."""
    X, Y, _ = _planted()
    with pytest.raises(ValueError, match="same row count"):
        amap.fit_activation_map(X, Y[:-1])
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        amap.fit_activation_map(bad, Y)
    with pytest.raises(ValueError, match="at least 10"):
        amap.fit_activation_map(X[:9], Y[:9])
    with pytest.raises(ValueError, match="2-D"):
        amap.fit_activation_map(X[:, 0], Y)


# --- op through programs ----------------------------------------------

def test_op_writes_artifact_first_key_rotation(tmp_path):
    """Round 53: the op writes out= .npz with `rotation` first,
    figures matching the library, inputs untouched."""
    X, Y, _ = _planted()
    donor, recipient = _dumps(tmp_path, X, Y)
    before = (donor.read_bytes(), recipient.read_bytes())
    out = tmp_path / "map.npz"
    results = _run_prog(
        tmp_path,
        f"    step activation_map donor={donor} recipient={recipient} "
        f"cap_multiple=1.0 out={out}")
    assert results[0]["status"] == "ok"
    r = results[0]["result"]
    assert r["dominance_ratio_top"] > 100.0
    assert r["cap_applied"] is True and r["weights_modified"] is False
    assert r["heldout_residual"] < r["heldout_residual_uncapped"]
    assert set(r["leverage_donor"]["top_rows"][:6]) == set(PLANTED)
    with np.load(out) as data:
        assert data.files[0] == "rotation"
        assert data["rotation"].shape == (64, 48)
        assert float(data["heldout_residual"]) == pytest.approx(
            r["heldout_residual"])
        assert int(data["cap_applied"]) == 1
    assert (donor.read_bytes(), recipient.read_bytes()) == before


def test_op_without_cap_is_plain_rotation(tmp_path):
    """Round 53: without cap_multiple the artifact map is the plain
    orthogonal rotation (orthonormal columns), cap_applied false."""
    X, Y, _ = _planted()
    donor, recipient = _dumps(tmp_path, X, Y, suffix=".npz")
    out = tmp_path / "map.npz"
    results = _run_prog(
        tmp_path,
        f"    step activation_map donor={donor} recipient={recipient} "
        f"out={out}")
    assert results[0]["status"] == "ok"
    assert results[0]["result"]["cap_applied"] is False
    with np.load(out) as data:
        W = data["rotation"]
        assert np.allclose(W, data["rotation_uncapped"])
        assert np.allclose(W.T @ W, np.eye(48), atol=1e-10)


def test_missing_dumps_fail_check_and_run(tmp_path):
    """Round 53: missing donor/recipient fail --check suffixed and
    suffix-less, and --run naming the file."""
    X, Y, _ = _planted()
    donor, recipient = _dumps(tmp_path, X, Y)
    cases = [
        (f"donor={tmp_path}/nope.npy recipient={recipient}", "nope.npy"),
        (f"donor={donor} recipient={tmp_path}/nope.npy", "nope.npy"),
        (f"donor={tmp_path}/nope recipient={recipient}", "nope"),
        (f"donor={donor} recipient={tmp_path}/nope", "nope"),
    ]
    for i, (args, needle) in enumerate(cases):
        step = f"    step activation_map {args} out={tmp_path}/o{i}.npz"
        errors, _ = _check_prog(tmp_path, step)
        assert any(needle in e for e in errors), (step, errors)
        results = _run_prog(tmp_path, step, out_name=f"prod_case{i}")
        assert results[0]["status"] != "ok", step
        assert needle in str(results[0].get("error", "")), (step, results[0])
        assert not (tmp_path / f"o{i}.npz").exists()


def test_bad_arguments_fail_check_and_run(tmp_path):
    """Round 53: bad cap_multiple/basis_dim and unpaired dumps fail
    --check and --run naming the argument."""
    X, Y, _ = _planted()
    donor, recipient = _dumps(tmp_path, X, Y)
    short = tmp_path / "short.npy"
    np.save(short, Y[:-1])
    cases = [
        (f"donor={donor} recipient={recipient} cap_multiple=0", "cap_multiple"),
        (f"donor={donor} recipient={recipient} cap_multiple=-2", "cap_multiple"),
        (f"donor={donor} recipient={recipient} cap_multiple=abc", "cap_multiple"),
        (f"donor={donor} recipient={recipient} basis_dim=0", "basis_dim"),
        (f"donor={donor} recipient={recipient} basis_dim=99", "basis_dim"),
        (f"donor={donor} recipient={recipient} basis_dim=1.5", "basis_dim"),
        (f"donor={donor} recipient={short}", "row count"),
    ]
    for i, (args, needle) in enumerate(cases):
        step = f"    step activation_map {args} out={tmp_path}/o{i}.npz"
        errors, _ = _check_prog(tmp_path, step)
        assert any(needle in e for e in errors), (step, errors)
        results = _run_prog(tmp_path, step, out_name=f"prod_bad{i}")
        assert results[0]["status"] != "ok", step
        assert needle in str(results[0].get("error", "")), (step, results[0])


def test_nonfinite_dump_fails_run(tmp_path):
    """Round 53: non-finite dump values fail --run naming the dump."""
    X, Y, _ = _planted()
    X[10, 3] = np.nan
    donor, recipient = _dumps(tmp_path, X, Y)
    step = (f"    step activation_map donor={donor} recipient={recipient} "
            f"out={tmp_path}/o.npz")
    results = _run_prog(tmp_path, step)
    assert results[0]["status"] != "ok"
    assert "non-finite" in str(results[0].get("error", ""))


def test_dry_run_headers_only_writes_nothing(tmp_path):
    """Round 53: dry run reports shapes from headers, simulated,
    and writes no artifact."""
    X, Y, _ = _planted()
    donor, recipient = _dumps(tmp_path, X, Y)
    out = tmp_path / "map.npz"
    results = _run_prog(
        tmp_path,
        f"    step activation_map donor={donor} recipient={recipient} "
        f"cap_multiple=1.0 out={out}",
        dry_run=True)
    r = results[0]["result"]
    assert r["execution_state"] == "simulated"
    assert r["written_to_disk"] is False
    assert r["n_samples"] == 400 and r["donor_dim"] == 64
    assert not out.exists()


def test_registry_tier_and_backend():
    """Round 53: activation_map is experimental, read-only, any
    backend, with its argument schema registered."""
    entry = wsplang.OP_REGISTRY["activation_map"]
    assert entry["implemented"] is True
    assert entry["read_only"] is True
    assert entry["tier"] == "experimental"
    assert entry["backend"] == "any"
    assert entry["arguments"]["required"] == {"donor", "recipient", "out"}
