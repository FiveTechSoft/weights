"""Round 62: permanent algebraic repair of the gated delta."""
import numpy as np
import pytest

from engine import permanent_delta as pd


def _setup(seed=0, n=60, d_in=24, d_out=10):
    rng = np.random.default_rng(seed)
    delta = rng.normal(size=(d_out, d_in))
    # two clusters along e0 so the gate separates them
    # shared common component plus a gate-direction offset on the
    # open cluster (a linear map cannot separate x from -x)
    X = 1.0 + rng.normal(size=(n, d_in)) * 0.05
    X[: n // 2, 0] += 3.0
    w = np.zeros(d_in)
    w[0] = 1.0
    return delta, X, w, 2.5, 0.1


def test_fit_permanent_approximates_gated_behaviour():
    delta, X, w, thr, temp = _setup()
    P, info = pd.fit_permanent_delta(delta, X, w, thr, temp,
                                     ridge_fraction=1e-8)
    err = pd.approximation_error(P, delta, X, w, thr, temp)
    assert P.shape == delta.shape
    assert info["n_fit_rows"] == len(X)
    # near-exact on fit rows and far closer than the ungated delta
    assert err["relative_rms"] < 0.05
    assert err["relative_rms"] < err["ungated_relative_rms"]


def test_fit_permanent_gate_open_recovers_delta():
    # gate forced open everywhere (threshold far below scores):
    # the permanent fit must return the delta itself
    delta, X, w, _, temp = _setup()
    P, _ = pd.fit_permanent_delta(delta, X, w, -1e6, temp,
                                  ridge_fraction=1e-10)
    np.testing.assert_allclose(P, delta, atol=1e-4)


def test_fit_permanent_gate_closed_shrinks_to_zero():
    delta, X, w, _, temp = _setup()
    P, info = pd.fit_permanent_delta(delta, X, w, 1e6, temp,
                                     ridge_fraction=1e-6)
    assert info["permanent_norm"] < 1e-6 * info["delta_norm"]


def test_fit_permanent_ridge_shrinks_norm():
    delta, X, w, thr, temp = _setup()
    _, small = pd.fit_permanent_delta(delta, X, w, thr, temp,
                                      ridge_fraction=1e-6)
    _, big = pd.fit_permanent_delta(delta, X, w, thr, temp,
                                    ridge_fraction=1.0)
    assert big["permanent_norm"] < small["permanent_norm"]


def test_fit_permanent_weights_change_the_fit():
    delta, X, w, thr, temp = _setup()
    weights = np.zeros(len(X))
    weights[: len(X) // 2] = 1.0  # only the gate-open cluster counts
    P, _ = pd.fit_permanent_delta(delta, X, w, thr, temp,
                                  ridge_fraction=1e-8, weights=weights)
    err_open = pd.approximation_error(P, delta, X[: len(X) // 2],
                                      w, thr, temp)
    assert err_open["relative_rms"] < 0.05


def test_nullspace_repair_annihilates_retention_keys():
    rng = np.random.default_rng(2)
    delta = rng.normal(size=(8, 32))
    keys = rng.normal(size=(5, 32))
    P = pd.nullspace_repair(delta, keys)
    np.testing.assert_allclose(keys @ P.T, 0.0, atol=1e-10)
    # directions orthogonal to the key span pass through untouched
    _, _, vt = np.linalg.svd(keys, full_matrices=True)
    orth = vt[5]
    np.testing.assert_allclose(P @ orth, delta @ orth, atol=1e-10)


def test_permanent_verdict_rule():
    controls = [0.001, 0.002, 0.003]
    ok = pd.permanent_verdict(-0.07, -0.004, 0.0095, controls, -0.0821)
    assert ok["permanent_success_claimed"]
    # retention worse than controls: no claim even with target kept
    bad = pd.permanent_verdict(-0.07, 0.005, 0.0095, controls, -0.0821)
    assert not bad["permanent_success_claimed"]
    assert bad["retention_beats_ungated"]
    assert not bad["retention_beats_controls"]
    # retention fine but target gain mostly lost: no claim
    lost = pd.permanent_verdict(-0.03, -0.004, 0.0095, controls, -0.0821)
    assert not lost["permanent_success_claimed"]
    assert not lost["keeps_declared_target_fraction"]


def test_permanent_delta_rejects_bad_inputs():
    delta, X, w, thr, temp = _setup()
    with pytest.raises(ValueError):
        pd.fit_permanent_delta(delta, X[:, :5], w, thr, temp)
    with pytest.raises(ValueError):
        pd.fit_permanent_delta(delta, X, w, thr, 0.0)
    with pytest.raises(ValueError):
        pd.fit_permanent_delta(delta, X, w, thr, temp,
                               ridge_fraction=-1.0)
    with pytest.raises(ValueError):
        pd.fit_permanent_delta(delta, X, w, thr, temp,
                               weights=np.zeros(len(X)))
    with pytest.raises(ValueError):
        pd.nullspace_repair(delta, np.zeros((3, 5)))
    with pytest.raises(ValueError):
        pd.approximation_error(delta, np.zeros_like(delta), X, w, thr, temp)
    with pytest.raises(ValueError):
        pd.permanent_verdict(-0.07, -0.004, 0.0095, [], -0.0821)
