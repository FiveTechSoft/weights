"""Round 64: epigenetic marks layer, closed-form fit, roadmap gate."""
import numpy as np
import pytest

from engine import epigenetic_marks as em


def _setup(seed=0, d_out=12, d_in=30, n=8):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(d_out, d_in)) / np.sqrt(d_in)
    K = rng.normal(size=(n, d_in))
    V = rng.normal(size=(n, d_out)) * 0.5
    return W, K, V


def test_mark_count_is_small_fraction():
    assert em.mark_count(896, 4864) == 6656
    assert em.mark_count(896, 4864) < 0.002 * 896 * 4864
    with pytest.raises(ValueError):
        em.mark_count(0, 10)


def test_input_gains_recover_planted_marks():
    W, K, _ = _setup(n=60)
    rng = np.random.default_rng(1)
    m_true = rng.normal(scale=0.3, size=W.shape[1])
    V = (K * m_true) @ W.T  # exactly W diag(m) k per row
    m = em.fit_input_gains(W, K, V, ridge_fraction=1e-8)
    np.testing.assert_allclose(m, m_true, atol=1e-4)


def test_retention_weight_shrinks_movement_on_retention_keys():
    W, K, V = _setup()
    rng = np.random.default_rng(2)
    R = rng.normal(size=(40, W.shape[1]))
    m_free = em.fit_input_gains(W, K, V, retention_keys=R,
                                retention_weight=0.0)
    m_tol = em.fit_input_gains(W, K, V, retention_keys=R,
                               retention_weight=10.0)
    move = lambda m: np.linalg.norm((R * m) @ W.T)  # noqa: E731
    assert move(m_tol) < move(m_free)


def test_output_marks_recover_planted_gains_and_bias():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(80, 9))
    o_true = rng.normal(scale=0.2, size=9)
    b_true = rng.normal(scale=0.1, size=9)
    resid = Y * o_true + b_true
    o, b = em.fit_output_marks(Y, resid, ridge_fraction=1e-8)
    np.testing.assert_allclose(o, o_true, atol=1e-5)
    np.testing.assert_allclose(b, b_true, atol=1e-5)


def test_marks_delta_matches_apply_marks():
    W, K, V = _setup()
    rng = np.random.default_rng(4)
    m = rng.normal(scale=0.2, size=W.shape[1])
    o = rng.normal(scale=0.2, size=W.shape[0])
    b = rng.normal(scale=0.1, size=W.shape[0])
    x = rng.normal(size=W.shape[1])
    dW = em.marks_delta(W, m, o)
    np.testing.assert_allclose(
        em.apply_marks(W, x, m, o, b), W @ x + dW @ x + b, atol=1e-12)
    # zero marks are the identity edit exactly
    np.testing.assert_array_equal(
        em.marks_delta(W, np.zeros(W.shape[1]), np.zeros(W.shape[0])),
        np.zeros_like(W))


def test_fit_rejects_bad_shapes_and_ridge():
    W, K, V = _setup()
    with pytest.raises(ValueError):
        em.fit_input_gains(W, K[:, :-1], V)
    with pytest.raises(ValueError):
        em.fit_input_gains(W, K, V, ridge_fraction=-1.0)
    with pytest.raises(ValueError):
        em.fit_output_marks(K, V)  # shape mismatch
    with pytest.raises(ValueError):
        em.marks_delta(W, np.zeros(3), np.zeros(W.shape[0]))


def test_choose_scale_fit_rule():
    sweep = [
        {"scale": 0.5, "target_mean_delta": -0.03,
         "retention_mean_delta": 0.001},
        {"scale": 1.0, "target_mean_delta": -0.08,
         "retention_mean_delta": 0.03},
        {"scale": 2.0, "target_mean_delta": -0.12,
         "retention_mean_delta": 0.01},
    ]
    assert em.choose_scale(sweep)["scale"] == 2.0
    assert em.choose_scale(sweep[:2]) is None


def test_marks_verdict_roadmap_gate():
    v = em.marks_verdict(-0.09, 0.002, -0.10, 0.010, -0.01)
    assert v["positive"]
    # gain too small: not equal, discard even with lower cost
    assert not em.marks_verdict(-0.05, 0.0, -0.10, 0.010, -0.01)["positive"]
    # cost not lower: discard
    assert not em.marks_verdict(-0.09, 0.012, -0.10, 0.010,
                                -0.01)["positive"]
    # no better than same-norm controls: discard
    assert not em.marks_verdict(-0.09, 0.002, -0.10, 0.010,
                                -0.095)["positive"]
