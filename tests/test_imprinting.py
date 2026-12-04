import numpy as np
import pytest

from engine.imprinting import imprint_factors


@pytest.mark.parametrize("lam", [0., 0.1, 10., 1000.])
@pytest.mark.parametrize("shape", [(17, 5, 6), (5, 9, 8), (17, 5, 0)])
def test_matches_primal(lam, shape):
    d, m, n = shape
    rng = np.random.default_rng(42)
    k, r, b = rng.normal(size=(d, m)), rng.normal(size=(7, m)), rng.normal(size=(d, n))
    mu = .03
    l, v, diag = imprint_factors(k, r, b, lam=lam, mu=mu)
    delta = l @ v.T
    direct = np.linalg.solve(k @ k.T + lam * b @ b.T + mu * np.eye(d), k @ r.T).T
    np.testing.assert_allclose(delta, direct, atol=1e-9, rtol=1e-8)
    np.testing.assert_allclose(diag["delta_norm"], np.linalg.norm(delta), atol=1e-9)
    assert np.linalg.matrix_rank(delta, tol=1e-8) <= diag["rank_upper_bound"]
    assert diag["dual_dimension"] == m + (n if lam else 0)
    assert not diag["behavior_verified"]


def test_background_penalty():
    rng = np.random.default_rng(2)
    k, b, r = rng.normal(size=(16, 5)), rng.normal(size=(16, 12)), rng.normal(size=(4, 5))
    _, _, free = imprint_factors(k, r, b, lam=0)
    _, _, protected = imprint_factors(k, r, b, lam=100)
    assert protected["background_drift"] < free["background_drift"]


def test_duplicate_conflicting_keys():
    k = np.ones((3, 2))
    r = np.array([[1., -1.]])
    l, v, _ = imprint_factors(k, r, k, lam=2)
    np.testing.assert_allclose(l @ v.T, 0, atol=1e-10)


@pytest.mark.parametrize("lam,mu", [(-1., 1.), (1., 0.), (np.nan, 1.), (1., np.inf)])
def test_invalid_regularization(lam, mu):
    with pytest.raises(ValueError):
        imprint_factors(np.eye(2), np.eye(2), np.eye(2), lam=lam, mu=mu)


def test_invalid_data():
    with pytest.raises(ValueError):
        imprint_factors(np.eye(2), np.ones((3, 3)), np.eye(2))
    with pytest.raises(ValueError):
        imprint_factors(np.eye(2), np.eye(2), np.array([[np.nan], [0.]]))
