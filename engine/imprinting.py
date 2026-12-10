"""Closed-form regularized MLP imprinting in the key-sample dual space.

Inspired by Plato's Imprint (Vernij, 2026), mathematical addendum 04.
No model, donor alignment, or behavioral certification is performed here.
"""
import numpy as np


def imprint_factors(keys, residual, background, *, lam=1.0, mu=1e-3):
    """Return L, V, diagnostics for delta W = L @ V.T.

    Columns of K/R/B are examples. Minimize
    ||D K - R||_F^2 + lam ||D B||_F^2 + mu ||D||_F^2.
    Solve a sample-sized positive definite system, not a feature inverse.
    """
    k, r, b = (np.asarray(x, dtype=np.float64) for x in (keys, residual, background))
    if (k.ndim != 2 or r.ndim != 2 or b.ndim != 2
            or not k.shape[0] or not k.shape[1] or not r.shape[0]
            or r.shape[1] != k.shape[1] or b.shape[0] != k.shape[0]):
        raise ValueError("incompatible key, residual or background shapes")
    if not all(np.isfinite(x).all() for x in (k, r, b)):
        raise ValueError("nonfinite inputs")
    if not np.isfinite(lam) or lam < 0 or not np.isfinite(mu) or mu <= 0:
        raise ValueError("require finite lambda >= 0 and mu > 0")
    a = np.concatenate((k, np.sqrt(lam) * b), axis=1) if lam else k
    gram = a.T @ a
    gram.flat[::gram.shape[0]+1] += mu
    # (A A.T + mu I)^-1 K = A (A.T A + mu I)^-1 E
    # E selects the target columns. This avoids an explicit inverse and
    # bounds the factor rank by the number of target examples.
    e = np.zeros((a.shape[1], k.shape[1]), dtype=np.float64)
    e[:k.shape[1]] = np.eye(k.shape[1])
    v = a @ np.linalg.solve(gram, e)
    l = r.copy()
    # Frobenius norm without materializing the dense update.
    norm_sq = np.sum((l.T @ l) * (v.T @ v))
    diag = {
        "target_error": float(np.linalg.norm(l @ (v.T @ k) - r)),
        "background_drift": float(np.linalg.norm(l @ (v.T @ b))),
        "delta_norm": float(np.sqrt(max(0.0, norm_sq))),
        "dual_dimension": a.shape[1],
        "rank_upper_bound": min(l.shape[0], v.shape[0], l.shape[1]),
        "behavior_verified": False,
    }
    if not np.isfinite(v).all() or not all(np.isfinite(diag[key]) for key in
            ("target_error", "background_drift", "delta_norm")):
        raise ValueError("nonfinite solution")
    return l, v, diag
