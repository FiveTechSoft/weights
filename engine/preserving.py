"""Algebraic preservation kernel for WSPLang 0.9 alpha.

Inputs are measured local response matrices, not model weights or certificates.
No gradients are computed here. A caller must verify the nonlinear model.
"""
import numpy as np


def compile_preserving(target, residual, preserve, *, ridge=1e-6, rcond=1e-10):
    """Solve min ||target @ delta - residual||² + ridge ||delta||²
    subject to preserve @ delta = 0, using an SVD null-space projector.

    Rows describe measured functional responses; columns share edit coordinates.
    Residual may be a vector or a matrix of independent right-hand sides.
    Returns a candidate and linear diagnostics, never a behavioral pass verdict.
    """
    a = np.asarray(target, dtype=np.float64)
    b = np.asarray(residual, dtype=np.float64)
    p = np.asarray(preserve, dtype=np.float64)
    if (a.ndim != 2 or p.ndim != 2 or b.ndim not in (1, 2)
            or b.shape[0] != a.shape[0] or (b.ndim == 2 and b.shape[1] == 0)):
        raise ValueError("invalid response shapes")
    if not a.shape[0] or not a.shape[1] or p.shape[1] != a.shape[1]:
        raise ValueError("incompatible or empty edit coordinates")
    if not all(np.isfinite(x).all() for x in (a, b, p)):
        raise ValueError("nonfinite response")
    if not np.isfinite(ridge) or ridge <= 0 or not 0 < rcond < 1:
        raise ValueError("invalid regularization")
    # Thin SVD avoids materializing a quadratic-size projector.
    _, s, vh = np.linalg.svd(p, full_matrices=False)
    rank = int(np.sum(s > rcond * s[0])) if s.size else 0
    q = vh[:rank]
    ap = a - (a @ q.T) @ q
    # Dual ridge solution; size is number of target observations.
    dual = np.linalg.solve(ap @ ap.T + ridge * np.eye(a.shape[0]), b)
    delta = ap.T @ dual
    delta -= q.T @ (q @ delta)
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite candidate")
    return delta, {
        "preservation_rank": rank,
        "target_residual_norm": float(np.linalg.norm(a @ delta - b)),
        "preservation_residual_norm": float(np.linalg.norm(p @ delta)),
        "delta_norm": float(np.linalg.norm(delta)),
        "behavior_verified": False,
    }
