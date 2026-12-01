"""Low-rank centered spectral Procrustes maps for paired anchor states.

Based on the equations in Vernij, Plato's Imprint (2026) and run_h60.py.
No evaluation labels enter fitting. Callers must reserve independent anchors.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Alignment:
    source_mean: np.ndarray
    target_mean: np.ndarray
    left: np.ndarray
    right: np.ndarray
    diagnostics: dict

    def map_full(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.source_mean.size or not np.isfinite(x).all():
            raise ValueError("invalid source states")
        y = ((x-self.source_mean) @ self.left) @ self.right.T + self.target_mean
        if not np.isfinite(y).all():
            raise ValueError("nonfinite mapped states")
        return y


def fit_alignment(source, target, *, rank=None, alpha=.5, gamma_frac=.02, rcond=1e-10):
    """Fit on paired rows; map via two thin factors, never a dense feature map."""
    x, y = (np.asarray(z, dtype=np.float64) for z in (source, target))
    if (x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]
            or x.shape[0] < 2 or not x.shape[1] or not y.shape[1]
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("invalid paired anchor states")
    if not (0 <= alpha <= 1 and np.isfinite(gamma_frac) and gamma_frac > 0
            and 0 < rcond < 1):
        raise ValueError("invalid alignment regularization")
    if rank is not None and (type(rank) is not int or rank < 1):
        raise ValueError("rank must be a positive integer")
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x-mx, y-my
    _, sx, vx = np.linalg.svd(xc, full_matrices=False)
    _, sy, vy = np.linalg.svd(yc, full_matrices=False)
    effective = min(np.count_nonzero(sx > sx[0]*rcond),
                    np.count_nonzero(sy > sy[0]*rcond), len(x)-1)
    r = effective if rank is None else min(rank, effective)
    if r < 1:
        raise ValueError("degenerate anchor geometry")
    vx, vy = vx[:r].T, vy[:r].T
    ax, ay = xc @ vx, yc @ vy
    wx = (sx[:r]**2 + gamma_frac*np.mean(sx[:r]**2))**(-alpha/2)
    wy = (sy[:r]**2 + gamma_frac*np.mean(sy[:r]**2))**(-alpha/2)
    aw, bw = ax*wx, ay*wy
    u, _, vt = np.linalg.svd(aw.T @ bw, full_matrices=False)
    rotation = u @ vt
    left, right = (vx*wx) @ rotation, vy/wy
    # Match radius in the original target space (projected radius for alpha=0).
    pred = (xc @ left) @ right.T
    scale = np.linalg.norm(ay if alpha == 0 else yc) / np.linalg.norm(pred)
    left *= scale
    err = np.linalg.norm((xc @ left) @ right.T-yc)/np.linalg.norm(yc)
    return Alignment(mx, my, left, right, {
        "rank": int(r), "alpha": float(alpha), "scale": float(scale),
        "anchor_relative_error": float(err), "behavior_verified": False,
    })


def paired_layers(donor_depth, recipient_depth, lo=.2, hi=.8):
    if (type(donor_depth) is not int or type(recipient_depth) is not int
            or min(donor_depth, recipient_depth) < 2 or not 0 <= lo <= hi <= 1):
        raise ValueError("invalid layer band")
    return [(round(i*(donor_depth-1)/(recipient_depth-1)), i)
            for i in range(round(lo*(recipient_depth-1)), round(hi*(recipient_depth-1))+1)]
