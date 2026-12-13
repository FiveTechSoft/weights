"""Directional rank-1 delta construction (round 57).

Builds a real target delta for the gated-delta experiment without
gradient or training: dW = dose * v k^T / (k.k), where k is a mean
key (linear input) for the target behaviour and v a unit output
direction. Applying dW to k itself adds exactly dose * v to the
linear's output; applying it to an unrelated key x adds
dose * v * (k.x)/(k.k), so selectivity is the key alignment.

Dose selection is a pre-stated rule over a fit-set sweep, never the
evaluation set: the smallest |dose| whose fit target mean delta
improves by at least ``min_improvement`` while fit retention mean
delta stays within ``max_retention_cost``; if no dose qualifies the
construction is reported as failed rather than tuned further.
"""
import numpy as np


def _vec(name, x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite non-empty 1-D vector")
    return a


def contrast_direction(positive_outputs, negative_outputs):
    """Unit direction of mean(positive) - mean(negative) outputs."""
    pos = np.asarray(positive_outputs, dtype=np.float64)
    neg = np.asarray(negative_outputs, dtype=np.float64)
    for name, a in (("positive_outputs", pos), ("negative_outputs", neg)):
        if a.ndim != 2 or a.shape[0] == 0 or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must be a finite non-empty 2-D array")
    if pos.shape[1] != neg.shape[1]:
        raise ValueError("positive/negative output dimensions differ: "
                         f"{pos.shape[1]} vs {neg.shape[1]}")
    v = pos.mean(axis=0) - neg.mean(axis=0)
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("contrast direction is zero: class means coincide")
    return v / norm


def rank1_delta(key, direction, dose):
    """dW = dose * v k^T / (k.k); v is normalised, dose must be finite."""
    k = _vec("key", key)
    v = _vec("direction", direction)
    if not np.isfinite(dose) or dose == 0:
        raise ValueError("dose must be finite and non-zero")
    kk = float(k @ k)
    if kk == 0:
        raise ValueError("key is the zero vector")
    v = v / np.linalg.norm(v)
    return float(dose) * np.outer(v, k) / kk


def choose_dose(sweep, min_improvement=0.02, max_retention_cost=0.02):
    """Pre-stated dose rule over fit-set sweep rows.

    ``sweep`` rows are mappings with dose, target_mean_delta and
    retention_mean_delta measured on fit texts. Returns the
    qualifying row with smallest |dose|, or None if none qualifies.
    """
    qualifying = [r for r in sweep
                  if r["target_mean_delta"] <= -abs(min_improvement)
                  and r["retention_mean_delta"] <= abs(max_retention_cost)]
    if not qualifying:
        return None
    return min(qualifying, key=lambda r: abs(r["dose"]))
