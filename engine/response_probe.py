"""Finite-difference response measurements for experimental weight compilation."""
import numpy as np


def probe_columns(evaluate, coordinates, *, epsilon=1e-3):
    """evaluate(delta) returns a fixed vector of functional measurements.

    The caller owns model isolation and restoration. delta is a vector in
    candidate edit coordinates, not a replacement checkpoint.
    """
    if not isinstance(coordinates, int) or coordinates < 1:
        raise ValueError("positive coordinate count required")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("positive finite epsilon required")
    zero = np.zeros(coordinates, dtype=np.float64)

    def measure(delta):
        result = np.array(evaluate(delta.copy()), dtype=np.float64, copy=True)
        if result.ndim != 1 or not result.size or not np.isfinite(result).all():
            raise ValueError("invalid functional response")
        return result

    baseline = measure(zero)
    jacobian = np.empty((baseline.size, coordinates), dtype=np.float64)
    for i in range(coordinates):
        delta = zero.copy()
        delta[i] = epsilon
        plus = measure(delta)
        minus = measure(-delta)
        if plus.shape != baseline.shape or minus.shape != baseline.shape:
            raise ValueError("response shape changed")
        jacobian[:, i] = (plus - minus) / (2 * epsilon)
    if not np.isfinite(jacobian).all():
        raise ValueError("nonfinite response derivative")
    if not np.array_equal(measure(zero), baseline):
        raise ValueError("baseline changed during probing")
    return baseline, jacobian


def rank_candidates(target, preserve, *, floor=1e-12):
    """Rank coordinates by target sensitivity / preservation sensitivity.

    A screening heuristic only; joint effects require the constrained solver.
    """
    a, p = np.asarray(target, dtype=float), np.asarray(preserve, dtype=float)
    if a.ndim != 2 or p.ndim != 2 or a.shape[1] != p.shape[1]:
        raise ValueError("incompatible response matrices")
    if not np.isfinite(a).all() or not np.isfinite(p).all():
        raise ValueError("nonfinite response")
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("invalid floor")
    score = np.linalg.norm(a, axis=0) / np.maximum(np.linalg.norm(p, axis=0), floor)
    return np.argsort(-score, kind="stable"), score
