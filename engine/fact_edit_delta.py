"""Fact-edit delta construction (round 58).

MEMIT-style multi-key imprint without gradient or training: given
per-fact keys K (n x d_in, linear inputs for each fact prompt) and
desired output changes V (n x d_out), solve the ridge system

    dW = V^T (K K^T + lam I)^-1 K,   lam = ridge_fraction * mean(diag(K K^T))

so dW k_i approximates v_i for each fact (exactly as lam -> 0 when
the keys are independent), while unrelated inputs move only through
their alignment with the key span. One row of the system per fact:
the locality the sparse fact table of arXiv:2611.22055 gets by
construction, approximated inside a dense linear.

Dose selection is a pre-stated rule over a fit-set sweep, never the
evaluation set. Unlike round 57 (which required retention cost to
stay *below* a ceiling and so produced a delta with no forgetting
to cut), round 58 requires the fit retention cost to clear a
*floor*: the experiment exists to decide whether gating reduces a
real lateral cost, so the chosen dose must have one.
"""
import numpy as np


def _mat(name, x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0 \
            or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite non-empty 2-D array")
    return a


def memit_delta(keys, values, ridge_fraction=0.01):
    """Ridge multi-key imprint dW with dW @ keys[i] ~= values[i]."""
    K = _mat("keys", keys)
    V = _mat("values", values)
    if K.shape[0] != V.shape[0]:
        raise ValueError("keys/values row counts differ: "
                         f"{K.shape[0]} vs {V.shape[0]}")
    if not np.isfinite(ridge_fraction) or ridge_fraction < 0:
        raise ValueError("ridge_fraction must be finite and >= 0")
    gram = K @ K.T
    lam = float(ridge_fraction) * float(np.trace(gram)) / len(gram)
    if lam == 0 and np.linalg.matrix_rank(gram) < len(gram):
        raise ValueError("keys are linearly dependent and ridge_fraction "
                         "is 0: the imprint system is singular")
    return V.T @ np.linalg.solve(gram + lam * np.eye(len(gram)), K)


def choose_dose_with_cost(sweep, min_improvement=0.05,
                          min_retention_cost=0.01):
    """Pre-stated dose rule over fit-set sweep rows.

    ``sweep`` rows are mappings with dose, target_mean_delta and
    retention_mean_delta measured on fit texts. Returns the
    qualifying row with smallest |dose| -- target improvement at
    least ``min_improvement`` AND retention cost at least
    ``min_retention_cost`` (a floor, so there is forgetting for a
    gate to cut) -- or None if none qualifies.
    """
    qualifying = [r for r in sweep
                  if r["target_mean_delta"] <= -abs(min_improvement)
                  and r["retention_mean_delta"] >= abs(min_retention_cost)]
    if not qualifying:
        return None
    return min(qualifying, key=lambda r: abs(r["dose"]))
