"""Data-assisted response transfer; no behavioral certification."""
import numpy as np
from engine.preserving import compile_preserving


def compile_response_arms(target, donor_effect, preserve, *, norm_cap, ridge=1e-6, seed=42):
    """Return three candidates with equal coordinate L2 norm.

    Coordinate norm equals weight Frobenius norm only for orthonormal edit
    directions. Caller must establish that property before model evaluation.
    """
    b = np.asarray(donor_effect, dtype=np.float64)
    if b.ndim != 1 or b.size < 2 or not np.isfinite(b).all():
        raise ValueError("invalid donor effect")
    if not np.isfinite(norm_cap) or norm_cap <= 0:
        raise ValueError("invalid norm cap")
    if np.linalg.norm(b) == 0:
        raise ValueError("zero donor effect")
    shuffled = np.random.default_rng(seed).permutation(b)
    if np.array_equal(shuffled, b):
        raise ValueError("uninformative shuffled control")
    targets = {"donor": b, "shuffled": shuffled,
               "recipient_only": np.full_like(b, np.linalg.norm(b)/np.sqrt(b.size))}
    candidates = {name: compile_preserving(target, y, preserve, ridge=ridge)[0]
                  for name, y in targets.items()}
    norms = {name: float(np.linalg.norm(d)) for name, d in candidates.items()}
    if min(norms.values()) <= 1e-12:
        raise ValueError("degenerate control or candidate")
    budget = min(norm_cap, *norms.values())
    arms = {}
    for name, d in candidates.items():
        d = d * (budget / norms[name])
        arms[name] = {"delta": d,
                      "target_residual_norm": float(np.linalg.norm(target @ d-targets[name])),
                      "preservation_residual_norm": float(np.linalg.norm(preserve @ d)),
                      "delta_norm": float(np.linalg.norm(d))}
    return {"arms": arms, "coordinate_norm_budget": budget, "behavior_verified": False}
