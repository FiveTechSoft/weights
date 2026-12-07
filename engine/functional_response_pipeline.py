"""Discovery-only functional response compilation."""
import numpy as np
from engine.response_probe import probe_columns
from engine.functional_transfer import compile_response_arms


def discover_response_transfer(evaluate, donor_effect, coordinates, target_count,
                               *, epsilon=1e-3, norm_cap, ridge=1e-6, seed=42):
    """Evaluator returns discovery target margins followed by preservation margins.

    Caller owns isolation, restoration and orthonormal weight directions.
    Never pass sealed evaluation examples here.
    """
    if not isinstance(target_count, int) or target_count < 2:
        raise ValueError("invalid target count")
    b = np.asarray(donor_effect, dtype=np.float64)
    if b.shape != (target_count,) or not np.isfinite(b).all():
        raise ValueError("invalid donor response shape")
    baseline, jacobian = probe_columns(evaluate, coordinates, epsilon=epsilon)
    if baseline.size <= target_count:
        raise ValueError("preservation observations required")
    result = compile_response_arms(jacobian[:target_count], b,
                                   jacobian[target_count:], norm_cap=norm_cap,
                                   ridge=ridge, seed=seed)
    return dict(result, baseline=baseline, jacobian=jacobian,
                target_count=target_count, epsilon=epsilon)
