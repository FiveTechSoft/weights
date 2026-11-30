"""Compile a saturating response using paired native SwiGLU units.

The bound is on the isolated ideal-arithmetic contribution, not on model KL.
No inference-time routing or architectural change is required.
"""
import math

import torch


SILU_LIPSCHITZ = 1 + 1 / math.e


def compile_bounded_pairs(scores, constant, domain, directions, *, cutoff=1.35,
                          width=.3, slope=24.):
    """Return gate/up rows and down columns for two units per score.

    directions has shape (number of pairs, output hidden width). For each
    pair, its contribution is direction * (x @ domain) times the difference
    of two SiLU activations, divided by slope * width.
    """
    if scores.ndim != 2 or not scores.shape[0] or not scores.shape[1]:
        raise ValueError("nonempty score matrix required")
    n, d = scores.shape
    if constant.shape != (d,) or domain.shape != (d,) or directions.ndim != 2 or directions.shape[0] != n or not directions.shape[1]:
        raise ValueError("incompatible bounded gate dimensions")
    tensors = (scores, constant, domain, directions)
    if any(not t.is_floating_point() or not torch.isfinite(t).all() for t in tensors):
        raise ValueError("finite floating-point inputs required")
    if any(t.dtype != scores.dtype or t.device != scores.device for t in tensors):
        raise ValueError("bounded gate inputs must share dtype and device")
    for value in (cutoff, width, slope):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError("positive finite gate parameters required")
    scale = slope * width
    lo = slope * (scores - cutoff * constant)
    hi = lo - scale * constant
    gate = torch.cat((lo, hi), dim=0)
    up = domain.expand(2*n, d).clone()
    down = torch.cat((directions.T, -directions.T), dim=1) / scale
    if any(not torch.isfinite(t).all() for t in (gate, up, down)):
        raise ValueError("nonfinite compiled weights")
    return gate, up, down
