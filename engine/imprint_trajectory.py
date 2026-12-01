"""Sequential imprinting on existing MLP down projections.

The caller supplies aligned target states and a capture callback. All target
states are fixed before editing. Background keys are frozen on the base model;
current target keys and residuals are remeasured after each preceding edit.
This module is experimental, not a behavioral acceptance or checkpoint writer.
"""
import numpy as np
import torch

from engine.imprinting import imprint_factors


@torch.inference_mode()
def apply_trajectory(weights, targets, background, capture, *, lam=2., beta=.8, eye_frac=.05):
    """Edit ascending integer layers in-place; return originals and diagnostics.

    weights: {layer: writable down_proj weight tensor}
    targets: {layer: [examples, hidden_size] aligned donor residual}
    background: {layer: [examples, intermediate_size] frozen background keys}
    capture(layer) -> (current keys, current residuals), same row order as targets.
    Caller must verify behavior and persist/reload a private checkpoint separately.
    """
    layers = sorted(targets)
    if (not layers or set(layers) != set(weights) or set(layers) != set(background)
            or any(type(i) is not int or i < 0 for i in layers)):
        raise ValueError("inconsistent trajectory layers")
    if len({id(weights[i]) for i in layers}) != len(layers):
        raise ValueError("shared weights not supported")
    if not (np.isfinite(lam) and lam >= 0 and 0 < beta <= 1
            and np.isfinite(eye_frac) and eye_frac > 0):
        raise ValueError("invalid trajectory regularization")
    originals = {i: weights[i].detach().cpu().clone() for i in layers}
    report = []
    try:
        for i in layers:
            w = weights[i]
            k, current = (np.asarray(z, dtype=np.float64) for z in capture(i))
            t = np.asarray(targets[i], dtype=np.float64)
            b = np.asarray(background[i], dtype=np.float64)
            if (w.ndim != 2 or not w.is_floating_point() or k.ndim != 2 or b.ndim != 2
                    or not len(b) or not len(k) or t.shape != current.shape
                    or t.shape != (len(k), w.shape[0])
                    or k.shape[1] != w.shape[1] or b.shape[1] != w.shape[1]):
                raise ValueError("incompatible layer capture")
            b = b.T / np.sqrt(len(b))
            mu = max(1e-4, lam * (np.sum(b*b)/b.shape[0]+1e-6)*eye_frac)
            residual = beta*(t-current)
            l, v, diag = imprint_factors(k.T, residual.T, b, lam=lam, mu=mu)
            delta = torch.from_numpy(l @ v.T).to(device=w.device)
            candidate = (w.detach().double()+delta).to(w.dtype)
            if not torch.isfinite(candidate).all():
                raise ValueError("nonfinite cast candidate")
            w.copy_(candidate)
            report.append({"layer": i, "mu": float(mu), **diag,
                           "modified_coordinates": int((candidate.cpu()!=originals[i]).sum()),
                           "pre_edit_gap": float(np.linalg.norm(t-current))})
    except BaseException:
        restore_trajectory(weights, originals)
        raise
    return originals, report


@torch.inference_mode()
def restore_trajectory(weights, originals):
    if set(weights) != set(originals):
        raise ValueError("inconsistent restore layers")
    for i, original in originals.items():
        weights[i].copy_(original.to(weights[i]))
