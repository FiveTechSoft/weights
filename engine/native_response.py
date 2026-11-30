"""Experimental native decoder response adapter; never publishes weights."""
import numpy as np
import torch

from engine.response_probe import probe_columns
from engine.safety import is_protected_tensor


def probe_native(rt, tensor_name, directions, examples, *, epsilon=0.01, unlock=()):
    """Measure target-vs-best-other logit margins along supplied edit directions.

    Directions must be independent candidate tensors in the parameter's shape.
    The original parameter is restored even if evaluation fails. No sealed
    evaluation examples should be supplied to this discovery routine.
    """
    if is_protected_tensor(tensor_name, unlock):
        raise ValueError("protected tensor")
    parameters = dict(rt.model.named_parameters())
    weight = parameters[tensor_name]
    if not weight.is_floating_point():
        raise ValueError("floating parameter required")
    basis = [torch.as_tensor(d, device=weight.device, dtype=torch.float32) for d in directions]
    if not basis or any(d.shape != weight.shape or not torch.isfinite(d).all() for d in basis):
        raise ValueError("invalid directions")
    if rt.model.training:
        raise ValueError("evaluation mode required")
    original = weight.detach().clone()

    @torch.inference_mode()
    def evaluate(coefficients):
        try:
            delta = torch.zeros_like(original, dtype=torch.float32)
            for coefficient, direction in zip(coefficients, basis):
                if coefficient:
                    delta.add_(direction, alpha=float(coefficient))
            weight.copy_((original.float() + delta).to(weight.dtype))
            if np.any(coefficients) and torch.equal(weight, original):
                raise ValueError("perturbation rounded away in model dtype")
            margins = []
            for ids, targets in examples.batches:
                logits = rt.forward(ids)[0][:, -1].float().cpu()
                targets = targets.cpu().long().reshape(-1, 1)
                correct = logits.gather(1, targets).squeeze(1)
                others = logits.clone()
                others.scatter_(1, targets, float("-inf"))
                margins.append((correct - others.max(dim=1).values).numpy())
            return np.concatenate(margins)
        finally:
            weight.copy_(original)

    return probe_columns(evaluate, len(basis), epsilon=epsilon)
