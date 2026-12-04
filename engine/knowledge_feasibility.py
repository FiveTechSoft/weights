"""Read-only algebraic diagnostics for a single protected linear weight write.

These bounds concern the requested local matrix responses, not downstream
behavior, generalization, or the capacity of an entire transformer.
"""
import math

import torch


@torch.no_grad()
def fit_feasibility(keys, targets, projector=None, *, rtol=1e-10):
    """Minimum residual on the numerical row space of projected keys.

    For Z=P K and requested responses R, any update D=D P produces
    D Z. The least-squares fitted response is R V V^T, where columns
    of V span the retained right singular space of Z. The truncation
    tolerance is explicit; the returned floor is for that numerical space,
    not an exact lower bound on an untruncated ill-conditioned matrix.
    """
    if not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be finite and in (0, 1)")
    if keys.ndim != 2 or targets.ndim != 2 or keys.shape[1] != targets.shape[1]:
        raise ValueError("incompatible key and target layout")
    if min(*keys.shape, *targets.shape) <= 0:
        raise ValueError("nonempty keys and targets required")
    if not keys.is_floating_point() or not targets.is_floating_point():
        raise ValueError("floating keys and targets required")
    if not torch.isfinite(keys).all() or not torch.isfinite(targets).all():
        raise ValueError("nonfinite keys or targets")
    z = (projector.project(keys) if projector is not None else keys.double()).detach().cpu()
    r = targets.detach().cpu().double()
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite projected keys")
    _, s, vh = torch.linalg.svd(z, full_matrices=False)
    threshold = float(s[0]) * rtol
    rank = int((s > threshold).sum())
    basis = vh[:rank]
    fit = (r @ basis.T) @ basis
    residual = r - fit
    target_norm = float(r.norm())
    # Exact duplicate-key groups provide an independent, non-truncated
    # lower bound: any linear map must return the same output on each group.
    _, inverse, counts = torch.unique(z.T.contiguous(), dim=0, return_inverse=True, return_counts=True)
    collisions = []
    collision_sq = 0.
    for group in (counts > 1).nonzero(as_tuple=True)[0].tolist():
        idx = (inverse == group).nonzero(as_tuple=True)[0]
        values = r[:, idx]
        err = float((values-values.mean(dim=1, keepdim=True)).square().sum())
        collision_sq += err
        if err > 0.:
            collisions.append(dict(columns=idx.tolist(), residual_norm=math.sqrt(err)))
    # Exact zero keys are also unsatisfiable for nonzero targets. The
    # duplicate dispersion above omits their mean, so take a separate bound.
    zero = (z == 0).all(dim=0)
    zero_error = float(r[:,zero].square().sum())
    result = dict(
        key_count=z.shape[1], numerical_rank=rank, relative_rank_tolerance=rtol,
        singular_threshold=threshold, largest_singular_value=float(s[0]),
        smallest_retained_singular_value=float(s[rank-1]) if rank else None,
        retained_condition_number=float(s[0]/s[rank-1]) if rank else None,
        numerical_residual_norm=float(residual.norm()),
        numerical_relative_residual=float(residual.norm()) / max(target_norm, 1e-30),
        exact_duplicate_relative_floor=math.sqrt(collision_sq) / max(target_norm, 1e-30),
        exact_zero_key_relative_floor=math.sqrt(zero_error) / max(target_norm, 1e-30),
        conflicting_duplicate_groups=collisions, zero_key_columns=zero.nonzero(as_tuple=True)[0].tolist(),
        per_column_numerical_residual=residual.norm(dim=0).tolist(),
        target_norm=target_norm,
    )
    for v in result.values():
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("nonfinite feasibility diagnostic")
    return result
