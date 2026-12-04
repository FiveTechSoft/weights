"""Read-only algebraic diagnostics for a single protected linear weight write.

These bounds concern the requested local matrix responses, not downstream
behavior, generalization, or the capacity of an entire transformer.
"""
import math

import torch



def _norm_budget_curve(s, coordinates, floor, target_norm, caps):
    """Solve the Frobenius-constrained least-squares problem in the SVD basis.

    The retained singular values are strictly positive. Coordinates are R V.
    All arithmetic is FP64; the Lagrange multiplier is scaled by s_max**2.
    The returned curve is a numerical optimum in the retained row space.
    """
    cap_values = [float(b) for b in caps]
    if any(not math.isfinite(b) or b < 0 for b in cap_values):
        raise ValueError("norm caps must be finite and nonnegative")
    if s.numel() == 0:
        return 0., [dict(cap=b, achieved_norm=0., residual_norm=floor,
                         relative_residual=floor/max(target_norm, 1e-30),
                         cap_active=False, scaled_multiplier=0.) for b in cap_values]
    # The minimum-norm update for the unconstrained retained-space optimum.
    amplitudes = coordinates.norm(dim=0)
    full = amplitudes / s
    required = float(full.norm())
    if not math.isfinite(required):
        raise ValueError("nonfinite unconstrained update norm")
    squares = (s / s[0]).square()
    if not (squares > 0).all():
        raise ValueError("retained spectrum outside numerical solver range")
    results = []
    for cap in cap_values:
        if cap >= required:
            achieved, residual, mu = required, floor, 0.
        elif cap == 0:
            achieved, residual, mu = 0., target_norm, None
        else:
            def at(mu):
                shrink = squares / (squares + mu)
                return float((full * shrink).norm())
            lo, hi = 0., 1.
            while at(hi) > cap:
                hi *= 2.
                if not math.isfinite(hi):
                    raise ValueError("norm cap outside numerical solver range")
            # hi is always feasible. Bisection in multiplier, not update dose.
            for _ in range(120):
                mid = lo + (hi-lo)*.5
                if at(mid) > cap:
                    lo = mid
                else:
                    hi = mid
            mu = hi
            achieved = at(mu)
            if abs(achieved-cap) > 1e-8*cap:
                raise ValueError("norm budget solver did not converge")
            missed = amplitudes * (mu / (squares + mu))
            residual = math.hypot(floor, float(missed.norm()))
        if not math.isfinite(residual) or not math.isfinite(achieved):
            raise ValueError("nonfinite norm budget diagnostic")
        results.append(dict(cap=cap, achieved_norm=achieved,
                            residual_norm=residual,
                            relative_residual=residual/max(target_norm, 1e-30),
                            cap_active=cap<required, scaled_multiplier=mu))
    return required, results

@torch.no_grad()
def fit_feasibility(keys, targets, projector=None, *, rtol=1e-10, norm_caps=()):
    """Minimum residual on the numerical row space of projected keys.

    For Z=P K and requested responses R, any update D=D P produces
    D Z. The least-squares fitted response is R V V^T, where columns
    of V span the retained right singular space of Z. The truncation
    tolerance is explicit; the returned floor is for that numerical space,
    not an exact lower bound on an untruncated ill-conditioned matrix.
    Optional norm_caps gives absolute Frobenius budgets for the update;
    their optima use the same retained numerical subspace, without writing.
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
    if len(norm_caps):
        required, curve = _norm_budget_curve(s[:rank], r @ basis.T,
                                              float(residual.norm()), target_norm, norm_caps)
        result["minimum_update_norm_for_numerical_floor"] = required
        result["norm_budget_curve"] = curve
    for v in result.values():
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("nonfinite feasibility diagnostic")
    return result
