"""Opt-in algebraic writer; does not modify models or certify behavior."""
import math

import torch

from engine.knowledge_feasibility import _norm_budget_curve


def _factor_norm(r, x):
    r, x = r.double(), x.double()
    return float(((r.T @ r) * (x @ x.T)).sum().clamp_min(0).sqrt())


@torch.no_grad()
def budgeted_factors(keys, targets, projector=None, *, norm_cap, rtol=1e-10):
    """Return CPU FP32 factors R,X and diagnostics for a bounded local write.

    Solve min ||D K - targets||_F over D = D P in the retained numerical
    input space and ||D||_F <= norm_cap. The ideal FP64 solution is computed
    via an SVD; the represented FP32 factors are checked separately.

    Zero updates have zero factor width and must not be published as a
    nonempty knowledge batch. No rounding of a destination checkpoint is
    performed here; its actual weight drift needs independent verification.
    """
    cap = float(norm_cap)
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("norm cap must be finite and nonnegative")
    if not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be finite and in (0, 1)")
    if keys.ndim != 2 or targets.ndim != 2 or keys.shape[1] != targets.shape[1]:
        raise ValueError("incompatible key and target layout")
    if min(*keys.shape, *targets.shape) <= 0:
        raise ValueError("nonempty keys and targets required")
    if not keys.is_floating_point() or not targets.is_floating_point():
        raise ValueError("floating keys and targets required")
    k = keys.detach().cpu().double()
    y = targets.detach().cpu().double()
    if not torch.isfinite(k).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite keys or targets")
    protected = None
    if projector is not None:
        protected = projector.U_preserve.detach().cpu().double()
        if (protected.ndim != 2 or protected.shape[0] != k.shape[0] or
            not torch.isfinite(protected).all()):
            raise ValueError("invalid preservation basis")
        gram = protected.T @ protected
        if not torch.allclose(gram, torch.eye(gram.shape[0], dtype=torch.float64),
                              atol=1e-8, rtol=1e-8):
            raise ValueError("preservation basis must be orthonormal")
        z = k - protected @ (protected.T @ k)
    else:
        z = k
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite projected keys")
    u, s, vh = torch.linalg.svd(z, full_matrices=False)
    rank = int((s > s[0]*rtol).sum())
    u, s, vh = u[:,:rank], s[:rank], vh[:rank]
    coordinates = y @ vh.T
    floor = float((y-coordinates@vh).norm())
    target_norm = float(y.norm())
    required, curve = _norm_budget_curve(s, coordinates, floor, target_norm, [cap])
    optimum = curve[0]
    if rank == 0 or cap == 0 or required == 0:
        r = torch.empty((y.shape[0],0), dtype=torch.float32)
        x = torch.empty((0,k.shape[0]), dtype=torch.float32)
    else:
        mu = optimum["scaled_multiplier"]
        squares = (s/s[0]).square()
        shrink = squares/(squares+mu)
        r = ((coordinates/s)*shrink).float().contiguous()
        x = u.T.float().contiguous()
        if not torch.isfinite(r).all() or not torch.isfinite(x).all():
            raise ValueError("budgeted factors cannot be represented in FP32")
        # A binding exact FP64 optimum can overshoot the cap on storage.
        # Only correct that rounding excess, not the optimization itself.
        represented = _factor_norm(r,x)
        if represented > cap:
            r = (r.double()*(cap/represented)*(1-2e-7)).float().contiguous()
    stored_norm = _factor_norm(r,x)
    if not math.isfinite(stored_norm) or stored_norm > cap:
        raise ValueError("stored factor update exceeds norm cap")
    actual = r.double() @ (x.double() @ k)
    stored_residual = float((actual-y).norm())
    leakage = (0. if protected is None else
               float((r.double() @ (x.double() @ protected)).norm()))
    if not math.isfinite(stored_residual) or not math.isfinite(leakage):
        raise ValueError("nonfinite stored update diagnostics")
    return r,x,dict(numerical_rank=rank,stored_width=r.shape[1],
                    relative_rank_tolerance=rtol,norm_cap=cap,
                    minimum_update_norm_for_numerical_floor=required,
                    numerical_optimum=optimum,stored_norm=stored_norm,
                    stored_residual_norm=stored_residual,
                    stored_relative_residual=stored_residual/max(target_norm,1e-30),
                    protected_response_norm=leakage,
                    behavior_certified=False)
