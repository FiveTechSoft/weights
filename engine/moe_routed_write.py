"""Local fixed-routing MoE writer; no model hooks, training or checkpoint writes.

Given naturally selected expert IDs, effective mixture weights and the
per-expert inputs to down_proj, solve a joint protected linear response.
This does not assert that routing at later layers remains unchanged.
"""
import math

import torch

from engine.knowledge_budgeted_write import budgeted_factors, _factor_norm


def _null_basis(protected, width):
    if protected is None:
        return torch.eye(width, dtype=torch.float64), None
    if not protected.is_floating_point():
        raise ValueError("floating preservation basis required")
    p = protected.detach().cpu().double()
    if p.ndim != 2 or p.shape[0] != width or p.shape[1] > width or not torch.isfinite(p).all():
        raise ValueError("invalid expert preservation basis")
    gram = p.T @ p
    if not torch.allclose(gram, torch.eye(p.shape[1],dtype=torch.float64),atol=1e-8,rtol=1e-8):
        raise ValueError("expert preservation basis must be orthonormal")
    if p.shape[1] == 0:
        return torch.eye(width,dtype=torch.float64), p
    return torch.linalg.qr(p,mode="complete")[0][:,p.shape[1]:], p


@torch.no_grad()
def compile_routed_down(ids, coefficients, keys, targets, *, num_experts,
                        selected_experts, norm_cap, preservation_bases=None, rtol=1e-10):
    """Return {expert_id: (R,X)} and diagnostics.

    ids and coefficients are [samples, top_k], keys [samples, top_k, d_in]
    in exactly the same routing slot order. Keys are actual expert MLP
    down-projection inputs, not residual hidden states. targets is
    [d_out, samples], the desired *combined* routed-output shift.

    Coefficients are effective post-router mixture weights (no re-normalizing
    or assumption that their sum is one). Selected experts have independent
    optional orthonormal protected bases [d_in, protected_rank].
    The absolute cap is sqrt(sum_e ||D_e||_F**2), not a per-expert cap.
    The fixed-route objective is solved in orthonormal null coordinates;
    unselected experts remain zero by construction.
    """
    cap = float(norm_cap)
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("norm cap must be finite and nonnegative")
    if not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be finite and in (0, 1)")
    if type(num_experts) is not int or num_experts < 1:
        raise ValueError("invalid expert count")
    chosen = list(selected_experts)
    if (not chosen or any(type(e) is not int or not 0 <= e < num_experts for e in chosen)
            or len(set(chosen)) != len(chosen)):
        raise ValueError("invalid or duplicate selected experts")
    chosen.sort()
    if ids.ndim != 2 or min(ids.shape) < 1 or ids.dtype not in (torch.int32,torch.int64):
        raise ValueError("integer routing IDs [samples, top_k] required")
    n,k = ids.shape
    if (k>num_experts or coefficients.shape != ids.shape or keys.ndim != 3
            or keys.shape[:2] != ids.shape or keys.shape[2]<1
            or targets.ndim != 2 or targets.shape[1]!=n or targets.shape[0]<1):
        raise ValueError("incompatible routing layout")
    if not all(t.is_floating_point() for t in (coefficients,keys,targets)):
        raise ValueError("floating coefficients, keys and targets required")
    ids = ids.detach().cpu().long()
    c,a,y = (t.detach().cpu().double() for t in (coefficients,keys,targets))
    if (not all(torch.isfinite(t).all() for t in (c,a,y))
            or (ids<0).any() or (ids>=num_experts).any() or (c<0).any()):
        raise ValueError("invalid routing values")
    ordered = ids.sort(dim=1).values
    if (ordered[:,1:]==ordered[:,:-1]).any():
        raise ValueError("duplicate expert in one routing row")
    bases = {} if preservation_bases is None else preservation_bases
    if not set(bases).issubset(chosen):
        raise ValueError("preservation basis for unselected expert")
    width = a.shape[2]
    raw, blocks, nulls, protected, active = {}, [], {}, {}, {}
    covered = torch.zeros(n,dtype=torch.bool)
    for expert in chosen:
        mask = ids==expert
        weights = c*mask
        # A sample contributes one actual key, scaled by the effective gate.
        ke = (a*weights.unsqueeze(-1)).sum(dim=1).T.contiguous()
        raw[expert] = ke
        active[expert] = int((weights>0).any(dim=1).sum())
        covered |= (weights>0).any(dim=1)
        nulls[expert],protected[expert] = _null_basis(bases.get(expert),width)
        blocks.append(nulls[expert].T@ke)
    if not covered.any():
        raise ValueError("no selected expert participates")
    joint = torch.cat(blocks,dim=0)
    if joint.shape[0]==0:
        raise ValueError("all selected expert inputs are fully protected")
    r,x,solver = budgeted_factors(joint,y,norm_cap=cap,rtol=rtol)
    cursor = 0
    updates = {}
    for expert in chosen:
        ncols = nulls[expert].shape[1]
        xe = (x[:,cursor:cursor+ncols].double()@nulls[expert].T).float().contiguous()
        updates[expert] = (r,xe)
        cursor += ncols
    # Coordinate-to-original FP32 rounding is separate from the SVD solver.
    actual_norm = math.hypot(*[_factor_norm(re,xe) for re,xe in updates.values()])
    if actual_norm>cap:
        r = (r.double()*(cap/actual_norm)*(1-2e-7)).float().contiguous()
        updates = {e:(r,xe) for e,(_,xe) in updates.items()}
    norm = math.hypot(*[_factor_norm(re,xe) for re,xe in updates.values()])
    if not math.isfinite(norm) or norm>cap:
        raise ValueError("represented joint update exceeds norm cap")
    total = torch.zeros_like(y)
    reports = {}
    for expert,(re,xe) in updates.items():
        rd,xd = re.double(),xe.double()
        response = rd@(xd@raw[expert])
        total += response
        p = protected[expert]
        leakage = 0. if p is None else float((rd@(xd@p)).norm())
        reports[expert] = dict(active_samples=active[expert],null_width=nulls[expert].shape[1],
                               represented_norm=_factor_norm(re,xe),
                               protected_response_norm=leakage)
    residual = float((total-y).norm())
    target_norm = float(y.norm())
    if not math.isfinite(residual) or not all(
        math.isfinite(v["protected_response_norm"]) for v in reports.values()):
        raise ValueError("nonfinite routed response diagnostic")
    return updates,dict(selected_experts=chosen,samples=n,covered_samples=int(covered.sum()),
                        expert_diagnostics=reports,joint_norm=norm,norm_cap=cap,
                        stored_relative_residual=residual/max(target_norm,1e-30),
                        numerical_solver=solver,fixed_routing_only=True,
                        behavior_certified=False)
