"""Experimental fact-centroid write; no model gradients or behavioral certificate."""
import math

import torch

from engine.nullspace_write import NullSpaceProjector, write_nullspace_factors


def dense_norm(r, x):
    r, x = r.double(), x.double()
    return float(((r.T @ r) * (x @ x.T)).sum().clamp_min(0).sqrt())


def invariant_factors(w, keys, fact_ids, targets, projector, *, norm_cap, lam=.05):
    """Treat observed within-fact variations as protected nuisance directions.

    keys: d_in x n; fact_ids: one per column; targets: fact ID -> d_out vector.
    Returns compact FP32 factors, augmented projector and geometry diagnostics.
    """
    if not math.isfinite(norm_cap) or norm_cap <= 0 or not math.isfinite(lam) or lam <= 0:
        raise ValueError("positive finite norm cap and ridge required")
    if keys.ndim != 2 or w.ndim != 2 or keys.shape != (w.shape[1], len(fact_ids)):
        raise ValueError("invalid key layout")
    if not fact_ids or set(fact_ids) != set(targets):
        raise ValueError("missing or unexpected facts")
    if not torch.isfinite(keys).all() or not all(v.shape == (w.shape[0],) and torch.isfinite(v).all()
                                               for v in targets.values()):
        raise ValueError("invalid keys or targets")
    k = keys.detach().cpu().double()
    original = projector.U_preserve.detach().cpu().double()
    if original.shape[0] != k.shape[0] or not torch.isfinite(original).all():
        raise ValueError("invalid preservation basis")
    ordered = sorted(targets)
    centroids, deviations = [], []
    for fid in ordered:
        cols = k[:, [i for i, f in enumerate(fact_ids) if f == fid]]
        mean = cols.mean(dim=1, keepdim=True)
        centroids.append(mean)
        deviations.append(cols - mean)
    means = torch.cat(centroids, dim=1)
    diff = torch.cat(deviations, dim=1)
    projected = diff - original @ (original.T @ diff)
    u, s, _ = torch.linalg.svd(projected, full_matrices=False)
    threshold = max(1e-12, 1e-10 * float(diff.norm()))
    n = int((s > threshold).sum())
    if original.shape[1] + n >= k.shape[0]:
        raise ValueError("joint null space exhausted")
    joint, _ = torch.linalg.qr(torch.cat((original, u[:, :n]), dim=1), mode="reduced")
    augmented = NullSpaceProjector(joint, k.shape[0]-joint.shape[1], k.shape[0],
                                   projector.preserved_variance_frac)
    wanted = torch.stack([targets[f].detach().cpu().double() for f in ordered], dim=1)
    _, r, x = write_nullspace_factors(w.detach().cpu(), means, wanted, augmented, lam=lam)
    raw_norm = dense_norm(r, x)
    if not math.isfinite(raw_norm) or raw_norm <= 1e-30:
        raise ValueError("degenerate invariant update")
    scale = min(1., norm_cap / raw_norm)
    x = (x.double()*scale).float().contiguous()
    actual = dense_norm(r, x)
    if actual > norm_cap*(1+1e-6):
        raise ValueError("stored update exceeds norm cap")
    def fraction(a,b):
        return float(a.norm()/b.norm().clamp_min(1e-30))
    report = dict(original_protected_dim=original.shape[1], nuisance_dim=n,
                  joint_protected_dim=joint.shape[1], centroid_count=len(ordered),
                  centroid_energy_retained=fraction(augmented.project(means), means)**2,
                  raw_norm=raw_norm, stored_norm=actual, cap_scale=scale,
                  norm_cap=norm_cap, stored_rank_width=r.shape[1],
                  protected_response_norm=float((r.double()@(x.double()@original)).norm()),
                  context_response_norm=float((r.double()@(x.double()@diff)).norm()))
    if not all(math.isfinite(v) for v in report.values()):
        raise ValueError("nonfinite invariant diagnostics")
    return r, x, augmented, report
