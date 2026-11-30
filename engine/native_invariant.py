"""Algebraic, factor-specific invariance regularization for native readouts."""

import math

import torch


def fit_invariant(x, negative, y, groups, *, ridge=.01, invariance=1., negative_weight=1.):
    """Fit XW≈Y, suppress protected states and within-group variation.

    Groups represent a single semantic factor, not whole input combinations.
    No model gradients or optimizer steps. Every loss term is normalized by
    its sample count; each group contributes equally to the positive terms.
    """
    if x.ndim != 2 or negative.ndim != 2 or y.ndim != 2 or groups.ndim != 1:
        raise ValueError("invalid readout shapes")
    if not len(x) or not len(negative) or not x.shape[1] or not y.shape[1] or negative.shape[1] != x.shape[1] or len(y) != len(x) or len(groups) != len(x):
        raise ValueError("incompatible or empty readout data")
    if groups.dtype != torch.long or any(not v.is_floating_point() or not torch.isfinite(v).all() for v in (x, negative, y)):
        raise ValueError("expected finite data and integer groups")
    for value, allow_zero in ((ridge,False),(invariance,True),(negative_weight,True)):
        if isinstance(value,bool) or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
            raise ValueError("invalid regularization")
    x,negative,y,groups=x.double().cpu(),negative.double().cpu(),y.double().cpu(),groups.cpu()
    unique=groups.unique()
    if len(unique)<1:
        raise ValueError("empty groups")
    # Group balancing avoids dominance by a repeated record or operand.
    weighted_x,weighted_y,centered=[],[],[]
    for g in unique:
        mask=groups==g
        a,b=x[mask],y[mask]
        if not torch.allclose(b,b[:1].expand_as(b),rtol=0,atol=1e-10):
            raise ValueError("targets must be constant within each semantic group")
        scale=math.sqrt(len(unique)*len(a))
        weighted_x.append(a/scale)
        weighted_y.append(b/scale)
        centered.append((a-a.mean(0))/scale)
    a,b,c=torch.cat(weighted_x),torch.cat(weighted_y),torch.cat(centered)
    protected=negative/math.sqrt(len(negative))
    gram=a.T@a
    # Regularization is relative to the positive data's average feature power.
    lam=ridge*gram.diagonal().mean().clamp_min(1e-12)
    gram+=invariance*(c.T@c)+negative_weight*(protected.T@protected)
    gram.diagonal().add_(lam)
    w=torch.linalg.solve(gram,a.T@b)
    if not torch.isfinite(w).all():
        raise ValueError("nonfinite readout")
    return w,dict(target_rmse=float((a@w-b).square().sum().sqrt()),
                  within_group_rms=float((c@w).square().sum().sqrt()),
                  negative_rms=float((protected@w).square().sum().sqrt()),
                  weight_norm=float(w.norm()))


def fit_fourier_readouts(x, negative, targets, operands, **kwargs):
    """Fit domain, left and right separately; return native Fourier row order."""
    if targets.ndim!=2 or targets.shape[1]<5 or (targets.shape[1]-1)%4:
        raise ValueError("invalid Fourier feature layout")
    if operands.shape!=(len(x),2) or operands.dtype!=torch.long:
        raise ValueError("invalid operand pairs")
    left=[i for i in range(1,targets.shape[1]) if (i-1)%4<2]
    right=[i for i in range(1,targets.shape[1]) if (i-1)%4>=2]
    rows=torch.empty(targets.shape[1],x.shape[1],dtype=torch.double)
    report={}
    for name,ids,g in (("domain",[0],torch.zeros(len(x),dtype=torch.long)),("left",left,operands[:,0]),("right",right,operands[:,1])):
        w,metrics=fit_invariant(x,negative,targets[:,ids],g,**kwargs)
        rows[ids]=w.T
        report[name]=metrics
    return rows,report
