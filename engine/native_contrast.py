"""Matched counterfactual readouts for native Fourier skills.

Fit a factor from changes in that factor with the other operand, template
and record held fixed. No model gradients or inference-time helpers.
"""
import math
from collections import defaultdict

import torch

from engine.native_skill import ridge


def fit_contrast(x, negative, y, contexts, *, penalty=.01, contrast=4.):
    if x.ndim!=2 or negative.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or len(contexts)!=len(x) or not len(x) or not len(negative) or negative.shape[1]!=x.shape[1]:
        raise ValueError("invalid matched contrast data")
    if any(not t.is_floating_point() or not torch.isfinite(t).all() for t in (x,negative,y)):
        raise ValueError("finite floating point data required")
    if not math.isfinite(penalty) or penalty<=0 or not math.isfinite(contrast) or contrast<0:
        raise ValueError("invalid penalty")
    x,negative,y=x.double().cpu(),negative.double().cpu(),y.double().cpu()
    groups=defaultdict(list)
    for i,c in enumerate(contexts):
        groups[c].append(i)
    dx,dy=[],[]
    for idx in groups.values():
        a,b=x[idx],y[idx]
        if len(idx)<2 or torch.unique(b,dim=0).shape[0]<2:
            continue
        dx.append(a-a.mean(0))
        dy.append(b-b.mean(0))
    if contrast and not dx:
        raise ValueError("no varying matched contexts")
    design=torch.cat([x,negative])
    response=torch.cat([y,torch.zeros(len(negative),y.shape[1],dtype=torch.double)])
    if contrast:
        a,b=torch.cat(dx),torch.cat(dy)
        scale=math.sqrt(contrast*len(x)/len(a))
        design=torch.cat([design,scale*a])
        response=torch.cat([response,scale*b])
    w=ridge(design,response,penalty)
    if not torch.isfinite(w).all():
        raise ValueError("nonfinite solution")
    return w,dict(contexts=len(groups),varying_contexts=len(dx),
                  fit_rms=float((x@w-y).square().mean().sqrt()),
                  negative_rms=float((negative@w).square().mean().sqrt()),
                  contrast_rms=float((torch.cat(dx)@w-torch.cat(dy)).square().mean().sqrt()) if dx else None)


def fit_counterfactual_fourier(x,negative,targets,rows,*,penalty=.01,contrast=4.):
    if targets.ndim!=2 or targets.shape[1]<5 or (targets.shape[1]-1)%4 or len(rows)!=len(x):
        raise ValueError("invalid Fourier data")
    out=torch.empty(targets.shape[1],x.shape[1],dtype=torch.double)
    report={}
    for name,ids,axis in (
        ("domain",[0],None),
        ("left",[i for i in range(1,targets.shape[1]) if (i-1)%4<2],0),
        ("right",[i for i in range(1,targets.shape[1]) if (i-1)%4>=2],1)):
        contexts=[(r["format"],r["record"],r["operands"][1-axis]) for r in rows] if axis is not None else [(0,)]*len(rows)
        w,metrics=fit_contrast(x,negative,targets[:,ids],contexts,penalty=penalty,contrast=contrast if axis is not None else 0.)
        out[ids]=w.T
        report[name]=metrics
    return out,report
