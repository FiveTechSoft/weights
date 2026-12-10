"""Bounded reversible PLE row patch and predeclared causal score checks."""
import math

import torch

from engine.expert_slice import create_slice_patch

EPS = 1/64


def make_patch(source,direction,dose):
    if (source.ndim!=1 or source.shape!=(128,) or source.dtype!=torch.bfloat16
            or direction.shape!=source.shape or not math.isfinite(float(dose)) or dose<=0):
        raise ValueError("invalid PLE row or dose")
    d = direction.double()
    if not torch.isfinite(d).all() or float(d.norm())==0:
        raise ValueError("invalid intervention direction")
    delta = d/d.norm()*dose
    patch,report = create_slice_patch(source.reshape(1,-1),torch.ones(1,1,dtype=torch.float64),
                                     delta.reshape(1,-1),relative_cap=.05)
    if report["changed_elements"]==0:
        raise ValueError("rounded intervention is empty")
    return patch,report


def causal_gates(positive,negative,random,wrong_exact,controls_exact,restore_exact,norms):
    if len(norms)!=4 or any(not math.isfinite(n) or n<=0 for n in norms):
        raise ValueError("invalid actual norms")
    if not all(math.isfinite(x) for x in (positive,negative,random)):
        raise ValueError("nonfinite margin gain")
    return dict(signed_positive=positive>=EPS,signed_negative=negative<=-EPS,
                beats_random=positive-abs(random)>=EPS,wrong_address_exact=wrong_exact,
                executed_controls_exact=controls_exact,restore_exact=restore_exact,
                matched_actual_norm=norms[0]>0 and all(abs(n/norms[0]-1)<=.1 for n in norms[1:]))


