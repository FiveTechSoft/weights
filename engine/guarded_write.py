"""Fail-closed, closed-form weight-write feasibility with hard sample guards.

This does not prove end-to-end behavioral preservation. It never mutates W.
"""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class GuardedWrite:
    accepted: bool
    reason: str
    delta: torch.Tensor
    fit_residual: float
    irreducible_residual: float
    guard_drift: float
    relative_norm: float
    guard_rank: int
    target_rank: int


def guarded_write(W, K, R, G, *, max_relative_norm, max_fit_residual,
                  max_guard_drift=1e-6, rank_tol=1e-10):
    """K/R are target columns; G contains hard protected input columns.

    Solve min ||D K-R|| subject to D G=0 and ||D||_F <= cap*||W||_F.
    Numerical rank is explicit; validate actual rounded (W+D)-W as well.
    A rejected result exposes only an all-zero delta, never a partial write.
    """
    if W.ndim != 2 or W.dtype not in (torch.float32, torch.float64):
        raise ValueError("W must be a float32/float64 matrix")
    o, d = W.shape
    if not o or not d or K.ndim != 2 or G.ndim != 2 or K.shape[0] != d or G.shape[0] != d or R.shape != (o, K.shape[1]) or not K.shape[1]:
        raise ValueError("invalid target/guard shapes")
    if not all(math.isfinite(x) for x in (max_relative_norm,max_fit_residual,max_guard_drift,rank_tol)) or not (0 < max_relative_norm <= 1 and 0 <= max_fit_residual < 1 and 0 <= max_guard_drift < 1 and 0 < rank_tol < 1):
        raise ValueError("invalid guard policy")
    w,k,r,g = (x.detach().to(device="cpu",dtype=torch.float64) for x in (W,K,R,G))
    if not all(torch.isfinite(x).all() for x in (w,k,r,g)):
        raise ValueError("nonfinite input")
    wn,rn = float(w.norm()),float(r.norm())
    if wn <= 0 or rn <= 0:
        raise ValueError("zero weight or target norm")
    gn=g.norm(dim=0)
    g=g[:,gn>0]/gn[gn>0]
    if g.shape[1]:
        u,s,_=torch.linalg.svd(g,full_matrices=False)
        gr=int((s>s[0]*rank_tol).sum())
        u=u[:,:gr]
    else:
        gr=0
        u=g
    kp=k-u@(u.T@k)
    # Ignore numerical projection dust relative to the original target scale.
    q,s,vh=torch.linalg.svd(kp,full_matrices=False)
    tr=int((s>float(k.norm())*rank_tol).sum())
    q,s,vh=q[:,:tr],s[:tr],vh[:tr]
    c=r@vh.T
    lower=float((r-c@vh).norm())/rn
    cap=max_relative_norm*wn
    zero=torch.zeros_like(W)
    if lower>max_fit_residual or not tr:
        return GuardedWrite(False,"TARGET_CONFLICT",zero,1.,lower,0.,0.,gr,tr)

    def solution(mu):
        return (c*(s/(s.square()+mu)))@q.T

    # Orthogonal q columns let us evaluate the trust region without repeatedly
    # materializing a dense d_out x d_in matrix during bisection.
    energies=c.square().sum(dim=0)

    def solution_norm(mu):
        return float((energies*(s/(s.square()+mu)).square()).sum().sqrt())

    mu=0.
    if solution_norm(0.)>cap:
        lo,hi=0.,max(float(s.square().max()),1e-30)
        for _ in range(256):
            if solution_norm(hi)<=cap:
                break
            hi*=2
        else:
            raise ValueError("could not bracket norm constraint")
        for _ in range(80):
            mid=(lo+hi)/2
            if solution_norm(mid)>cap:
                lo=mid
            else:
                hi=mid
        mu=hi
    delta=solution(mu)
    # Return the actual proposed rounded increment, then test reapplication.
    wd=W.detach()
    stored=((wd+delta.to(W))-wd)
    actual=((wd+stored)-wd).detach().to(device="cpu",dtype=torch.float64)
    if not torch.isfinite(actual).all():
        raise ValueError("nonfinite effective update")
    fit=float((actual@k-r).norm())/rn
    drift=float((actual@g).norm(dim=0).max())/wn if g.shape[1] else 0.
    norm=float(actual.norm())/wn
    # The numerical bound is on the explicitly protected samples only.
    ok=fit<=max_fit_residual and drift<=max_guard_drift and norm<=max_relative_norm*(1+1e-6)
    reason="ACCEPTED" if ok else "CONSTRAINT_FAILED"
    return GuardedWrite(ok,reason,stored if ok else zero,fit,lower,drift,norm,gr,tr)
