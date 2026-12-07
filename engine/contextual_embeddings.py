"""Forward-response least squares for a single native embedding row."""
import math

import torch


def contextual_basis(a,b,generator):
    if a.ndim!=1 or a.shape!=b.shape or a.numel()<8:
        raise ValueError("invalid source vectors")
    x,y=a.detach().cpu().double(),b.detach().cpu().double()
    if not torch.isfinite(x).all() or not torch.isfinite(y).all() or min(float(x.norm()),float(y.norm()))<=0:
        raise ValueError("invalid source vectors")
    raw=torch.cat((x[:,None]/x.norm(),y[:,None]/y.norm(),
                   torch.randn(x.numel(),6,dtype=torch.float64,generator=generator)/math.sqrt(x.numel())),dim=1)
    sv=torch.linalg.svdvals(raw)
    if float(sv[-1])<=1e-10*float(sv[0]):
        raise ValueError("rank deficient basis")
    q,_=torch.linalg.qr(raw,mode="reduced")
    return q


def compile_contextual_row(source,basis,jacobian,residual):
    """One ridge solve in normalized source-norm coordinates, then radial cap."""
    w=source.detach().cpu()
    q=basis.detach().cpu().double()
    j=jacobian.detach().cpu().double()
    r=residual.detach().cpu().double()
    if (w.ndim!=1 or w.dtype!=torch.float32 or q.shape!=(w.numel(),8)
            or r.ndim!=1 or j.shape!=(r.numel(),8)
            or not all(torch.isfinite(t).all() for t in (w,q,j,r))):
        raise ValueError("invalid response geometry")
    if not torch.allclose(q.T@q,torch.eye(8,dtype=torch.float64),atol=1e-10,rtol=0):
        raise ValueError("nonorthogonal basis")
    norm=float(w.double().norm())
    gram=j.T@j
    lam=.01*float(gram.diag().mean())
    if norm<=0 or not math.isfinite(lam) or lam<=0:
        raise ValueError("degenerate response")
    coef=torch.linalg.solve(gram+lam*torch.eye(8,dtype=torch.float64),j.T@r)
    if not torch.isfinite(coef).all():
        raise ValueError("nonfinite solution")
    length=float(coef.norm())
    if length==0:
        raise ValueError("zero solution")
    clipped=length>.25
    if clipped:
        coef=coef*(.25/length)
    result=(w.double()+norm*(q@coef)).float()
    actual=float((result.double()-w.double()).norm()/norm)
    if not torch.isfinite(result).all() or not 0<actual<=.250001:
        raise ValueError("actual FP32 row cap failed")
    return result,dict(ridge=lam,unclipped_coefficient_norm=length,clipped=clipped,
                       actual_relative_delta=actual,source_residual_norm=float(r.norm()),
                       predicted_residual_norm=float((r-j@coef).norm()))


def matched_correction(source,candidate,generator):
    if source.shape!=candidate.shape or source.ndim!=1 or source.dtype!=torch.float32 or candidate.dtype!=source.dtype:
        raise ValueError("invalid correction rows")
    w=source.detach().cpu().double()
    norm=float((candidate.detach().cpu().double()-w).norm())
    d=torch.randn(w.shape,dtype=torch.float64,generator=generator)
    if not math.isfinite(norm) or norm<=0 or float(d.norm())<=0:
        raise ValueError("invalid correction norm")
    out=(w+norm*d/d.norm()).float()
    relative=float((out.double()-w).norm())/norm
    if not torch.isfinite(out).all() or abs(relative-1)>1e-5:
        raise ValueError("actual correction norm mismatch")
    return out
