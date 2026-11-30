"""Sparse algebraic transport of a measured feature via native attention O.

The local prediction freezes the RMS normalization denominator. Only actual
full-model forwards can verify the resulting nonlinear intervention.
"""
import torch

from engine.native_skill import ridge


def choose_rows(basis, count):
    """Deterministic rank-revealing column allocation, followed by norm fill."""
    if basis.ndim!=2 or not torch.isfinite(basis).all() or not basis.shape[0]<=count<=basis.shape[1]:
        raise ValueError("invalid transport basis or row budget")
    residual=basis.double().clone()
    chosen=[]
    for _ in range(basis.shape[0]):
        norms=residual.square().sum(0)
        if chosen:
            norms[chosen]=-1
        i=int(norms.argmax())
        if norms[i]<=1e-20*basis.double().square().sum():
            raise ValueError("rank-deficient transport readouts")
        q=residual[:,i]/norms[i].sqrt()
        residual-=q[:,None]*(q@residual)[None,:]
        chosen.append(i)
    order=basis.square().sum(0).argsort(descending=True,stable=True).tolist()
    chosen.extend(i for i in order if i not in chosen and len(chosen)<count)
    return torch.tensor(chosen,dtype=torch.long)


def compile_transport(context, negative_context, residual, readouts, norm_weight, rms, *,
                      right=(3,4,7,8), count=16, penalty=.01):
    """Return row indices and additive O-row delta; preserve other readouts locally.

    context is the actual input of attention.o_proj, residual is the desired
    change in normalized features for positive contexts. All control context
    targets are zero. No model gradients or new inference operators.
    """
    context,negative_context,residual,readouts,norm_weight,rms=[
        t.double().cpu() for t in (context,negative_context,residual,readouts,norm_weight,rms)]
    if (context.ndim!=2 or negative_context.ndim!=2 or not len(context) or not len(negative_context)
            or context.shape[1]!=negative_context.shape[1] or readouts.ndim!=2
            or norm_weight.shape!=(readouts.shape[1],) or rms.shape!=(len(context),)
            or residual.shape!=(len(context),len(right)) or not right
            or len(set(right))!=len(right) or any(type(i) is not int or not 0<=i<readouts.shape[0] for i in right)
            or any(not t.isfinite().all() for t in (context,negative_context,residual,readouts,norm_weight,rms))
            or not (rms>0).all() or not 0<penalty<=10):
        raise ValueError("invalid transport calibration")
    basis=readouts*norm_weight[None,:]
    rows=choose_rows(basis,count)
    b=basis[:,rows]
    target=torch.zeros(len(context),readouts.shape[0],dtype=torch.double)
    target[:,list(right)]=residual*rms[:,None]
    design=torch.cat([context,negative_context])
    response=torch.cat([target,torch.zeros(len(negative_context),target.shape[1],dtype=torch.double)])
    w=ridge(design,response,penalty)
    # Force the linearized non-right coordinates to zero, including any
    # numerical cross-talk in the response solver.
    mask=torch.ones(readouts.shape[0],dtype=torch.bool)
    mask[list(right)]=False
    w[:,mask]=0
    delta=torch.linalg.pinv(b,rtol=1e-9)@w.T
    predicted=(context@delta.T)@b.T/rms[:,None]
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite transport")
    return rows,delta,dict(rank=int(torch.linalg.matrix_rank(b)),delta_norm=float(delta.norm()),
        right_rmse=float((predicted[:,list(right)]-residual).square().mean().sqrt()),
        other_max=float(predicted[:,mask].abs().max()) if mask.any() else 0.,
        negative_rms=float((negative_context@delta.T).square().mean().sqrt()))
