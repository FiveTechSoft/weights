"""Compile sparse V updates using measured attention routing and RMS response.

Only a low-dimensional algebraic fit. Attention probabilities are frozen
because Q/K are unchanged; RMS linearization is verified by native forwards.
"""
import torch

from engine.native_skill import ridge


def compile_value(pooled, residual_states, target, readouts, norm_weight, output_weight,
                  *, kv_heads, group, right=(3,4,7,8), channels=8, rank=16,
                  penalty=.01, eps=1e-6):
    """Fit one shared KV group's V rows using all query heads in that group.

    pooled[n,h,:] = sum_t attention[n,h,last,t] * normed_input[n,t,:].
    target contains desired right-factor changes (zero on protected prompts).
    """
    pooled,r,target,readouts,norm_weight,output_weight=[
        t.double().cpu() for t in (pooled,residual_states,target,readouts,norm_weight,output_weight)]
    if pooled.ndim!=3 or not len(pooled) or r.ndim!=2 or readouts.ndim!=2:
        raise ValueError("invalid value response dimensions")
    n,h,d=pooled.shape
    if (type(kv_heads) is not int or kv_heads<1 or h%kv_heads or type(group) is not int
            or not 0<=group<kv_heads or r.shape!=(n,d) or readouts.shape[1]!=d
            or norm_weight.shape!=(d,) or output_weight.ndim!=2 or output_weight.shape[0]!=d
            or output_weight.shape[1]%h or target.shape!=(n,len(right))
            or not right or len(set(right))!=len(right)
            or any(type(i) is not int or not 0<=i<readouts.shape[0] for i in right)
            or any(not t.isfinite().all() for t in (pooled,r,target,readouts,norm_weight,output_weight))
            or not 0<penalty<=10 or not 0<eps<1):
        raise ValueError("invalid value response data")
    width=output_weight.shape[1]//h
    if not 1<=channels<=width or not 1<=rank<=d:
        raise ValueError("invalid channel or subspace budget")
    per=h//kv_heads
    first=group*per
    x=pooled[:,first:first+per]
    # The first-order RMSNorm response includes the denominator derivative.
    rms=(r.square().mean(1)+eps).sqrt()
    b=readouts*norm_weight[None,:]
    z=(r/rms[:,None])@b.T
    response=(b[None,:,:]-z[:,:,None]*r[:,None,:]/(d*rms[:,None,None]))/rms[:,None,None]
    o=output_weight[:,first*width:(first+per)*width].reshape(d,per,width)
    coefficients=torch.einsum("nrd,dhc->nrhc",response,o)
    # Select channels and input subspace from calibration only.
    strength=coefficients[:,list(right)].square().sum((0,1,2))
    ids=strength.argsort(descending=True,stable=True)[:channels]
    cov=torch.einsum("nhd,nr->hdr",x,target).permute(1,0,2).reshape(d,-1)
    u,s,_=torch.linalg.svd(cov,full_matrices=False)
    keep=min(rank,int((s>s[0]*1e-9).sum())) if len(s) and s[0]>0 else 0
    if not keep:
        raise ValueError("no target-correlated value input direction")
    basis=u[:,:keep]
    projected=x@basis
    design=torch.einsum("nrhc,nhk->nrck",coefficients[:,:,:,ids],projected).reshape(n,readouts.shape[0],-1)
    desired=torch.zeros(n,readouts.shape[0],dtype=torch.double)
    desired[:,list(right)]=target
    w=ridge(design.flatten(0,1),desired.reshape(-1,1),penalty).flatten()
    delta=w.reshape(channels,keep)@basis.T
    pred=design@w
    other=[i for i in range(readouts.shape[0]) if i not in right]
    if not delta.isfinite().all():
        raise ValueError("nonfinite value patch")
    return ids+group*width,delta,dict(group=group,rank=keep,delta_norm=float(delta.norm()),
        right_rmse=float((pred[:,list(right)]-target).square().mean().sqrt()),
        uncorrected_rmse=float(target.square().mean().sqrt()),
        other_rms=float(pred[:,other].square().mean().sqrt()) if other else 0.)
