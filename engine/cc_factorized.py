"""Read-only fitting of a hypothetical native SwiGLU selection unit."""
import numpy as np
import torch
from torch.nn.functional import silu


def fit_factorized(sequences, ridge=.01):
    """Sequences: (domain, answer_start, matrix) with last token excluded.

    All three domains contribute both phases; no labels are needed at inference.
    """
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("invalid ridge")
    seqs=[]
    for domain,start,keys in sequences:
        x=np.asarray(keys,dtype=np.float64)
        if (domain not in ("math","code","general") or x.ndim!=2
                or type(start) is not int or not 0<start<len(x)
                or not x.shape[1] or not np.isfinite(x).all()):
            raise ValueError("invalid sequence keys")
        seqs.append((domain,start,x))
    if (not seqs or len({x.shape[1] for _,_,x in seqs})!=1
            or {d for d,_,_ in seqs}!={"math","code","general"}):
        raise ValueError("three compatible domains required")
    x=np.concatenate([x for _,_,x in seqs])
    rms=float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
    if not np.isfinite(rms) or rms<=0:
        raise ValueError("invalid feature norm")
    stats={}
    def fit(name,labels,values,positive_only=False):
        rows=[]
        targets=[]
        groups=(True,) if positive_only else (True,False)
        for group in groups:
            present=sum(bool(np.any(p==group)) for p in labels)
            if not present:
                raise ValueError("empty fit class")
            for (_,_,k),p,y in zip(seqs,labels,values,strict=True):
                mask=p==group
                n=int(mask.sum())
                if n:
                    w=np.sqrt(1/(len(groups)*present*n))
                    rows.append(k[mask]*(w/rms))
                    targets.append(y[mask]*w)
        a,b=np.concatenate(rows),np.concatenate(targets)
        gram=a@a.T+ridge*np.eye(len(a))
        solution=(a.T@np.linalg.solve(gram,b))/rms
        out=solution.astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError("nonfinite coefficient")
        stats[name]=dict(rows=len(a),condition=float(np.linalg.cond(gram)),
                         weighted_rmse=float(np.sqrt(np.sum((a@(out.astype(np.float64)*rms)-b)**2))),
                         norm=float(np.linalg.norm(out.astype(np.float64))))
        return out
    domain=[np.full(len(k),d=="math") for d,_,k in seqs]
    phase=[np.arange(len(k))>=s for _,s,k in seqs]
    target=[d&p for d,p in zip(domain,phase,strict=True)]
    inv_silu3=(1+np.exp(-3.))/3.
    g=fit("gate",domain,[np.where(z,3.,-3.) for z in domain])
    a=fit("up",phase,[z.astype(np.float64)*inv_silu3 for z in phase])
    linear=fit("linear",target,[z.astype(np.float64) for z in target])
    uniform=fit("uniform",target,[z.astype(np.float64) for z in target],positive_only=True)
    return dict(gate=g,up=a,linear=linear,uniform=uniform),dict(rms=rms,ridge=ridge,fit=stats,
              sequences=len(seqs),rows=len(x),behavior_verified=False,weights_written=False)


@torch.inference_mode()
def gains(keys,coeff):
    x=torch.as_tensor(keys,dtype=torch.float32)
    if x.ndim!=2 or not len(x) or not torch.isfinite(x).all():
        raise ValueError("invalid measured keys")
    params={name:torch.as_tensor(v,dtype=torch.float32) for name,v in coeff.items()}
    if set(params)!={"gate","up","linear","uniform"} or any(
            t.shape!=(x.shape[1],) or not torch.isfinite(t).all() for t in params.values()):
        raise ValueError("invalid frozen coefficient")
    g=x@params["gate"]
    a=x@params["up"]
    return {k:v.cpu().numpy() for k,v in
            dict(factorized=silu(g)*a,linear=x@params["linear"],uniform=x@params["uniform"],
                 gate=g,up=a).items()}


def evaluate(records):
    groups={"math","math_prefix","code","general","prose"}
    arms={"factorized","linear","uniform"}
    if set(records)!=arms or any(set(x)!=groups for x in records.values()):
        raise ValueError("missing groups or arms")
    summary={}
    for arm,data in records.items():
        summary[arm]={}
        for group,rows in data.items():
            if len(rows)!=8:
                raise ValueError("expected eight sequences per group")
            values=[np.asarray(r,dtype=np.float64) for r in rows]
            if any(v.ndim!=1 or not len(v) or not np.isfinite(v).all() for v in values):
                raise ValueError("bad gain rows")
            for i,v in enumerate(values):
                if len(v)!=len(records["uniform"][group][i]):
                    raise ValueError("mismatched gain rows")
            errors=[np.abs(v-int(group=="math")) for v in values]
            summary[arm][group]=dict(worst_median=float(max(np.median(e) for e in errors)),
                worst_p95=float(max(np.quantile(e,.95) for e in errors)),
                worst_max=float(max(e.max() for e in errors)))
    def protected_p95(arm):
        return float(np.quantile(np.abs(np.concatenate([
            np.asarray(row) for group in sorted(groups-{"math"})
            for row in records[arm][group]])),.95))
    baseline=protected_p95("uniform")
    results={}
    for arm in ("linear","factorized"):
        s=summary[arm]
        p95=protected_p95(arm)
        gate={"math":s["math"]["worst_median"]<=.5,
              "relative":baseline>0 and p95<=.5*baseline}
        for group in sorted(groups-{"math"}):
            gate[group]=s[group]["worst_p95"]<=.15 and s[group]["worst_max"]<=.5
        results[arm]=dict(gates=gate,passed=all(gate.values()),protected_p95=p95)
    choice="linear" if results["linear"]["passed"] else "factorized" if results["factorized"]["passed"] else None
    return dict(results=results,selected=choice,uniform_protected_p95=baseline,summary=summary,
                behavior_verified=False,weights_written=False)
