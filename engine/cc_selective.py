"""Native rank-one gain fitting with measured preservation keys.

A candidate deltaW = outer(v, u) produces v * (x @ u).
This module fits u only; it neither writes weights nor certifies behavior.
"""
import numpy as np

from engine.preserving import compile_preserving


def fit_gain(target_sequences, protected_sequences, ridge=.01, rcond=1e-8):
    """Fit unconditional and protected gain using the same weighted target rows.

    Each target sequence contributes equal total squared-error weight.
    Preservation rows constrain the null space, normalized individually.
    Coefficients returned as FP32, with diagnostics on the realized precision.
    """
    def checked(seqs):
        rows=[np.asarray(x,dtype=np.float64) for x in seqs]
        if not rows or any(x.ndim!=2 or not x.shape[0] or not x.shape[1]
                           or not np.isfinite(x).all() for x in rows):
            raise ValueError("nonempty finite sequence key matrices required")
        if len({x.shape[1] for x in rows})!=1:
            raise ValueError("inconsistent key widths")
        return rows
    t,p=checked(target_sequences),checked(protected_sequences)
    if t[0].shape[1]!=p[0].shape[1] or not np.isfinite(ridge) or ridge<=0 or not 0<rcond<1:
        raise ValueError("incompatible keys or regularization")
    rms=float(np.sqrt(np.mean(np.concatenate([np.sum(x*x,axis=1) for x in t]))))
    if not np.isfinite(rms) or rms<=0:
        raise ValueError("zero or invalid target scale")
    a=np.concatenate([x/rms/np.sqrt(len(x)) for x in t])
    y=np.concatenate([np.full(len(x),1/np.sqrt(len(x))) for x in t])
    b=np.concatenate(p)
    norms=np.linalg.norm(b,axis=1)
    if not np.isfinite(norms).all() or np.any(norms<=0):
        raise ValueError("zero or invalid preservation key")
    b=b/norms[:,None]
    lam=ridge*len(t)
    gram=a@a.T+lam*np.eye(len(a))
    raw=a.T@np.linalg.solve(gram,y)
    selected,diag=compile_preserving(a,y,b,ridge=lam,rcond=rcond)
    out={}
    stats={}
    for name,u in (("uniform",raw),("selective",selected)):
        u=(u/rms).astype(np.float32)
        if not np.isfinite(u).all():
            raise ValueError("gain coefficient overflow")
        x=u.astype(np.float64)
        out[name]=u
        stats[name]=dict(norm=float(np.linalg.norm(x)),
                         target_rmse=float(np.sqrt(np.mean([np.mean((k@x-1)**2) for k in t]))),
                         protected_max=float(max(np.max(np.abs(k@x)) for k in p)))
    return out,dict(rms=rms,ridge_absolute=lam,uniform_condition=float(np.linalg.cond(gram)),
                    preservation=diag,fit=stats,target_sequences=len(t),
                    target_rows=sum(map(len,t)),protected_rows=sum(map(len,p)),
                    weights_written=False,behavior_verified=False)


def gain_stats(keys,coefficient,target):
    k=np.asarray(keys,dtype=np.float64)
    u=np.asarray(coefficient,dtype=np.float64)
    if (k.ndim!=2 or not len(k) or u.shape!=(k.shape[1],)
            or not np.isfinite(k).all() or not np.isfinite(u).all() or target not in (0,1)):
        raise ValueError("invalid gain measurement")
    gain=k@u
    err=np.abs(gain-target)
    return dict(rows=len(k),median_error=float(np.median(err)),p95_error=float(np.quantile(err,.95)),
                max_error=float(err.max()),gains=gain.tolist())


def evaluate_gate(records):
    """Fixed S1 geometry gate. Both arms share exactly the same measured rows."""
    required={"math","math_prefix","code","general"}
    if set(records)!={"uniform","selective"} or any(set(x)!=required for x in records.values()):
        raise ValueError("missing evaluation groups")
    s=records["selective"]
    u=records["uniform"]
    for group in required:
        if len(s[group])!=8 or len(u[group])!=8:
            raise ValueError("expected eight sequences per group")
        for a,b in zip(s[group],u[group],strict=True):
            if a["rows"]!=b["rows"] or not a["rows"] or len(a["gains"])!=a["rows"] or len(b["gains"])!=b["rows"]:
                raise ValueError("gain denominator mismatch")
    p95=lambda seqs:float(np.quantile(np.abs([v for x in seqs for v in x["gains"]]),.95))
    base,edit=p95(u["code"]),p95(s["code"])
    gates={"math":all(x["median_error"]<=.5 for x in s["math"]),
           "code_relative":base>0 and edit<=.5*base}
    for group in ("math_prefix","code","general"):
        gates[group]=all(x["p95_error"]<=.15 and x["max_error"]<=.5 for x in s[group])
    return dict(gates=gates,passed=all(gates.values()),uniform_code_p95=base,selective_code_p95=edit)
