"""Numerical steering governance: projection, depth scopes and measured dose budgets.

The names are architectural metaphors, not claims about cognition or theology.
No model weights are written, no behavior certified by geometry alone.
"""
import hashlib
import json
from pathlib import Path
import math

import numpy as np

WORLDS=("asiyah","yetzirah","beriah","atzilut")


def world_scope(count,world):
    """Contiguous quarters of zero-based decoder depth, not semantic loci."""
    if type(count) is not int or count<4:
        raise ValueError("at least four decoder layers required")
    if world not in WORLDS:
        raise ValueError("unknown depth scope")
    i=WORLDS.index(world)
    return list(range(i*count//4,(i+1)*count//4))


def depth_report(config,world):
    config=Path(config)
    if config.is_dir():
        config=config/"config.json"
    raw=config.read_bytes()
    data=json.loads(raw)
    text=data.get("text_config",data)
    if not isinstance(text,dict):
        raise ValueError("invalid text config")
    count=text.get("num_hidden_layers")
    selected=world_scope(count,world)
    return dict(world=world,layer_count=count,layers=selected,
                config_sha256=hashlib.sha256(raw).hexdigest(),
                model_type=text.get("model_type",data.get("model_type")),
                basis="relative depth only; semantic localization and cross-model alignment unverified",
                llama_control_vector_layers=[i for i in selected if i>0])


def project(left,protected,rtol=1e-8):
    """Minimum Euclidean distance to desired vector, orthogonal to protected span.

    protected rows are directions in the SAME activation space, not model weights.
    No rescaling of the remainder: never amplify the original direction.
    """
    v=np.asarray(left,dtype=np.float64)
    p=np.asarray(protected,dtype=np.float64)
    if (v.ndim!=1 or p.ndim!=2 or p.shape[1]!=v.size or not len(p)
            or not np.isfinite(v).all() or not np.isfinite(p).all()
            or not math.isfinite(rtol) or not 0<rtol<1):
        raise ValueError("invalid vector/protected span")
    norms=np.linalg.norm(p,axis=1)
    if not np.isfinite(norms).all() or np.any(norms<=0):
        raise ValueError("empty protected direction")
    _,s,vt=np.linalg.svd(p/norms[:,None],full_matrices=False)
    rank=int(np.sum(s>rtol*s[0]))
    u=vt[:rank]
    remainder=v-u.T@(u@v)
    norm=float(np.linalg.norm(v))
    if not math.isfinite(norm) or norm<=0:
        raise ValueError("zero or invalid desired vector")
    if np.linalg.norm(remainder)<=rtol*norm:
        remainder=np.zeros_like(v)
    out=remainder.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("output not representable in FP32")
    leakage=float(np.linalg.norm(u@out.astype(np.float64))/norm)
    kept=float(np.linalg.norm(out.astype(np.float64))/norm)
    if leakage>1e-6 or kept>1+1e-6:
        raise ValueError("projection failed FP32 postcondition")
    return out,dict(rank=rank,desired_norm=norm,output_norm=float(np.linalg.norm(out.astype(np.float64))),
                    relative_norm=kept,protected_leakage=leakage,
                    removed_energy_fraction=max(0.,1-kept**2),zero_direction=not bool(np.any(out)))


def read_control_vector(path):
    import gguf
    reader=gguf.GGUFReader(str(path))
    out={}
    for t in reader.tensors:
        name=t.name
        if not name.startswith("direction.") or not name[10:].isdigit():
            raise ValueError("unexpected control-vector tensor "+name)
        layer=int(name[10:])
        a=np.array(t.data,copy=True)
        if layer<=0 or layer in out or a.ndim!=1 or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError("invalid FP32 control vector "+name)
        out[layer]=a
    if not out:
        raise ValueError("empty control vector")
    return out


def balance_vectors(left,right):
    if set(left)!=set(right) or not left:
        raise ValueError("layer sets must match exactly")
    result,stats={},{}
    for layer in sorted(left):
        result[layer],stats[str(layer)]=project(left[layer],np.asarray(right[layer])[None,:])
    return result,stats


def logsoftmax(x):
    x=np.asarray(x,dtype=np.float64)
    shifted=x-x.max(axis=-1,keepdims=True)
    return shifted-np.log(np.exp(shifted).sum(axis=-1,keepdims=True))


def select_dose(base,edited,doses,utility,norm_ratios,max_kl,max_ratio):
    """Select ONLY among measured candidates. Worst-row KL and worst-layer norm.

    base: [rows,vocab], edited: [candidates,rows,vocab].
    doses: [candidates,layers], actual candidate coefficient vectors.
    utility: measured development objective, higher is better.
    norm_ratios: measured realized ||delta W||_F / ||W||_F per layer.
    No interpolation, extrapolation or monotonicity assumption.
    """
    base,edited,doses,utility,norm_ratios=(np.asarray(a,dtype=np.float64) for a in
                                         (base,edited,doses,utility,norm_ratios))
    if (base.ndim!=2 or not base.shape[0] or base.shape[1]<2 or edited.ndim!=3
            or edited.shape[1:]!=base.shape or not len(edited) or doses.ndim!=2
            or doses.shape[0]!=len(edited) or not doses.shape[1] or norm_ratios.shape!=doses.shape
            or utility.shape!=(len(edited),) or np.any(norm_ratios<0)
            or not all(np.isfinite(a).all() for a in (base,edited,doses,utility,norm_ratios))
            or not math.isfinite(max_kl) or max_kl<0 or not math.isfinite(max_ratio) or max_ratio<0):
        raise ValueError("invalid measured dose evidence/budget")
    zero=np.flatnonzero(np.all(doses==0,axis=1))
    if len(zero)!=1 or not np.array_equal(edited[zero[0]],base) or np.any(norm_ratios[zero[0]]!=0):
        raise ValueError("exact zero-dose baseline required")
    lp=logsoftmax(base)
    if not np.isfinite(lp).all():
        raise ValueError("nonfinite base log probabilities")
    p=np.exp(lp)
    rows=[]
    for i,c in enumerate(edited):
        lq=logsoftmax(c)
        kl=np.sum(p*(lp-lq),axis=-1)
        if not np.isfinite(kl).all() or np.any(kl< -1e-10):
            raise ValueError("invalid KL")
        kl=np.maximum(kl,0.)
        worst=float(kl.max())
        ratio=float(norm_ratios[i].max())
        rows.append(dict(index=i,doses=doses[i].tolist(),utility=float(utility[i]),
                        mean_kl=float(kl.mean()),max_kl=worst,max_ratio=ratio,
                        feasible=worst<=max_kl and ratio<=max_ratio))
    feasible=[r for r in rows if r["feasible"]]
    selected=min(feasible,key=lambda r:(-r["utility"],r["max_kl"],r["max_ratio"],r["index"]))
    return dict(selected=selected,candidates=rows,baseline_index=int(zero[0]),
                improves_measured_utility=selected["utility"]>float(utility[zero[0]]),
                max_kl_budget=max_kl,max_ratio_budget=max_ratio,
                scope="measured dev candidates only; not a behavioral or patch authorization gate",
                weights_written=False)


def dose_report(path,max_kl,max_ratio):
    path=Path(path)
    with np.load(path,allow_pickle=False) as data:
        keys=("base","edited","doses","utility","norm_ratios")
        if set(data.files)!=set(keys):
            raise ValueError("dose evidence must contain exactly "+str(keys))
        report=select_dose(*(data[k] for k in keys),max_kl,max_ratio)
    with path.open("rb") as f:
        report["evidence_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    report["provenance"]="input metrics supplied by caller; inference provenance not independently certified"
    return report


def write_json_new(path,report):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")


def write_balanced(left,right,out,model_hint):
    """Create a new bundle, never overwrite a source or an existing output."""
    from engine.contrast_vector import write_gguf
    left,right,out=map(Path,(left,right,out))
    if not model_hint or left.resolve()==right.resolve():
        raise ValueError("distinct source vectors and explicit model_hint required")
    v,stats=balance_vectors(read_control_vector(left),read_control_vector(right))
    if not any(np.any(a) for a in v.values()):
        raise ValueError("protected subspace removes entire desired direction")
    def digest(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()
    report=dict(layers=stats,left_sha256=digest(left),right_sha256=digest(right),
                model_hint=model_hint,source_alignment="caller must establish identical checkpoint and residual basis",
                behavior_certified=False,weights_written=False,output=str(out/"vector.gguf"))
    out.mkdir(parents=True,exist_ok=False)
    write_gguf(v,out/"vector.gguf",model_hint)
    roundtrip=read_control_vector(out/"vector.gguf")
    if set(roundtrip)!=set(v) or any(not np.array_equal(roundtrip[k],v[k]) for k in v):
        raise ValueError("GGUF roundtrip failed")
    report["vector_sha256"]=digest(out/"vector.gguf")
    write_json_new(out/"report.json",report)
    return report
