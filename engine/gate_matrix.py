"""Read-only pairwise LoRA geometry (2..22 adapters, at most 231 pairs).

No dense weight updates, no adapter merging, no behavioral prediction.
Only ordinary local PEFT linear LoRA and rsLoRA with uniform rank/alpha.
"""
from contextlib import ExitStack
import hashlib
import itertools
import json
import math
from pathlib import Path

import torch

A_SUFFIX=".lora_A.weight"
B_SUFFIX=".lora_B.weight"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_manifest(path):
    path=Path(path).resolve()
    data=json.loads(path.read_text(encoding="utf-8"))
    if set(data)!={"base_model","adapters"} or not isinstance(data["base_model"],str) or not data["base_model"]:
        raise ValueError("manifest requires base_model and adapters")
    entries=data["adapters"]
    if not isinstance(entries,list) or not 2<=len(entries)<=22:
        raise ValueError("2..22 adapters required")
    result=[]
    for e in entries:
        if not isinstance(e,dict) or set(e)!={"id","path"} or any(
                not isinstance(e[k],str) or not e[k] for k in e):
            raise ValueError("adapter entry requires id/path")
        d=(path.parent/e["path"]).resolve()
        if not d.is_dir():
            raise ValueError("local adapter directory required")
        result.append((e["id"],d))
    if len({x[0] for x in result})!=len(result) or len({x[1] for x in result})!=len(result):
        raise ValueError("duplicate adapter identity/path")
    return data["base_model"],result


def config(path,base):
    c=json.loads(Path(path).read_text(encoding="utf-8"))
    if c.get("peft_type")!="LORA" or c.get("base_model_name_or_path")!=base:
        raise ValueError("LoRA type or declared base mismatch")
    if c.get("bias","none")!="none" or any(c.get(k) for k in (
            "use_dora","fan_in_fan_out","lora_bias","rank_pattern","alpha_pattern",
            "modules_to_save","target_parameters","alora_invocation_tokens",
            "layer_replication","use_qalora","megatron_config","trainable_token_indices",
            "arrow_config")):
        raise ValueError("unsupported LoRA variant; only uniform linear LoRA/rsLoRA")
    r=c.get("r")
    alpha=c.get("lora_alpha")
    rs=c.get("use_rslora",False)
    if type(r) is not int or r<=0 or type(alpha) not in (int,float) or not math.isfinite(alpha) or alpha<=0 or type(rs) is not bool:
        raise ValueError("invalid LoRA rank/alpha")
    return r,alpha/(math.sqrt(r) if rs else r),c.get("revision")


def compact(A,B,scale):
    """Delta = Qb @ C @ Qa.T. Only rank-sized core, never dense Delta."""
    if (A.ndim!=2 or B.ndim!=2 or A.shape[0]!=B.shape[1] or not min(*A.shape,*B.shape)
            or not A.is_floating_point() or not B.is_floating_point()
            or not math.isfinite(scale)):
        raise ValueError("invalid LoRA factors")
    A,B=A.double(),B.double()
    if not torch.isfinite(A).all() or not torch.isfinite(B).all():
        raise ValueError("nonfinite LoRA factors")
    qa,ra=torch.linalg.qr(A.T,mode="reduced")
    qb,rb=torch.linalg.qr(B,mode="reduced")
    core=scale*(rb@ra.T)
    if not torch.isfinite(core).all():
        raise ValueError("nonfinite compact delta")
    return qb,core,qa


def norm2(x):
    return float((x[1]**2).sum())


def dot(x,y):
    qb,c,qa=x
    rb,d,ra=y
    if qb.shape[0]!=rb.shape[0] or qa.shape[0]!=ra.shape[0]:
        raise ValueError("different base tensor shapes")
    return float((c*((qb.T@rb)@d@(ra.T@qa))).sum())


def summarize(aa,bb,ab):
    if not all(math.isfinite(x) for x in (aa,bb,ab)) or min(aa,bb)<0:
        raise ValueError("invalid Gram energy")
    denom=math.sqrt(aa)*math.sqrt(bb)
    cosine=ab/denom if denom else None
    if cosine is not None and abs(cosine)>1+1e-8:
        raise ValueError("invalid normalized inner product")
    if cosine is not None:
        cosine=max(-1.,min(1.,cosine))
    total=aa+bb+2*ab
    if total < -1e-8*(aa+bb):
        raise ValueError("negative combined energy")
    return dict(dot=ab,cosine=cosine,norm_left=math.sqrt(aa),norm_right=math.sqrt(bb),
                sum_norm=math.sqrt(max(0.,total)),
                cross_energy_fraction=2*ab/(aa+bb) if aa+bb else None)


def module_keys(reader):
    keys=set(reader.keys())
    a={k[:-len(A_SUFFIX)] for k in keys if k.endswith(A_SUFFIX)}
    b={k[:-len(B_SUFFIX)] for k in keys if k.endswith(B_SUFFIX)}
    if not a or a!=b or keys!={s+suffix for s in a for suffix in (A_SUFFIX,B_SUFFIX)}:
        raise ValueError("unpaired or unsupported adapter tensors")
    return a


def analyze(path):
    from safetensors import safe_open
    path=Path(path).resolve()
    manifest_sha=digest(path)
    base,entries=read_manifest(path)
    provenance=[]
    with ExitStack() as stack:
        readers=[]
        modules=[]
        for name,d in entries:
            c,w=d/"adapter_config.json",d/"adapter_model.safetensors"
            if sorted(p.name for p in d.glob("*.safetensors"))!=[w.name]:
                raise ValueError("one standard adapter_model.safetensors required")
            csha,wsha=digest(c),digest(w)
            rank,scale,revision=config(c,base)
            reader=stack.enter_context(safe_open(str(w),framework="pt",device="cpu"))
            readers.append((reader,rank,scale))
            modules.append(module_keys(reader))
            provenance.append(dict(id=name,path=str(d),config_sha256=csha,
                                   weights_sha256=wsha,rank=rank,scale=scale,revision=revision))
        revisions={p["revision"] for p in provenance}
        if len(revisions)!=1:
            raise ValueError("declared base revisions differ")
        n=len(entries)
        pairs=list(itertools.combinations(range(n),2))
        sums=[0.]*n
        cross={ij:0. for ij in pairs}
        shared={ij:0 for ij in pairs}
        details={ij:[] for ij in pairs}
        # Only one module's low-rank factors are resident at a time.
        for module in sorted(set.union(*modules)):
            factors={}
            energies={}
            shape=None
            for i,(reader,rank,scale) in enumerate(readers):
                if module not in modules[i]:
                    continue
                A=reader.get_tensor(module+A_SUFFIX)
                B=reader.get_tensor(module+B_SUFFIX)
                if A.ndim!=2 or B.ndim!=2 or A.shape[0]!=rank or B.shape[1]!=rank:
                    raise ValueError("factor rank differs from declared uniform rank")
                current=(B.shape[0],A.shape[1])
                if shape is not None and current!=shape:
                    raise ValueError("incompatible shapes for "+module)
                shape=current
                factors[i]=compact(A,B,scale)
                energies[i]=norm2(factors[i])
                sums[i]+=energies[i]
            for i,j in itertools.combinations(factors,2):
                value=dot(factors[i],factors[j])
                cross[i,j]+=value
                shared[i,j]+=1
                details[i,j].append(dict(module=module,**summarize(energies[i],energies[j],value)))
    if digest(path)!=manifest_sha:
        raise RuntimeError("manifest changed")
    for p in provenance:
        d=Path(p["path"])
        if digest(d/"adapter_config.json")!=p["config_sha256"] or digest(d/"adapter_model.safetensors")!=p["weights_sha256"]:
            raise RuntimeError("input adapter changed")
    records=[]
    for i,j in pairs:
        records.append(dict(left=entries[i][0],right=entries[j][0],
            shared_modules=shared[i,j],union_modules=len(modules[i]|modules[j]),
            **summarize(sums[i],sums[j],cross[i,j]),modules=details[i,j]))
    return dict(base_model_declared=base,base_revision_declared=provenance[0]["revision"],
                base_alignment="declared identity only; actual common checkpoint not verified",
                manifest_sha256=manifest_sha,adapters=provenance,pair_count=len(records),
                pairs=records,weights_written=False,behavior_certified=False,
                interpretation="positive/negative cross energy describes geometry, not skill compatibility")


def cli():
    import argparse
    from engine.balanced_governance import write_json_new
    from engine.wsplang import check_report_path
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    _,entries=read_manifest(args.manifest)
    out=check_report_path(args.out.resolve(),[args.manifest,*[d for _,d in entries]])
    if out.suffix.lower()!=".json" or out.exists():
        raise ValueError("new JSON report required")
    write_json_new(out,analyze(args.manifest))


if __name__=="__main__":
    cli()
