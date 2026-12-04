"""T4A: exact same-model contextual localization, no learned bridge or edits."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp import verify_trace as v
from lab.probes.tinyllama_wsp.bridge_trace import SOURCE
from lab.probes.tinyllama_wsp.bridge_digits import anchors, slots, shift_groups

SEED=20261204
PRIOR={
    "anchors.json":"455651583d2280eee3d8e7744ba09f9ca75d45fcfcd073753308c9c0db864b0c",
    "recipient_requests.json":"233cecb819efede4c7855abd8df18f44078b5e0b2f0831b5a84c55524065ed2a",
    "report.json":"7fb180bae1dae359e8aa42cf47709825091303e535979e181381cdac0ce672d0",
    "captures.npz":"05179d64c49c53e5b15401f91a84e305b1571bc9fbe5cc177afadcfbafa18e35",
    "records.json":"998583a86f256a762dd76fbecd533f4ac93ac6eddd0e96cd4255dbb014d9421b",
}
ARMS=("base","self","full","last","prefix","digits","propagated","random","wrong")


def pairs(rows,requests):
    lookup={r["id"]:r for r in rows}
    idx={(r["group"],r["position"]):r for r in requests}
    result=[]
    for key,other in shift_groups(rows[128:]).items():
        a,b=(str(lookup[k]["value"]) for k in (key,other))
        j=next(i for i,(p,q) in enumerate(zip(a,b,strict=True)) if p!=q)
        s,r=idx[key,j],idx[other,j]
        src,dst=s["ids"],r["ids"]
        if len(src)!=len(dst) or s["expected"]==r["expected"]:
            raise ValueError("pair mismatch")
        if s["digit"]!=a[j] or r["digit"]!=b[j]:
            raise ValueError("digit identity")
        changed=[i for i,(p,q) in enumerate(zip(src,dst,strict=True)) if p!=q]
        if not changed or len(changed)!=sum(p!=q for p,q in zip(a,b,strict=True)):
            raise ValueError("changed input count")
        if max(changed)>=len(src)-1-j:
            raise ValueError("answer prefix differs")
        if j and src[-j:]!=dst[-j:]:
            raise ValueError("shared answer prefix")
        result.append(dict(id=key,other=other,position=j,source_ids=src,recipient_ids=dst,
                           desired=s["expected"],requested=r["expected"],changed=changed))
    if len(result)!=32:
        raise ValueError("pair denominator")
    return result


@torch.inference_mode()
def forward(model,ids,replacement=None):
    seen=[]
    def hook(_module,_args,out):
        h=out[0] if isinstance(out,tuple) else out
        if h.shape!=(1,len(ids),2048):
            raise ValueError("residual shape")
        seen.append(h[0].detach().clone())
        if replacement is None:
            return None
        if replacement.shape!=h[0].shape or not torch.isfinite(replacement).all():
            raise ValueError("replacement shape or finite")
        w=h.clone()
        w[0].copy_(replacement)
        if not torch.equal(w[0],replacement):
            raise RuntimeError("replacement failed")
        return (w,*out[1:]) if isinstance(out,tuple) else w
    handle=model.model.layers[13].register_forward_hook(hook)
    try:
        x=torch.tensor([ids],dtype=torch.long)
        z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    finally:
        handle.remove()
    if len(seen)!=1 or not torch.isfinite(z).all() or not torch.isfinite(seen[0]).all():
        raise ValueError("invalid forward")
    return z.clone(),seen[0]


def replacement(base,source,positions):
    h=base.clone()
    h[positions]=source[positions]
    return h


def record(z,h,base,positions,pair):
    d,r=pair["desired"],pair["requested"]
    other=z.clone(); other[d]=-torch.inf
    return dict(prediction=int(z.argmax()),desired=d,requested=r,correct=int(z.argmax())==d,
                margin=float(z[d]-z[r]),full_margin=float(z[d]-other.max()),
                logits_sha256=hashlib.sha256(z.contiguous().numpy().tobytes()).hexdigest(),
                norm=float(torch.linalg.vector_norm((h-base).double())),positions=positions)


def self_test():
    x=torch.zeros(5,3); y=torch.ones_like(x)
    h=replacement(x,y,[0,2])
    assert torch.equal(h.sum(1),torch.tensor([3.,0.,3.,0.,0.]))
    assert torch.equal(replacement(x,y,list(range(5))),y)
    print("T4A_SELF_TEST PASS")


def inputs(path):
    for name,expected in PRIOR.items():
        actual=v.sha(path/name)
        if actual!=expected:
            raise ValueError(f"T3D frozen artifact {name}: expected {expected}, got {actual}")
    if v.read(path/"report.json")["status"]!="T3D_LAST_TOKEN_NOT_SUPPORTED":
        raise ValueError("T3D closure")
    rows=v.read(path/"anchors.json")
    if rows!=anchors():
        raise ValueError("frozen cohort")
    return rows,v.read(path/"recipient_requests.json")


@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t4a-context-v1",status="INCONCLUSIVE",gradient_steps=0,
                weights_written=False,cross_family_transfer=False,arithmetic_claim=False)
    def save(phase):
        report["phase"]=phase
        v.write(out/"report.json",report)
    try:
        rows,requests=inputs(a.prior)
        cohort=pairs(rows,requests)
        v.write(out/"manifest.json",cohort)
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!=SOURCE or meta["layer"]!=13 or meta["hidden_size"]!=2048:
            raise ValueError("recipient identity")
        if slots(tok,rows,False)!=requests:
            raise ValueError("archived token layout")
        report["recipient"]=meta
        save("causal")
        records={arm:{} for arm in ARMS}
        rng=np.random.default_rng(SEED)
        for pair in cohort:
            key=pair["id"]
            src,dst=pair["source_ids"],pair["recipient_ids"]
            dz,dh=forward(model,src)
            bz,bh=forward(model,dst)
            if int(dz.argmax())!=pair["desired"] or int(bz.argmax())!=pair["requested"]:
                raise ValueError("source/recipient digit qualification")
            n=len(src)
            prefix=list(range(n-1))
            masks=dict(self=list(range(n)),full=list(range(n)),last=[n-1],prefix=prefix,
                       digits=pair["changed"],propagated=list(range(max(pair["changed"])+1,n-1)),
                       random=prefix,wrong=prefix)
            records["base"][key]=record(bz,bh,bh,[],pair)
            records["base"][key]["donor_logits_sha256"]=hashlib.sha256(dz.contiguous().numpy().tobytes()).hexdigest()
            for arm,positions in masks.items():
                target=bh if arm in ("self","wrong") else dh
                h=replacement(bh,target,positions)
                if arm=="random":
                    exact=(dh[prefix]-bh[prefix]).double()
                    u=torch.from_numpy(rng.normal(size=exact.shape))
                    norm=torch.linalg.vector_norm(exact)
                    h=bh.clone()
                    h[prefix]=(bh[prefix].double()+u*(norm/torch.linalg.vector_norm(u))).float()
                    actual=torch.linalg.vector_norm((h[prefix]-bh[prefix]).double())
                    if abs(float(actual-norm))>1e-5*max(1.,float(norm)):
                        raise ValueError("random norm mismatch")
                z,_=forward(model,dst,h)
                if arm in ("self","wrong") and not torch.equal(z,bz):
                    raise RuntimeError("self replay parity")
                if arm=="full" and not torch.equal(z,dz):
                    raise RuntimeError("full sequence replay parity")
                records[arm][key]=record(z,h,bh,positions,pair)
            print("T4A_PAIR",key,flush=True)
        counts={arm:sum(x["correct"] for x in recs.values()) for arm,recs in records.items()}
        p=counts["prefix"]
        gates=dict(minimum=p>=23,over_last=p-counts["last"]>=8,
                   over_base=p-counts["base"]>=8,over_random=p-counts["random"]>=8)
        v.write(out/"records.json",records)
        t.verify(root,model,meta)
        inputs(a.prior)
        report.update(status="T4A_CONTEXT_PREFIX_SUPPORTED" if all(gates.values()) else "T4A_CONTEXT_PREFIX_NOT_SUPPORTED",
                      counts=counts,gates=gates,full_replay_parity=32,self_parity=32,wrong_parity=32,
                      source_unchanged=True,records_sha256=v.sha(out/"records.json"))
        save("complete")
        print("TINYLLAMA_T4A_RESULT",report["status"],counts,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--prior",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.prior is not None and a.out is not None:
        run(a)
    else:
        p.error("provide both paths or --self-test")
