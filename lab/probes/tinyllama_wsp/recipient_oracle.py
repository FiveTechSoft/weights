"""T3D: isolate the intervention locus from cross-family translation."""
import argparse
from pathlib import Path
import re

import numpy as np
import torch

from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp import verify_trace as v
from lab.probes.tinyllama_wsp.bridge_trace import SOURCE, CUE, render, answer
from lab.probes.tinyllama_wsp.bridge_digits import (
    anchors, slots, copy_scores, eos_ids, decode, group_indices, shift_groups,
)

SEED=20261204
ARMS=("base","full","pca","wrong","random","mean")
PRIOR={
    "anchor_captures.npz":"f4a07bb017268f25bba94a7e43d87a58f041682059b17749ec33403eeccad702",
    "bridge.npz":"e9eb99e924f05c93540dab0cc5f136915341f2eb8dc7ecc5c40f8e478704a9a3",
    "wrong.npz":"48021326148df8c072045e91c0bb561c613b5925849b24f5295d4467ac9775b4",
    "pca.npz":"8e8c60bfb7a2ef7e84199ee975f8965e1786b812550332d1eba63cd6468515ab",
}


def check_inputs(path):
    if any(v.sha(path/n)!=h for n,h in PRIOR.items()):
        raise ValueError("T3C archive digest")
    if v.read(path/"report.json")["status"]!="T3C_COUNTERFACTUAL_NOT_SUPPORTED":
        raise ValueError("T3C closure evidence")
    rows=v.read(path/"anchors.json")
    if rows!=anchors():
        raise ValueError("T3C frozen cohort")
    return rows


@torch.inference_mode()
def replace(model,ids,target):
    visits=[]
    def hook(_module,_args,out):
        h=out[0] if isinstance(out,tuple) else out
        if h.shape!=(1,len(ids),2048):
            raise ValueError("recipient residual shape")
        visits.append(h[0,-1].detach().clone())
        w=h.clone()
        dst=torch.as_tensor(target,dtype=w.dtype,device=w.device)
        if dst.shape!=(2048,) or not torch.isfinite(dst).all():
            raise ValueError("replacement schema")
        w[0,-1].copy_(dst)
        if not torch.equal(w[0,-1],dst):
            raise RuntimeError("replacement failed")
        return (w,*out[1:]) if isinstance(out,tuple) else w
    handle=model.model.layers[13].register_forward_hook(hook)
    try:
        x=torch.tensor([ids],dtype=torch.long)
        z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    finally:
        handle.remove()
    if len(visits)!=1 or not torch.isfinite(z).all():
        raise ValueError("replacement visit/logits")
    return z.clone()


def generate(model,tok,ids,action,eos):
    gen=[]; steps=[]; logits=[]; stop="cap"; raw=""
    for j in range(8):
        prefix=ids+gen
        z,h=t.forward(model,prefix,13)
        target=action(j,h)
        norm=0.
        if target is not None:
            target=np.asarray(target,dtype=np.float32)
            norm=float(np.linalg.norm(target.astype(np.float64)-h))
            z=replace(model,prefix,target)
        logits.append(z.clone())
        n=int(z.argmax())
        steps.append(dict(position=j,prediction=n,norm=norm))
        gen.append(n)
        if n in eos:
            stop="eog"
            break
        raw=decode(tok,gen)
        if re.search(r"[0-9][^0-9]",raw):
            stop="delimiter"
            break
    return dict(generated_ids=gen,text=raw,stop=stop,answer=answer(raw,stop),steps=steps),logits


def self_test():
    rows=anchors()
    assert len(rows)==160 and sum(len(str(r["value"]))+1 for r in rows)==548
    assert len(shift_groups(rows[128:]))==32
    rng=np.random.default_rng(SEED)
    c,b=t.pca(rng.normal(size=(128,64)))
    h=rng.normal(size=64); target=rng.normal(size=64)
    replacement=h+(target-h)@b@b.T
    assert np.allclose((replacement-c)@b,(target-c)@b)
    print("T3D_SELF_TEST PASS")


@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t3d-recipient-oracle-v1",status="INCONCLUSIVE",
                weights_written=False,gradient_steps=0,cross_family_transfer=False,
                arithmetic_claim=False,sealed_confirmation=False)
    def save(phase):
        report["phase"]=phase
        v.write(out/"report.json",report)
        print("T3D_PHASE",phase,flush=True)
    try:
        rows=check_inputs(a.prior)
        lookup={r["id"]:r for r in rows}
        v.write(out/"anchors.json",rows)
        save("recipient")
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!=SOURCE or meta["layer"]!=13 or meta["hidden_size"]!=2048:
            raise ValueError("recipient identity")
        report["recipient"]=meta
        requests=slots(tok,rows,False)
        if requests!=v.read(a.prior/"recipient_requests.json"):
            raise ValueError("archived token layout")
        v.write(out/"recipient_requests.json",requests)
        rh=[];pred=[]
        for r in requests:
            z,h=t.forward(model,r["ids"],13)
            rh.append(h);pred.append(int(z.argmax()))
        rh=np.stack(rh)
        eos=eos_ids(tok,model)
        scores=copy_scores(tok,rows,requests,pred,eos)
        archived=v.read(a.prior/"copy_records.json")["recipient"]
        report["archived_copy_record_matches"]=sum(scores[k]==archived[k] for k in scores)
        report["copy_hits"]={s:sum(scores[r["id"]]["correct"] for r in rows if r["split"]==s)
                             for s in ("fit","heldout")}
        v.write(out/"copy_records.json",scores)
        with np.load(a.prior/"anchor_captures.npz",allow_pickle=False) as archive:
            old=archive["recipient"]
        if old.shape!=rh.shape or not np.isfinite(old).all():
            raise ValueError("archived residual shape")
        report["archive_relative_drift"]=float(np.linalg.norm(rh-old)/np.linalg.norm(old))
        np.savez_compressed(out/"captures.npz",recipient=rh)
        report["captures_sha256"]=v.sha(out/"captures.npz")
        if report["copy_hits"]["heldout"]<29:
            t.verify(root,model,meta)
            check_inputs(a.prior)
            report.update(status="T3D_RECIPIENT_NOT_ADMITTED",source_unchanged=True)
            save("complete")
            return
        fit=[i for i,r in enumerate(requests) if lookup[r["group"]]["split"]=="fit"]
        center,basis=t.pca(rh[fit])
        np.savez_compressed(out/"pca.npz",center=center,basis=basis)
        report["pca_sha256"]=v.sha(out/"pca.npz")
        grouped=group_indices(requests)
        shifted=shift_groups(rows[128:])
        rng=np.random.default_rng(SEED)
        records={arm:{} for arm in ARMS}
        save("counterfactual")
        for row in rows[128:]:
            key=row["id"];other=shifted[key]
            requested=lookup[other]
            ids=tok.encode(render(tok,requested["user"])+CUE,add_special_tokens=False)
            ix=grouped[key];wx=grouped[other]
            if len(ix)!=len(wx):
                raise ValueError("group lengths")
            directions=rng.normal(size=(8,2048))
            def action(arm):
                def step(j,h):
                    if arm=="base" or j>=len(ix):
                        return None
                    if arm=="zero":
                        return h
                    target=rh[ix[j]]
                    if arm=="full":
                        return target
                    if arm=="pca":
                        return h+(target-h)@basis@basis.T
                    if arm=="wrong":
                        return rh[wx[j]]
                    if arm=="mean":
                        return center
                    if arm=="random":
                        u=directions[j]
                        return h+u*(np.linalg.norm(target-h)/np.linalg.norm(u))
                    raise ValueError("unknown arm")
                return step
            base,bz=generate(model,tok,ids,action("base"),eos)
            zero,zz=generate(model,tok,ids,action("zero"),eos)
            if base!=zero or len(bz)!=len(zz) or any(not torch.equal(p,q) for p,q in zip(bz,zz,strict=True)):
                raise RuntimeError("zero-dose parity")
            for arm in ARMS:
                result=base if arm=="base" else generate(model,tok,ids,action(arm),eos)[0]
                records[arm][key]=dict(**result,desired=row["value"],requested=requested["value"],
                                      correct=result["answer"]==row["value"],
                                      copied_recipient=result["answer"]==requested["value"])
            print("T3D_COUNTERFACTUAL",key,flush=True)
        v.write(out/"records.json",records)
        metrics={arm:{str(n):sum(recs[r["id"]]["correct"] for r in rows[128:]
                                 if n==0 or len(str(r["value"]))==n) for n in (0,1,2,3)}
                 for arm,recs in records.items()}
        def gates(arm):
            n=metrics[arm]["0"]
            g=dict(minimum=n>=23,net_gain=n-metrics["base"]["0"]>=8,
                   each_length=all(metrics[arm][str(k)]/sum(len(str(r["value"]))==k for r in rows[128:])>=.70
                                   for k in (1,2,3)))
            g.update({"over_"+control:n-metrics[control]["0"]>=4 for control in ("base","wrong","random","mean")})
            return g
        verdicts={arm:gates(arm) for arm in ("full","pca")}
        full,pca=(all(verdicts[arm].values()) for arm in ("full","pca"))
        status=("T3D_FULL_AND_PCA_SUPPORTED" if full and pca else "T3D_FULL_ONLY_SUPPORTED" if full
                else "T3D_MIXED" if pca else "T3D_LAST_TOKEN_NOT_SUPPORTED")
        t.verify(root,model,meta)
        check_inputs(a.prior)
        report.update(status=status,metrics=metrics,gates=verdicts,zero_parity=32,source_unchanged=True,
                      recipient_copy_hits={arm:sum(x["copied_recipient"] for x in recs.values()) for arm,recs in records.items()})
        save("complete")
        print("TINYLLAMA_T3D_RESULT",status,metrics,flush=True)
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
