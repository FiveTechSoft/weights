"""T5D: closed-form supervised attention-output repair, not cross-family transfer."""
import argparse
import gc
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from engine.nullspace_write import (
    build_nullspace_projector_from_samples, write_nullspace, matched_norm_placebo,
)
from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp import verify_trace as v
from lab.probes.tinyllama_wsp.native_arithmetic import (
    inputs, prompt, generate, eos_ids, SOURCE, INSTRUCTION, CALIB,
    path, normed, measure, metrics,
)
from lab.probes.tinyllama_wsp.operation_interface import frozen, questions
from lab.probes.tinyllama_wsp.attention_routing import frozen_b, forward

SEED=20261207
LAYERS=tuple(range(14,22))
CAP=.05
ARMS=("base","native","wrong","placebo")
C_DIGESTS={
    "manifest.json":"7dd8d4067f62daedaea60b7f9d02b3abc24f8f90240baba2d057b329d4231980",
    "records.json":"039d5f8b87625ab06e213d9b129b4768e1fd99feb045400f0078a1634d6c6a14",
    "report.json":"8f75751da8967ccc56a6634add041460733fec29e7a5f91132caa97dcf870833",
}


def frozen_c(path):
    for name,digest in C_DIGESTS.items():
        if v.sha(path/name)!=digest:
            raise ValueError(f"T5C frozen digest {name}")
    report=v.read(path/"report.json")
    if report["status"]!="T5C_LATE_ATTENTION_SUPPORTED" or not all(report["gates"].values()):
        raise ValueError("T5C qualification")
    return v.read(path/"manifest.json")


def cohort(previous):
    excluded=set(t.DEMO_PAIRS)
    excluded.update(tuple(sorted(r["operands"])) for r in t.cohort()+previous)
    rng=np.random.default_rng(SEED)
    groups={}
    for name,op,n in (("fit","-",32),("test","-",64),("addition","+",32),("calibration","+",16)):
        rows=[]
        while len(rows)<n:
            a,b=sorted(map(int,rng.integers(10,100,size=2)),reverse=True)
            if a==b or (b,a) in excluded:
                continue
            excluded.add((b,a))
            q=questions(a,b,op)
            rows.append(dict(id=f"{name}-{len(rows):02d}",operands=[a,b],op=op,form="verbal",
                             answer=a-b if op=="-" else a+b,
                             user=INSTRUCTION+"\n"+q["original"],direct=INSTRUCTION+"\n"+q["direct"]))
        groups[name]=rows
    return groups


def wrong_indices(rows):
    result=[]
    for i,r in enumerate(rows):
        for j in range(1,len(rows)):
            other=(i+j)%len(rows)
            if rows[other]["answer"]!=r["answer"]:
                result.append(other)
                break
        else:
            raise ValueError("no distinct wrong answer")
    return result


@torch.inference_mode()
def capture(model,ids,layer):
    seen=[]
    def hook(_module,args,out):
        k=args[0][0].detach().clone()
        h=out[0,-1].detach().clone()
        if k.shape!=(len(ids),2048) or h.shape!=(2048,):
            raise ValueError("o_proj schema")
        if not torch.isfinite(k).all() or not torch.isfinite(h).all():
            raise ValueError("nonfinite o_proj capture")
        seen.append((k,h))
    handle=model.model.layers[layer].self_attn.o_proj.register_forward_hook(hook)
    try:
        x=torch.tensor([ids],dtype=torch.long)
        model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False)
    finally:
        handle.remove()
    if len(seen)!=1:
        raise ValueError("o_proj capture visit")
    return seen[0]


def paths(model,tok,rows,eos):
    original=[prompt(tok,r["user"]) for r in rows]
    direct=[prompt(tok,r["direct"]) for r in rows]
    wrong=wrong_indices(rows)
    records={}; samples=[]
    for i,r in enumerate(rows):
        rec=generate(model,tok,direct[i],eos)
        records[r["id"]]=dict(**rec,correct=rec["answer"]==r["answer"],wrong_source=rows[wrong[i]]["id"])
    if any(x["answer"] is None for x in records.values()) or sum(x["correct"] for x in records.values())<24:
        return records,samples
    for i,r in enumerate(rows):
        ids=records[r["id"]]["generated_ids"]
        for j,token in enumerate(ids):
            p=ids[:j]
            z,hs,_=forward(model,direct[i]+p)
            if int(z.argmax())!=token:
                raise ValueError("direct source replay")
            _,ws,_=forward(model,direct[wrong[i]]+p)
            if not original[i][-1]==direct[i][-1]==direct[wrong[i]][-1]:
                raise ValueError("shared cue")
            samples.append(dict(id=r["id"],position=j,ids=original[i]+p,direct=direct[i]+p,
                                native={l:hs[l] for l in LAYERS},wrong={l:ws[l] for l in LAYERS}))
    return records,samples


def calibration_ids(tok,rows):
    seq=[prompt(tok,r[key]) for r in rows for key in ("user","direct")]
    seq.extend(tok.encode(s,add_special_tokens=True) for s in CALIB)
    for n in range(200,216):
        ids,digits=path(tok,f"Copy this integer exactly: {n}.",n)
        seq.append(ids+digits)
    return seq


def solve_layer(model,layer,samples,calib,arm,original,match=None):
    k=[]; r=[]; protected=[]
    for sample in samples:
        key,h=capture(model,sample["ids"],layer)
        if sample["position"]==0:
            protected.append(key[:-1].double())
        norm=key[-1].double().norm()
        if float(norm)<=1e-12:
            raise ValueError("zero attention key")
        k.append(key[-1].double()/norm)
        r.append((sample[arm][layer]-h).double()/norm)
        direct_key,_=capture(model,sample["direct"],layer)
        protected.append(direct_key.double())
    for ids in calib:
        key,_=capture(model,ids,layer)
        protected.append(key.double())
    K=torch.stack(k,dim=1); R=torch.stack(r,dim=1)
    X=torch.cat(protected)
    del protected
    projector=build_nullspace_projector_from_samples(X,variance_keep=.95,max_preserve_frac=.10)
    del X
    raw=write_nullspace(original,K,R,projector,lam=.01)
    limit=CAP*float(original.double().norm())
    if match is None:
        d=normed(raw,limit)
    else:
        n=float(raw.double().norm())
        if not math.isfinite(n) or n<=1e-30:
            raise ValueError("wrong-source zero/nonfinite update")
        d=raw*(match/n)
    dn=float(d.double().norm())
    if not math.isfinite(dn) or dn<=0 or dn>limit*(1+1e-6):
        raise ValueError("delta cap")
    diag=dict(norm=dn,relative_norm=dn/float(original.double().norm()),
              protected_rank=int(projector.U_preserve.shape[1]),
              protected_fraction=float(projector.preserved_variance_frac),
              leakage=float((d.double()@projector.U_preserve).norm()/dn),
              fit_residual=float((d.double()@K-R).norm()/R.norm().clamp_min(1e-30)),
              slots=int(K.shape[1]))
    placebo=None
    if arm=="native":
        placebo=matched_norm_placebo(d,projector,seed=SEED+layer)
        pn=float(placebo.double().norm())
        diag["placebo_norm"]=pn
        diag["placebo_leakage"]=float((placebo.double()@projector.U_preserve).norm()/pn)
    return d,placebo,diag


def number_records(model,tok,rows,eos,key):
    result={}
    for row in rows:
        rec=generate(model,tok,prompt(tok,row[key]),eos)
        result[row["id"]]=dict(**rec,correct=rec["answer"]==row["answer"])
    return result


def evaluate(model,tok,groups,eos):
    result=measure(model,tok,groups["fit"],groups["test"],eos)
    result["direct"]=number_records(model,tok,groups["test"],eos,"direct")
    result["addition"]=number_records(model,tok,groups["addition"],eos,"user")
    result["addition_direct"]=number_records(model,tok,groups["addition"],eos,"direct")
    return result


def compare(results,groups):
    summary=metrics(results,groups["test"])
    base=results["base"]
    for arm,r in results.items():
        for key in ("direct","addition","addition_direct"):
            rows=r[key]; old=base[key]
            summary[arm][key]=sum(x["correct"] for x in rows.values())
            ids=[k for k,x in old.items() if x["correct"]]
            summary[arm][key+"_retention"]=[sum(rows[k]["correct"] for k in ids),len(ids)]
    return summary


def self_test():
    g=cohort([])
    assert [len(g[k]) for k in ("fit","test","addition","calibration")]==[32,64,32,16]
    assert len({tuple(r["operands"]) for rows in g.values() for r in rows})==144
    assert all(g["fit"][i]["answer"]!=g["fit"][j]["answer"] for i,j in enumerate(wrong_indices(g["fit"])))
    assert abs(float(normed(torch.ones(10),1.).norm())-1.)<1e-6
    print("T5D_SELF_TEST PASS")


@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t5d-native-attention-v1",status="INCONCLUSIVE",gradient_steps=0,
                cross_family_transfer=False,native_write_in_ram=False,checkpoint_written=False,
                checkpoint_promoted=False,layers=list(LAYERS))
    def save(phase):
        report["phase"]=phase
        v.write(out/"report.json",report)
        print("T5D_PHASE",phase,flush=True)
    try:
        def prior_inputs():
            ref,prior,_=inputs(a.prior)
            return ref,prior+frozen(a.t5a)["test"]+frozen_b(a.t5b)+frozen_c(a.t5c)
        ref,previous=prior_inputs()
        groups=cohort(previous)
        v.write(out/"manifest.json",groups)
        save("recipient")
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!=SOURCE or meta["state_sha256"]!=ref["recipient"]["state_sha256"] or meta["depth"]!=22:
            raise ValueError("recipient identity")
        report["recipient"]=meta
        eos=eos_ids(tok,model)
        save("fit_source")
        direct,samples=paths(model,tok,groups["fit"],eos)
        v.write(out/"source_records.json",direct)
        report["direct_fit_hits"]=sum(r["correct"] for r in direct.values())
        if not samples:
            t.verify(root,model,meta);prior_inputs()
            report.update(status="T5D_SOURCE_NOT_ADMITTED",source_unchanged=True)
            save("complete");return
        report["fit_slots"]=len(samples)
        report["sample_prefix_sha256"]=v.sha(out/"source_records.json")
        calib=calibration_ids(tok,groups["calibration"])
        weights={l:model.model.layers[l].self_attn.o_proj.weight for l in LAYERS}
        originals={l:w.detach().clone() for l,w in weights.items()}
        if any(w.shape!=(2048,2048) for w in weights.values()):
            raise ValueError("attention weight shape")
        def restore():
            for l,w in weights.items():
                w.copy_(originals[l])
        updates={arm:{} for arm in ("native","wrong","placebo")}
        diagnostics={arm:{} for arm in ("native","wrong")}
        results={}
        try:
            save("base")
            results["base"]=evaluate(model,tok,groups,eos)
            v.write(out/"records.json",results)
            for arm in ("native","wrong"):
                save("compile_"+arm)
                try:
                    for l in LAYERS:
                        match=None if arm=="native" else diagnostics["native"][str(l)]["norm"]
                        d,p,diag=solve_layer(model,l,samples,calib,arm,originals[l],match)
                        updates[arm][l]=d
                        if p is not None:
                            updates["placebo"][l]=p
                        diagnostics[arm][str(l)]=diag
                        weights[l].copy_(originals[l]+d)
                        report["native_write_in_ram"]=True
                        if not torch.isfinite(weights[l]).all():
                            raise ValueError("nonfinite weight")
                        v.write(out/"diagnostics.json",diagnostics)
                        print("T5D_LAYER",arm,l,diag,flush=True)
                    save("eval_"+arm)
                    results[arm]=evaluate(model,tok,groups,eos)
                    v.write(out/"records.json",results)
                finally:
                    restore()
                t.verify(root,model,meta)
            save("eval_placebo")
            try:
                for l in LAYERS:
                    weights[l].copy_(originals[l]+updates["placebo"][l])
                results["placebo"]=evaluate(model,tok,groups,eos)
                v.write(out/"records.json",results)
            finally:
                restore()
        finally:
            restore()
        t.verify(root,model,meta)
        s=compare(results,groups)
        c,b=s["native"],s["base"]
        def retained(key):
            n,total=c[key]
            return total>0 and n/total>=.98
        norms=all(abs(diagnostics["native"][str(l)]["norm"]-float(updates[arm][l].double().norm()))
                  <=1e-6*diagnostics["native"][str(l)]["norm"]
                  for l in LAYERS for arm in ("wrong","placebo"))
        caps=all(diagnostics[arm][str(l)]["relative_norm"]<=CAP*(1+1e-6)
                 and diagnostics[arm][str(l)]["leakage"]<=1e-6 for arm in ("native","wrong") for l in LAYERS)
        caps=caps and all(diagnostics["native"][str(l)]["placebo_leakage"]<=1e-6 for l in LAYERS)
        gates=dict(fit=c["fit"]>=24,direct_admission=b["direct"]>=48,
                   baseline_gap=b["direct"]-b["test"]>=16,heldout=c["test"]>=48,
                   arithmetic_preservation=retained("arithmetic_retention"),
                   direct_preservation=retained("direct_retention"),
                   addition_preservation=retained("addition_retention"),
                   addition_direct_preservation=retained("addition_direct_retention"),
                   copy_preservation=retained("copy_retention"),
                   copy_loss=c["copy"]>=b["copy"]-2,
                   direct_loss=c["direct"]>=b["direct"]-.02*64,
                   addition_loss=c["addition"]>=b["addition"]-.02*32,
                   addition_direct_loss=c["addition_direct"]>=b["addition_direct"]-.02*32,
                   general=c["general_parity"]>=98,ppl=c["ppl_ratio"]<=1.05,
                   cap_leakage=caps,matched_norms=norms,
                   parameter_count=sum(p.numel() for p in model.parameters())==meta["parameters"])
        gates.update({"over_"+arm:c["test"]-s[arm]["test"]>=10 for arm in ("base","wrong","placebo")})
        report.update(metrics=s,gates=gates)
        if all(gates.values()):
            from transformers import AutoModelForCausalLM,AutoTokenizer
            from safetensors.torch import save_file
            with tempfile.TemporaryDirectory(prefix="t5d-") as tmp:
                try:
                    for l in LAYERS:
                        weights[l].copy_(originals[l]+updates["native"][l])
                    candidate_hash=t.state(model)
                    model.save_pretrained(tmp,safe_serialization=True)
                    tok.save_pretrained(tmp)
                    report["checkpoint_written"]=True
                finally:
                    restore()
                t.verify(root,model,meta)
                del weights,model
                gc.collect()
                cold=AutoModelForCausalLM.from_pretrained(tmp,local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval()
                ctok=AutoTokenizer.from_pretrained(tmp,local_files_only=True,trust_remote_code=False)
                check=evaluate(cold,ctok,groups,eos_ids(ctok,cold))
                exact=all(check[k]==results["native"][k] for k in ("fit","test","direct","addition","addition_direct","copy","general"))
                ppl_parity=abs(check["ppl"]-results["native"]["ppl"])<=1e-6
                state_parity=t.state(cold)==candidate_hash
                count_parity=sum(p.numel() for p in cold.parameters())==meta["parameters"]
                report.update(cold_state_parity=state_parity,cold_generation_parity=exact,
                              cold_ppl_parity=ppl_parity,cold_parameter_count_parity=count_parity,
                              candidate_state_sha256=candidate_hash)
                if not all((exact,ppl_parity,state_parity,count_parity)):
                    raise ValueError("cold checkpoint parity")
                del cold
            save_file({f"model.layers.{l}.self_attn.o_proj.weight":updates["native"][l].contiguous()
                       for l in LAYERS},str(out/"delta.safetensors"))
            report["delta_sha256"]=v.sha(out/"delta.safetensors")
        prior_inputs()
        report.update(status="T5D_NATIVE_ATTENTION_SUPPORTED" if all(gates.values()) else "T5D_NATIVE_ATTENTION_NOT_SUPPORTED",
                      source_unchanged=True,records_sha256=v.sha(out/"records.json"),
                      diagnostics_sha256=v.sha(out/"diagnostics.json"))
        save("complete")
        print("TINYLLAMA_T5D_RESULT",report["status"],s,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for key in ("prior","t5a","t5b","t5c","out"):
        p.add_argument("--"+key,type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif all(getattr(a,k) is not None for k in ("prior","t5a","t5b","t5c","out")):
        run(a)
    else:
        p.error("provide paths or --self-test")
