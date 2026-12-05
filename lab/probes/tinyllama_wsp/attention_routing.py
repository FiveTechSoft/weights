"""T5C: same-model attention-path replay, not weight surgery."""
import argparse
from pathlib import Path
import re

import numpy as np
import torch

from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp import verify_trace as v
from lab.probes.tinyllama_wsp.native_arithmetic import (
    inputs, prompt, eos_ids, SOURCE, INSTRUCTION, answer, decode,
)
from lab.probes.tinyllama_wsp.operation_interface import frozen, questions, paired

SEED=20261206
ARMS=("base","direct","full","early","late","wrong","random")
DIGESTS={
    "manifest.json":"c96578d44ebedffe8981d0b6cc78e52e09a0120fb2340fa40252613258a09293",
    "records.json":"56d7ff96c8b4937e30abe9fe731d4c661d57dac12058d45f8bf605f931528d74",
    "report.json":"0fd7ea13940c4bf0e3470ea745f926162a42cf4777134a3d3bdc9794caebfc10",
}


def frozen_b(path):
    for name,digest in DIGESTS.items():
        if v.sha(path/name)!=digest:
            raise ValueError(f"T5B frozen digest {name}")
    if v.read(path/"report.json")["status"]!="T5B_WORDING_SENSITIVITY_SUPPORTED":
        raise ValueError("T5B qualification")
    return v.read(path/"manifest.json")


def cohort(excluded_rows):
    excluded=set(t.DEMO_PAIRS)
    excluded.update(tuple(sorted(r["operands"])) for r in t.cohort()+excluded_rows)
    rng=np.random.default_rng(SEED)
    result=[]
    while len(result)<32:
        a,b=sorted(map(int,rng.integers(10,100,size=2)),reverse=True)
        if a==b or (b,a) in excluded:
            continue
        excluded.add((b,a))
        q=questions(a,b,"-")
        result.append(dict(id=f"route-{len(result):02d}",operands=[a,b],answer=a-b,
                           original=INSTRUCTION+"\n"+q["original"],
                           direct=INSTRUCTION+"\n"+q["direct"]))
    return result


@torch.inference_mode()
def forward(model,ids,targets=None,random=False,rng=None):
    seen={}; norms={}; handles=[]
    def hook(i):
        def observe(_module,_args,out):
            if out.shape!=(1,len(ids),2048) or i in seen:
                raise ValueError("attention output interface")
            h=out[0,-1].detach().clone()
            if not torch.isfinite(h).all():
                raise ValueError("nonfinite attention output")
            seen[i]=h
            if targets is None or i not in targets:
                return None
            dst=targets[i]
            if dst.shape!=h.shape or not torch.isfinite(dst).all():
                raise ValueError("target shape/finite")
            norm=float((dst-h).double().norm())
            if random:
                u=torch.from_numpy(rng.normal(size=2048))
                dst=(h.double()+u*(norm/u.norm())).float()
            actual=float((dst-h).double().norm())
            if abs(actual-norm)>1e-5*max(1.,norm):
                raise ValueError("intervention norm")
            norms[i]=actual
            w=out.clone()
            w[0,-1].copy_(dst)
            return w
        return observe
    try:
        for i,layer in enumerate(model.model.layers):
            handles.append(layer.self_attn.o_proj.register_forward_hook(hook(i)))
        x=torch.tensor([ids],dtype=torch.long)
        z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    finally:
        for h in handles:
            h.remove()
    if set(seen)!=set(range(22)) or not torch.isfinite(z).all():
        raise ValueError("invalid forward")
    return z.clone(),seen,norms


def generate(model,tok,base_ids,direct_ids,wrong_ids,arm,eos,rng):
    gen=[]; raw=""; stop="cap"; steps=[]
    max_parity=0.
    for j in range(8):
        base=base_ids+gen; direct=direct_ids+gen; wrong=wrong_ids+gen
        if not base[-1]==direct[-1]==wrong[-1]:
            raise ValueError("shared last token")
        norms={}; source=None; parity=None
        if arm in ("base","direct"):
            z,_,_=forward(model,base if arm=="base" else direct)
        else:
            dz,dh,_=forward(model,wrong if arm=="wrong" else direct)
            selected=range(22) if arm=="full" else range(14) if arm=="early" else range(14,22)
            targets={i:dh[i] for i in selected}
            source="wrong" if arm=="wrong" else "direct"
            z,_,norms=forward(model,base,targets,random=arm=="random",rng=rng)
            if arm=="full":
                bz,bh,_=forward(model,base)
                sz,_,_=forward(model,base,bh)
                if not torch.equal(bz,sz):
                    raise RuntimeError("self replay parity")
                parity=float((z-dz).abs().max())
                max_parity=max(max_parity,parity)
                if parity>1e-4 or int(z.argmax())!=int(dz.argmax()):
                    raise RuntimeError(f"full attention replay parity: {parity}")
        vals=torch.topk(z,2).values
        n=int(z.argmax())
        steps.append(dict(position=j,prediction=n,norms={str(k):x for k,x in norms.items()},
                          source=source,parity=parity,margin=float(vals[0]-vals[1])))
        gen.append(n)
        if n in eos:
            stop="eog"
            break
        raw=decode(tok,gen)
        if re.search(r"[0-9][^0-9]",raw):
            stop="delimiter"
            break
    return dict(generated_ids=gen,text=raw,stop=stop,answer=answer(raw,stop),steps=steps,
                max_replay_error=max_parity)


def self_test():
    r=cohort([])
    assert len(r)==32 and len({tuple(x["operands"]) for x in r})==32
    assert all(x["answer"]==x["operands"][0]-x["operands"][1] for x in r)
    assert answer("123.","delimiter")==123
    assert answer("123","cap") is None
    print("T5C_SELF_TEST PASS")


@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t5c-attention-routing-v1",status="INCONCLUSIVE",
                weights_written=False,gradient_steps=0,cross_family_transfer=False)
    try:
        ref,prior,_=inputs(a.prior)
        old=frozen(a.t5a)
        previous=frozen_b(a.t5b)
        rows=cohort(prior+old["test"]+previous)
        v.write(out/"manifest.json",rows)
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!=SOURCE or meta["state_sha256"]!=ref["recipient"]["state_sha256"] or meta["depth"]!=22:
            raise ValueError("recipient source/state")
        report["recipient"]=meta
        eos=eos_ids(tok,model)
        prompts=[{k:prompt(tok,r[k]) for k in ("original","direct")} for r in rows]
        rng=np.random.default_rng(SEED)
        records={arm:{} for arm in ARMS}
        for i,row in enumerate(rows):
            key=row["id"]
            wrong_i=(i+1)%len(rows)
            while rows[wrong_i]["answer"]==row["answer"]:
                wrong_i=(wrong_i+1)%len(rows)
                if wrong_i==i:
                    raise ValueError("no distinct wrong answer")
            for arm in ARMS:
                rec=generate(model,tok,prompts[i]["original"],prompts[i]["direct"],
                             prompts[wrong_i]["direct"],arm,eos,rng)
                records[arm][key]=dict(**rec,correct=rec["answer"]==row["answer"],
                                      wrong_source=rows[wrong_i]["id"] if arm=="wrong" else None)
            for k in ("generated_ids","text","stop","answer"):
                if records["full"][key][k]!=records["direct"][key][k]:
                    raise RuntimeError("complete full-path replay")
            print("T5C_PAIR",key,flush=True)
        v.write(out/"records.json",records)
        counts={arm:sum(x["correct"] for x in rs.values()) for arm,rs in records.items()}
        b=counts["base"]; d=counts["direct"]; l=counts["late"]
        gates=dict(direct_min=d>=24,direct_gain=d-b>=8,late_min=l>=24,
                   late_gain=l-b>=8,late_over_wrong=l-counts["wrong"]>=8,
                   late_over_random=l-counts["random"]>=8)
        pair_stats={arm:paired([records[arm][r["id"]]["correct"] for r in rows],
                              [records["base"][r["id"]]["correct"] for r in rows])
                    for arm in ARMS if arm!="base"}
        t.verify(root,model,meta)
        inputs(a.prior); frozen(a.t5a); frozen_b(a.t5b)
        report.update(status="T5C_LATE_ATTENTION_SUPPORTED" if all(gates.values()) else "T5C_LATE_ATTENTION_NOT_SUPPORTED",
                      counts=counts,gates=gates,paired=pair_stats,full_replay=32,
                      full_replay_max_logit_error=max(r["max_replay_error"] for r in records["full"].values()),
                      source_unchanged=True,records_sha256=v.sha(out/"records.json"),
                      manifest_sha256=v.sha(out/"manifest.json"))
        v.write(out/"report.json",report)
        print("TINYLLAMA_T5C_RESULT",report["status"],counts,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        v.write(out/"report.json",report)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for key in ("prior","t5a","t5b","out"):
        p.add_argument("--"+key,type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif all(getattr(a,k) is not None for k in ("prior","t5a","t5b","out")):
        run(a)
    else:
        p.error("provide paths or --self-test")
