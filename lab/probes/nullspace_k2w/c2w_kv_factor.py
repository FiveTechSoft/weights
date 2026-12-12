"""Exact prefix K/V oracle factorization, no weight changes or fitting."""
import argparse
from pathlib import Path

import torch

from engine.repair_patch import model_id
from lab.probes.nullspace_k2w import c2w_multislot as m
from lab.probes.nullspace_k2w import c2w_prefix_factor as f

LAYERS=tuple(range(m.LAYER+1,24))
PROJECTIONS=("k","v")


def aligned(row):
    prefixes={w:ids[:-len(row["ids"])] for w,ids in row["teachers"].items()}
    p=len(prefixes["A"])
    if p<1 or any(len(v)!=p for v in prefixes.values()):
        raise ValueError("prefix length mismatch")
    if any(ids[p:]!=row["ids"] for ids in row["teachers"].values()):
        raise ValueError("suffix alignment mismatch")
    diff=[i for i in range(p) if len({v[i] for v in prefixes.values()})!=1]
    if len(diff)!=1 or len({v[diff[0]] for v in prefixes.values()})!=3:
        raise ValueError("expected exactly one distinct answer-token slot")
    return p,diff[0]


def replacement(out,donor,prefix,slot=None):
    if (out.ndim!=3 or out.shape[0]!=1 or out.shape[1]<=prefix
            or donor.shape!=out[0,:prefix].shape or donor.dtype!=out.dtype):
        raise ValueError("projection shape/dtype mismatch")
    v=out.clone()
    if slot is None:
        v[0,:prefix]=donor
    else:
        if not 0<=slot<prefix:
            raise ValueError("invalid answer slot")
        v[0,slot]=donor[slot]
    return v


@torch.no_grad()
def replay(model,ids,prefix,bare,*,donor=None,kinds=PROJECTIONS,slot=None):
    expected={(l,k) for l in LAYERS for k in PROJECTIONS}
    seen={}
    handles=[]
    if donor is not None and set(donor)!=expected:
        raise ValueError("incomplete donor projection set")
    def hook(key):
        def apply(_module,_args,out):
            if key in seen or out.ndim!=3 or out.shape[0]!=1 or out.shape[1]!=len(ids):
                raise ValueError("unexpected projection visit/shape")
            seen[key]=out[0,:prefix].detach().clone()
            if not torch.isfinite(seen[key]).all():
                raise ValueError("nonfinite projection")
            if donor is not None and key[1] in kinds:
                v=replacement(out,donor[key],prefix,slot)
                actual=v[0,:prefix] if slot is None else v[0,slot]
                target=donor[key] if slot is None else donor[key][slot]
                if not torch.equal(actual,target) or not torch.equal(v[0,prefix:],out[0,prefix:]):
                    raise RuntimeError("projection substitution mismatch")
                return v
        return apply
    try:
        for l,k in sorted(expected):
            mod=getattr(model.model.layers[l].self_attn,k+"_proj")
            handles.append(mod.register_forward_hook(hook((l,k))))
        z,_=f.forward(model,ids,suffix=bare,prefix=prefix)
    finally:
        for h in handles:
            h.remove()
    if set(seen)!=expected:
        raise RuntimeError("missing projection visit")
    return z,seen


def self_test():
    r=dict(ids=[7,8],teachers={"A":[1,2,7,8],"B":[1,3,7,8],"neutral":[1,4,7,8]})
    assert aligned(r)==(2,1)
    x=torch.arange(12,dtype=torch.float32).reshape(1,4,3)
    d=torch.ones(2,3)
    y=replacement(x,d,2)
    assert torch.equal(y[0,:2],d) and torch.equal(y[0,2:],x[0,2:])
    y=replacement(x,d,2,1)
    assert torch.equal(y[0,1],d[1]) and torch.equal(y[0,0],x[0,0])
    assert torch.equal(x,torch.arange(12,dtype=torch.float32).reshape(1,4,3))
    print("C2W_KV_FACTOR_SELF_TEST PASS")


@torch.no_grad()
def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(m.SEED)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="c2w-kv-factor-v1",status="INCONCLUSIVE",source_sha256=m.SOURCE,
                revision=m.REVISION,layers=list(LAYERS),gradient_steps=0,weights_written=False,
                sealed_confirmation=False,oracle_prefix=True)
    def save(phase):
        report["phase"]=phase
        m.write(output/"report.json",report)
    try:
        save("source")
        root=Path(snapshot_download(m.MODEL,revision=m.REVISION,
                    allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=m.SOURCE:
            raise ValueError("source fingerprint")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
        rows,_=m.fixture(tok)
        layout={r["id"]:aligned(r) for r in rows}
        m.write(output/"manifest.json",rows)
        m.write(output/"layout.json",layout)
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                     trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24:
            raise ValueError("recipient configuration")
        model.requires_grad_(False)
        state=m.digest(model)
        arms,checks={},{}
        save("replay")
        for r in rows:
            rid=r["id"]
            prefix,slot=layout[rid]
            base,hb=f.forward(model,r["ids"],offset=prefix)
            ids=r["teachers"]
            references,caches={},{}
            for w in m.WORLDS:
                references[w],caches[w]=replay(model,ids[w],prefix,hb)
            neutral=references["neutral"]
            neutral_copy,_=replay(model,ids["neutral"],prefix,hb,donor=caches["neutral"])
            for w,other in (("A","B"),("B","A")):
                outputs=dict(base=base,neutral=neutral,teacher_bare_full=references[w])
                for name,donor,kinds,one in (
                    ("key_only",w,("k",),None),("value_only",w,("v",),None),
                    ("full_kv",w,PROJECTIONS,None),("wrong_kv",other,PROJECTIONS,None),
                    ("answer_kv",w,PROJECTIONS,slot)):
                    outputs[name],_=replay(model,ids["neutral"],prefix,hb,
                                              donor=caches[donor],kinds=kinds,slot=one)
                checks.setdefault(w,{})[rid]=dict(neutral=f.parity(neutral,neutral_copy),
                    full=f.parity(references[w],outputs["full_kv"]))
                for name,z in outputs.items():
                    arms.setdefault(w,{}).setdefault(name,{})[rid]=m.score(z,r["labels"][w])
        metrics={w:m.summarize(rows,s) for w,s in arms.items()}
        gates,answer_gates={},{}
        for w,q in metrics.items():
            n=q["full_kv"]["unseen"]["hits"]
            gates[w+"_full"]=n>=12
            gates[w+"_neutral"]=n-q["neutral"]["unseen"]["hits"]>=10
            gates[w+"_wrong"]=n-q["wrong_kv"]["unseen"]["hits"]>=10
            gates[w+"_margin"]=q["full_kv"]["unseen"]["median_margin_delta"]>0
            a=q["answer_kv"]["unseen"]["hits"]
            answer_gates[w+"_answer"]=a>=12
            answer_gates[w+"_neutral"]=a-q["neutral"]["unseen"]["hits"]>=10
            answer_gates[w+"_wrong"]=a-q["wrong_kv"]["unseen"]["hits"]>=10
        parity_ok=all(v["passed"] for d in checks.values() for r in d.values() for v in r.values())
        if m.digest(model)!=state or model_id(root)!=m.SOURCE:
            raise RuntimeError("source or state changed")
        m.write(output/"oracle.json",arms)
        m.write(output/"parity.json",checks)
        status=("KV_FULL_SUPPORTED" if all(gates.values()) else "KV_FULL_NOT_SUPPORTED") if parity_ok else "INCONCLUSIVE"
        report.update(status=status,metrics=metrics,gates=gates,answer_gates=answer_gates,
            parity_pass=parity_ok,parity_rows=sum(len(v)*2 for v in checks.values()),
            parity_max_abs=max(v["max_abs"] for d in checks.values() for r in d.values() for v in r.values()),
            source_unchanged=True,state_unchanged=True,model_state_sha256=state)
        save("complete")
        print("C2W_KV_FACTOR_RESULT",status,metrics,gates,answer_gates,report["parity_max_abs"],flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.output:
        run(a.output)
    else:
        p.error("provide --self-test or --output")
