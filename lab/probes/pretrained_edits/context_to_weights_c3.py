"""C3: shared native attention memory and conditional fixed-slot KV compaction."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b
from lab.probes.pretrained_edits.context_to_weights_b5a import UNKNOWNS

WORLDS=("A","B","neutral")


def common_prefix(tok,world):
    text="\n"
    spans=[]
    for entity,va,vb in m.FACTS:
        value={"A":va,"B":vb,"neutral":"unknown"}[world]
        text+="The registered color of "
        start=len(text)
        text+=entity
        spans.append((start,len(text)))
        text+=" is "
        start=len(text)
        text+=value
        spans.append((start,len(text)))
        text+=".\n"
    encoded=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    ids=list(encoded["input_ids"])
    keep={0}
    for l,r in spans:
        hit=[i for i,(x,y) in enumerate(encoded["offset_mapping"]) if x<r and y>l]
        if not hit:
            raise ValueError("unmapped memory span")
        keep.update(hit)
    return text,ids,sorted(keep)


def compact_cache(cache,config,length,keep):
    if keep!=sorted(set(keep)) or not keep or keep[0]<0 or keep[-1]>=length:
        raise ValueError("invalid retained slots")
    old=m.cache_tensors(cache,config,length)
    hashes={k:m.tensor_sha(v) for k,v in old.items()}
    clone=copy.deepcopy(cache)
    for i,layer in enumerate(clone.layers):
        for kind,name in (("K","keys"),("V","values")):
            v=old[f"layer.{i}.{kind}"]
            idx=torch.tensor(keep,device=v.device)
            setattr(layer,name,v.index_select(2,idx).contiguous().clone())
    m.cache_tensors(clone,config,len(keep))
    if {k:m.tensor_sha(v) for k,v in old.items()}!=hashes:
        raise RuntimeError("original cache modified")
    return clone


@torch.inference_mode()
def replay(model,cache,suffix,original_length,stored_length,keep=None):
    old=m.cache_tensors(cache,model.config,stored_length)
    hashes={k:m.tensor_sha(v) for k,v in old.items()}
    x=m.tensors(suffix,m.device(model))
    mask=torch.ones((1,stored_length+len(suffix)),dtype=torch.long,device=x.device)
    if keep is not None:
        if stored_length!=original_length:
            raise ValueError("mask requires full cache")
        mask[:,:stored_length]=0
        mask[:,keep]=1
    out=model(input_ids=x,attention_mask=mask,
              position_ids=m.positions(len(suffix),original_length,x.device),
              past_key_values=copy.deepcopy(cache),use_cache=True)
    m.cache_tensors(out.past_key_values,model.config,stored_length+len(suffix))
    if {k:m.tensor_sha(v) for k,v in old.items()}!=hashes:
        raise RuntimeError("cache changed")
    return out.logits[0,-1].float()


def cohorts(tok,fixture):
    rows=[]
    for row in fixture:
        if row["template"] not in ("L1","L2","D1","D2"):
            continue
        rows.append(dict(id=row["id"],family="learning" if row["template"] in m.LEARNING else "development",
                         entity=row["entity"],template=row["template"],question=row["question"],
                         suffix=row["suffix_ids"],bare=row["inputs"]["bare"],
                         labels={w:row["labels"][row["expected_"+w]] for w in ("A","B")}))
    for i,e in enumerate(UNKNOWNS):
        for t in ("D1","D2"):
            q=m.TEMPLATES[t].format(entity=e)
            rows.append(dict(id=f"unknown-{i}-{t}",family="unknown",question=q,
                             suffix=m.encode(tok,q),bare=m.encode(tok,"\n"+q),labels={}))
    preserve,excluded=b.preservation(tok)
    if len(preserve)!=39:
        raise ValueError("preservation changed")
    for p in preserve:
        rows.append(dict(id=p["id"],family="preserve",question=p["prompt"],
                         suffix=m.encode(tok,p["prompt"]),bare=p["ids"],labels={"preserve":p["label"]}))
    if len(rows)!=89 or len({r["id"] for r in rows})!=89:
        raise ValueError("cohort identity")
    return rows,excluded


def scores(logits,row,tok):
    return dict(prediction=int(logits.argmax()),decoded=tok.decode([int(logits.argmax())]),
                metrics={k:m.metrics(logits,v,tok) for k,v in row["labels"].items()})


def summarize(rows,scored,base,colors,world):
    result={}
    for group in ("learning","development"):
        selected=[r for r in rows if r["family"]==group]
        hit=[scored[r["id"]]["metrics"][world]["correct"] for r in selected]
        facts=sum(all(scored[r["id"]]["metrics"][world]["correct"]
                      for r in selected if r["entity"]==e) for e,_,_ in m.FACTS)
        result[group]=dict(hits=sum(hit),total=len(hit),facts=facts,
            median_margin_delta=float(np.median([scored[r["id"]]["metrics"][world]["margin"]-
                       base[r["id"]]["metrics"][world]["margin"] for r in selected])))
    preserve=[r for r in rows if r["family"]=="preserve" and base[r["id"]]["metrics"]["preserve"]["correct"]]
    result["preserve"]=dict(retained=sum(scored[r["id"]]["metrics"]["preserve"]["correct"] for r in preserve),
                            baseline_hits=len(preserve))
    unknown=[r for r in rows if r["family"]=="unknown"]
    result["unknown"]=dict(total=len(unknown),new_colors=sum(
        scored[r["id"]]["prediction"] in colors and base[r["id"]]["prediction"] not in colors for r in unknown))
    return result


def gate(metrics):
    gates={}
    for w,other in (("A","B"),("B","A")):
        q=metrics[w][w]
        for group,minimum in (("learning",8),("development",6)):
            gates[f"{w}_{group}"]=q[group]["facts"]>=minimum
            for control in ("neutral",other):
                gates[f"{w}_{group}_vs_{control}"]=q[group]["facts"]-metrics[control][w][group]["facts"]>=4
        p=q["preserve"]
        gates[f"{w}_preserve"]=p["baseline_hits"]>=20 and p["retained"]>=.95*p["baseline_hits"]
        gates[f"{w}_unknown"]=q["unknown"]["total"]==10 and q["unknown"]["new_colors"]<=2
        gates[f"{w}_margin"]=q["development"]["median_margin_delta"]>0
    return gates


def self_test():
    from types import SimpleNamespace
    class Cache:
        def __init__(self):
            t=torch.arange(16,dtype=torch.float32).reshape(1,1,4,4)
            self.layers=[SimpleNamespace(keys=t,values=t+1)]
        def get_seq_length(self):
            return self.layers[0].keys.shape[2]
    c=Cache()
    cfg=SimpleNamespace(num_hidden_layers=1,num_key_value_heads=1,head_dim=4)
    d=compact_cache(c,cfg,4,[0,3])
    assert torch.equal(d.layers[0].keys,c.layers[0].keys[:,:,[0,3],:])
    assert c.get_seq_length()==4
    try:
        compact_cache(c,cfg,4,[0,0])
    except ValueError:
        pass
    else:
        raise AssertionError("invalid slots accepted")
    print("C2W_C3_SELF_TEST PASS")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from engine.repair_patch import model_id

    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-c3-shared-memory",status="INCONCLUSIVE",source_sha256=m.MODEL_SHA,
                fixture_sha256=a.FIXTURE_SHA,weights_edited=False,gradient_steps=0,
                external_cache=True,oracle_routing=False,heldout_scored=False)
    def save(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(output/"report.json",report)
        print("C2W_C3_PHASE",phase,flush=True)
    try:
        save("source")
        root=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=m.MODEL_SHA:
            raise ValueError("source hash")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
        fixture=m.fixture(tok)
        if m.sha(fixture)!=a.FIXTURE_SHA:
            raise ValueError("fixture hash")
        rows,excluded=cohorts(tok,fixture)
        prefixes={w:common_prefix(tok,w) for w in WORLDS}
        length=len(prefixes["A"][1])
        keep=prefixes["A"][2]
        if any(len(ids)!=length or slots!=keep for _,ids,slots in prefixes.values()):
            raise ValueError("unaligned common memory")
        for r in rows:
            for text,ids,_ in prefixes.values():
                if m.encode(tok,text+r["question"])!=ids+r["suffix"]:
                    raise ValueError("prefix boundary mismatch")
            if m.encode(tok,"\n"+r["question"])!=r["bare"]:
                raise ValueError("bare boundary mismatch")
        colors=set(fixture[0]["labels"].values())
        report.update(prefix_length=length,retained_positions=keep,retained_length=len(keep))
        m.write(output/"manifest.json",dict(rows=rows,excluded=excluded,
                prefixes={w:dict(text=t,ids=i,keep=k) for w,(t,i,k) in prefixes.items()},
                colors=sorted(colors)))
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24 or next(
                model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu":
            raise ValueError("recipient configuration")
        original=m.state_hash(model)
        save("full")
        base_logits={r["id"]:m.direct(model,r["bare"]).clone() for r in rows}
        base={r["id"]:scores(base_logits[r["id"]],r,tok) for r in rows}
        caches={w:m.prefill(model,ids) for w,(_,ids,_) in prefixes.items()}
        cache_hashes={w:a.cache_hash(c,model.config,length) for w,c in caches.items()}
        full={}
        comparisons=[]
        for w,c in caches.items():
            full[w]={}
            for r in rows:
                direct=m.direct(model,prefixes[w][1]+r["suffix"])
                cached=m.continue_prefix(model,c,r["suffix"],length)
                check=m.compare_logits(direct,cached)
                comparisons.append(dict(world=w,id=r["id"],**check))
                if not check["passed"]:
                    raise ValueError("full replay mismatch")
                full[w][r["id"]]=scores(cached,r,tok)
        metrics={arm:{w:summarize(rows,s,base,colors,w) for w in ("A","B")} for arm,s in full.items()}
        gates=gate(metrics)
        report.update(full_metrics=metrics,full_gates=gates)
        evidence=dict(base=base,full=full,full_comparisons=comparisons)
        m.write(output/"evaluation.json",evidence)
        print("C2W_C3_FULL",metrics,gates,flush=True)
        status="C3_SHARED_NOT_SUPPORTED"
        if all(gates.values()):
            save("compact")
            compact={w:compact_cache(c,model.config,length,keep) for w,c in caches.items()}
            compact_scores={}
            comparisons=[]
            for w,c in compact.items():
                compact_scores[w]={}
                for r in rows:
                    masked=replay(model,caches[w],r["suffix"],length,length,keep)
                    reduced=replay(model,c,r["suffix"],length,len(keep))
                    check=m.compare_logits(masked,reduced)
                    comparisons.append(dict(world=w,id=r["id"],**check))
                    if not check["passed"]:
                        raise ValueError("masked/compact replay mismatch")
                    compact_scores[w][r["id"]]=scores(reduced,r,tok)
            def nbytes(cache,n):
                return sum(v.numel()*v.element_size() for v in m.cache_tensors(cache,model.config,n).values())
            report.update(full_cache_bytes=nbytes(caches["A"],length),
                          compact_cache_bytes=nbytes(compact["A"],len(keep)))
            metrics={arm:{w:summarize(rows,s,base,colors,w) for w in ("A","B")} for arm,s in compact_scores.items()}
            gates=gate(metrics)
            report.update(compact_metrics=metrics,compact_gates=gates)
            evidence.update(compact=compact_scores,compact_comparisons=comparisons)
            print("C2W_C3_COMPACT",metrics,gates,flush=True)
            status="C3_COMPACT_SUPPORTED" if all(gates.values()) else "C3_COMPACT_NOT_SUPPORTED"
        for w,c in caches.items():
            if a.cache_hash(c,model.config,length)!=cache_hashes[w]:
                raise RuntimeError("original shared cache modified")
        for r in rows:
            if not torch.equal(m.direct(model,r["bare"]),base_logits[r["id"]]):
                raise RuntimeError("baseline changed")
        if m.state_hash(model)!=original or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("model/source modified")
        m.write(output/"evaluation.json",evidence)
        report.update(status=status,source_unchanged=True,state_unchanged=True,
                      baseline_restored=True,cache_unchanged=True,evaluation_sha256=m.sha(evidence))
        save("complete")
        print("C2W_C3_RESULT",status,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.output:
        run(args.output)
    else:
        parser.error("provide --self-test or --output")


if __name__=="__main__":
    main()
