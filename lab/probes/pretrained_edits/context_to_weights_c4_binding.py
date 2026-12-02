"""C4 binding diagnostic: masked common cache vs position-matched isolated prefill."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_c3 as c3

ARMS=("base","full","correct_mask","wrong_mask","neutral_mask","isolated","single")


def line_slots(text,offsets):
    spans=[]
    start=0
    for line in text.splitlines(keepends=True):
        content=line.rstrip("\r\n")
        if content:
            spans.append((start,start+len(content)))
        start+=len(line)
    groups=[]
    for l,r in spans:
        hit=[i for i,(x,y) in enumerate(offsets) if i!=0 and x<r and y>l]
        if not hit:
            raise ValueError("unmapped line")
        groups.append([0,*hit])
    flat=[i for g in groups for i in g[1:]]
    if len(flat)!=len(set(flat)):
        raise ValueError("overlapping line slots")
    return groups


@torch.inference_mode()
def isolated_cache(model,ids,slots):
    if slots!=sorted(set(slots)) or not slots or slots[0]!=0 or slots[-1]>=len(ids):
        raise ValueError("invalid isolated positions")
    dev=m.device(model)
    x=m.tensors([ids[i] for i in slots],dev)
    pos=m.tensors(slots,dev)
    cache=model(input_ids=x,attention_mask=torch.ones_like(x),position_ids=pos,
                use_cache=True).past_key_values
    m.cache_tensors(cache,model.config,len(slots))
    return cache


def summarize(rows,scored,full):
    out={}
    for group,templates in (("learning",("L1","L2")),("development",("D1","D2"))):
        rs=[r for r in rows if r["template"] in templates]
        if len(rs)!=20:
            raise ValueError("invalid cohort")
        out[group]=dict(hits=sum(scored[r["id"]]["correct"] for r in rs),
                        total=len(rs),
                        facts=sum(all(scored[r["id"]]["correct"] for r in rs if r["entity"]==e)
                                  for e,_,_ in m.FACTS),
                        margin_delta=float(np.median([scored[r["id"]]["margin"]-
                                                      full[r["id"]]["margin"] for r in rs])))
    return out


def gate(metrics,arm):
    result={}
    for w in ("A","B"):
        for group,minimum in (("learning",8),("development",6)):
            q=metrics[w][arm][group]
            result[f"{w}_{group}"]=q["facts"]>=minimum
            for control in ("wrong_mask","neutral_mask"):
                result[f"{w}_{group}_{control}"]=q["facts"]-metrics[w][control][group]["facts"]>=4
        result[f"{w}_margin"]=metrics[w][arm]["development"]["margin_delta"]>0
    return result


def self_test():
    assert line_slots("\na\nb\n",[(0,1),(1,2),(2,3),(3,4),(4,5)])==[[0,1],[0,3]]
    try:
        line_slots("\na\nb\n",[(0,1),(1,4)])
    except ValueError:
        pass
    else:
        raise AssertionError("overlap accepted")
    print("C2W_C4_BINDING_SELF_TEST PASS")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from engine.repair_patch import model_id

    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-c4-binding-v1",status="INCONCLUSIVE",source_sha256=m.MODEL_SHA,
                fixture_sha256=a.FIXTURE_SHA,weights_edited=False,oracle_routing=True,
                external_cache=True,heldout_scored=False,gradient_steps=0)
    def save(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(output/"report.json",report)
        print("C2W_C4_BINDING_PHASE",phase,flush=True)
    try:
        save("source")
        root=Path(snapshot_download(m.MODEL,revision=m.REVISION,
                      allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=m.MODEL_SHA:
            raise ValueError("source hash")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
        fixture=m.fixture(tok)
        if m.sha(fixture)!=a.FIXTURE_SHA:
            raise ValueError("fixture hash")
        rows=[r for r in fixture if r["template"] in ("L1","L2","D1","D2")]
        order=[e for e,_,_ in m.FACTS]
        prefixes={}
        layouts={}
        for w in ("A","B","neutral"):
            text,ids,_=c3.common_prefix(tok,w)
            encoded=tok(text,add_special_tokens=False,return_offsets_mapping=True)
            if list(encoded["input_ids"])!=ids:
                raise ValueError("token identity")
            slots=line_slots(text,encoded["offset_mapping"])
            if len(slots)!=10:
                raise ValueError("line count")
            layouts[w]=slots
            prefixes[w]=(text,ids)
        length=len(prefixes["A"][1])
        if any(len(ids)!=length or layouts[w]!=layouts["A"] for w,(_,ids) in prefixes.items()):
            raise ValueError("unaligned line layouts")
        for r in rows:
            for text,ids in prefixes.values():
                if m.encode(tok,text+r["question"])!=ids+r["suffix_ids"]:
                    raise ValueError("prefix boundary mismatch")
        m.write(output/"manifest.json",dict(prefixes={w:dict(text=t,ids=i,slots=layouts[w])
                for w,(t,i) in prefixes.items()},rows=[r["id"] for r in rows]))
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if (model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24
                or next(model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu"):
            raise ValueError("model configuration")
        original=m.state_hash(model)
        save("cache")
        caches={w:m.prefill(model,ids) for w,(_,ids) in prefixes.items()}
        hashes={w:a.cache_hash(c,model.config,length) for w,c in caches.items()}
        isolated={w:[isolated_cache(model,prefixes[w][1],slots) for slots in layouts[w]]
                  for w in ("A","B")}
        baseline={r["id"]:m.direct(model,r["inputs"]["bare"]).clone() for r in rows}
        scores={}
        metrics={}
        save("oracle")
        for w in ("A","B"):
            scored={arm:{} for arm in ARMS}
            for r in rows:
                rid=r["id"]
                suffix=r["suffix_ids"]
                i=order.index(r["entity"])
                expected=r["expected_"+w]
                col=1 if w=="A" else 2
                j=next(k for k in ((i+d)%10 for d in range(1,10)) if m.FACTS[k][col]!=expected)
                correct=layouts[w][i]
                wrong=layouts[w][j]
                logits={
                    "base":baseline[rid],
                    "full":m.continue_prefix(model,caches[w],suffix,length),
                    "correct_mask":c3.replay(model,caches[w],suffix,length,length,correct),
                    "wrong_mask":c3.replay(model,caches[w],suffix,length,length,wrong),
                    "neutral_mask":c3.replay(model,caches["neutral"],suffix,length,length,correct),
                    "isolated":c3.replay(model,isolated[w][i],suffix,length,len(correct)),
                    "single":m.direct(model,r["inputs"][w]),
                }
                for arm,v in logits.items():
                    scored[arm][rid]=dict(**m.metrics(v,r["labels"][expected],tok),
                                          label=r["labels"][expected],wrong_entity=order[j])
            metrics[w]={arm:summarize(rows,s,scored["full"]) for arm,s in scored.items()}
            scores[w]=scored
            print("C2W_C4_BINDING_METRICS",w,metrics[w],flush=True)
        for w,c in caches.items():
            if a.cache_hash(c,model.config,length)!=hashes[w]:
                raise RuntimeError("shared cache changed")
        for r in rows:
            if not torch.equal(m.direct(model,r["inputs"]["bare"]),baseline[r["id"]]):
                raise RuntimeError("baseline changed")
        if m.state_hash(model)!=original or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("source/state changed")
        masked,iso=gate(metrics,"correct_mask"),gate(metrics,"isolated")
        status=("C4_SELECTION_LIMITED_SUPPORTED" if all(masked.values()) else
                "C4_CACHE_INTERFERENCE_SUPPORTED" if all(iso.values()) else "C4_BINDING_UNRESOLVED")
        m.write(output/"evaluation.json",scores)
        report.update(status=status,metrics=metrics,mask_gates=masked,isolated_gates=iso,
                      state_sha256=original,source_unchanged=True,state_unchanged=True,
                      baseline_restored=True,cache_unchanged=True,evaluation_sha256=m.sha(scores))
        save("complete")
        print("C2W_C4_BINDING_RESULT",status,masked,iso,flush=True)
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
