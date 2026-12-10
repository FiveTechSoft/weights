"""C5: activation-only subject and relation routing; external diagnostic, no writes."""
import argparse
from pathlib import Path
import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b
from lab.probes.pretrained_edits import context_to_weights_b2 as b2
from lab.probes.pretrained_edits import context_to_weights_b5a as b5
from lab.probes.pretrained_edits import context_to_weights_c3 as c3
from lab.probes.pretrained_edits import context_to_weights_c4_binding as c4

LAYER=16
MARGIN=.02


def unit(x):
    x=np.asarray(x,dtype=np.float64)
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(norm<=0):
        raise ValueError("invalid activation norm")
    return x/norm


def subject_scores(x,prototypes):
    return (unit(x)@prototypes.T).max(axis=0)


def fit_subject(keys,indices,labels):
    y=np.asarray(labels)
    prototypes=unit(np.stack([unit(np.stack([x[i] for x,i,j in
                  zip(keys,indices,labels) if j==k])).mean(0) for k in range(10)]))
    scores=np.stack([subject_scores(x,prototypes) for x in keys])
    lo=np.array([scores[y==k,k].min() for k in range(10)])
    hi=np.array([scores[y!=k,k].max() for k in range(10)])
    return prototypes,(lo+hi)/2,lo-hi


def fit_relation(positive,negative):
    x=unit(np.stack([*positive,*negative]))
    y=np.r_[np.ones(len(positive)),-np.ones(len(negative))]
    weights=np.r_[np.full(len(positive),.5/len(positive)),
                  np.full(len(negative),.5/len(negative))]
    mean=weights@x
    target=weights@y
    root=np.sqrt(weights)
    z=(x-mean)*root[:,None]
    v=z.T@np.linalg.solve(z@z.T+.01*np.eye(len(z)),root*(y-target))
    return v,float(target-mean@v)


def route(keys,prototypes,thresholds,v,bias):
    scores=subject_scores(keys,prototypes)
    order=np.argsort(-scores,kind="stable")
    i,j=map(int,order[:2])
    relation=float(unit(keys[-1])@v+bias)
    selected=i if scores[i]>=thresholds[i] and scores[i]-scores[j]>=MARGIN and relation>0 else None
    return dict(selected=selected,top=i,scores=scores.tolist(),
                margin=float(scores[i]-scores[j]),relation=relation)


def self_test():
    p=np.eye(10)
    keys=[np.stack([p[i],p[i]]) for i in range(10) for _ in range(2)]
    labels=[i for i in range(10) for _ in range(2)]
    proto,t,gap=fit_subject(keys,[0]*20,labels)
    assert np.all(gap>0)
    v,bias=fit_relation([p[0],p[0]],[p[1],p[1]])
    assert route(keys[0],proto,t,v,bias)["selected"]==0
    assert route(keys[2],proto,t,v,bias)["selected"] is None
    assert route(np.stack([p[0],p[1],p[0]]),proto,t,v,bias)["selected"] is None
    print("C2W_C5_SELF_TEST PASS")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from engine.repair_patch import model_id
    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="c2w-c5-address-v1",status="INCONCLUSIVE",external_router=True,
                external_cache=True,oracle_routing=False,weights_edited=False,
                gradient_steps=0,heldout_scored=False,source_sha256=m.MODEL_SHA,
                fixture_sha256=a.FIXTURE_SHA)
    def save(phase):
        report["phase"]=phase
        m.write(output/"report.json",report)
        print("C2W_C5_PHASE",phase,flush=True)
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
        rows,excluded=c3.cohorts(tok,fixture)
        entities=[e for e,_,_ in m.FACTS]
        for i,e in enumerate(entities):
            for j,t in enumerate(b5.NEGATIVE):
                q=t.format(entity=e)
                rows.append(dict(id=f"relation-{i}-{j}",family="other_relation",entity=e,
                                 question=q,suffix=m.encode(tok,q),bare=m.encode(tok,"\n"+q),labels={}))
        if len(rows)!=109:
            raise ValueError("cohort count")
        prefixes={}
        layouts={}
        for w in ("A","B","neutral"):
            text,ids,_=c3.common_prefix(tok,w)
            enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
            if list(enc["input_ids"])!=ids:
                raise ValueError("token identity")
            prefixes[w]=(text,ids)
            layouts[w]=c4.line_slots(text,enc["offset_mapping"])
        length=len(prefixes["A"][1])
        if any(len(ids)!=length or layouts[w]!=layouts["A"] for w,(_,ids) in prefixes.items()):
            raise ValueError("layout mismatch")
        for r in rows:
            for text,ids in prefixes.values():
                if m.encode(tok,text+r["question"])!=ids+r["suffix"]:
                    raise ValueError("prefix boundary mismatch")
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if (model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24
                or next(model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu"):
            raise ValueError("model configuration")
        original=m.state_hash(model)
        save("capture")
        keys,base_logits={},{}
        for r in rows:
            logits,k,_=b2.capture(model,r["bare"],LAYER)
            keys[r["id"]]=k.double().numpy()
            base_logits[r["id"]]=logits.clone()
        learn=[r for r in fixture if r["template"] in m.LEARNING]
        train=[keys[r["id"]] for r in learn]
        proto,thresholds,gaps=fit_subject(train,[b2.entity_index(tok,r) for r in learn],
                                         [entities.index(r["entity"]) for r in learn])
        negative=[]
        for q in [t.format(entity=e) for e in entities for t in b5.CALIBRATION]+list(b.BACKGROUND):
            _,k,_=b2.capture(model,m.encode(tok,"\n"+q),LAYER)
            negative.append(k[-1].double().numpy())
        v,bias=fit_relation([x[-1] for x in train],negative)
        routing={r["id"]:route(keys[r["id"]],proto,thresholds,v,bias) for r in rows}
        route_counts={}
        for family in ("learning","development","unknown","preserve","other_relation"):
            selected=[r for r in rows if r["family"]==family]
            route_counts[family]=dict(total=len(selected),
                routed=sum(routing[r["id"]]["selected"] is not None for r in selected),
                correct=sum(routing[r["id"]]["selected"]==entities.index(r["entity"])
                            for r in selected) if family in ("learning","development") else None)
        report.update(route_counts=route_counts,subject_thresholds=thresholds.tolist(),
                      subject_training_gaps=gaps.tolist(),coefficient_sha256=m.sha(
                          dict(prototypes=proto.tolist(),relation=v.tolist(),bias=bias)))
        print("C2W_C5_ROUTES",route_counts,flush=True)
        save("retrieve")
        caches={w:m.prefill(model,ids) for w,(_,ids) in prefixes.items()}
        hashes={w:a.cache_hash(c,model.config,length) for w,c in caches.items()}
        base={r["id"]:c3.scores(base_logits[r["id"]],r,tok) for r in rows}
        colors=set(fixture[0]["labels"].values())
        metrics={}
        evidence={}
        gates={}
        for w,col in (("A",1),("B",2)):
            scores={arm:{} for arm in ("routed","wrong","neutral")}
            for r in rows:
                rid=r["id"]
                i=routing[rid]["selected"]
                for arm in scores:
                    if i is None:
                        logits=base_logits[rid]
                    else:
                        j=next(k for k in ((i+d)%10 for d in range(1,10))
                               if m.FACTS[k][col]!=m.FACTS[i][col]) if arm=="wrong" else i
                        world="neutral" if arm=="neutral" else w
                        logits=c3.replay(model,caches[world],r["suffix"],length,length,layouts[world][j])
                    scores[arm][rid]=c3.scores(logits,r,tok)
            evidence[w]=scores
            metrics[w]={arm:c3.summarize(rows,s,base,colors,w) for arm,s in scores.items()}
            q=metrics[w]["routed"]
            for group,minimum in (("learning",8),("development",6)):
                gates[f"{w}_{group}"]=q[group]["facts"]>=minimum
                for control in ("wrong","neutral"):
                    gates[f"{w}_{group}_vs_{control}"]=q[group]["facts"]-metrics[w][control][group]["facts"]>=4
            gates[f"{w}_margin"]=q["development"]["median_margin_delta"]>0
            p=q["preserve"]
            gates[f"{w}_preserve"]=p["baseline_hits"]>=20 and p["retained"]>=.95*p["baseline_hits"]
        for family in ("learning","development"):
            gates[f"route_{family}"]=route_counts[family]["correct"]>=18
        for family in ("unknown","other_relation","preserve"):
            gates[f"route_{family}"]=route_counts[family]["routed"]<=1
        for w,c in caches.items():
            if a.cache_hash(c,model.config,length)!=hashes[w]:
                raise RuntimeError("cache changed")
        for r in rows:
            if not torch.equal(m.direct(model,r["bare"]),base_logits[r["id"]]):
                raise RuntimeError("baseline changed")
        if m.state_hash(model)!=original or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("source/state changed")
        items=dict(routing=routing,base=base,worlds=evidence,excluded=excluded)
        m.write(output/"evaluation.json",items)
        status="C5_ADDRESS_SUPPORTED" if all(gates.values()) else "C5_ADDRESS_NOT_SUPPORTED"
        report.update(status=status,metrics=metrics,gates=gates,state_unchanged=True,
                      source_unchanged=True,cache_unchanged=True,baseline_restored=True,
                      state_sha256=original,evaluation_sha256=m.sha(items))
        save("complete")
        print("C2W_C5_METRICS",metrics,flush=True)
        print("C2W_C5_RESULT",status,gates,flush=True)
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
