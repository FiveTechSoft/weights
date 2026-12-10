"""C5: query-only factorized address and relation selection; external routing diagnostic."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b
from lab.probes.pretrained_edits import context_to_weights_b5a as b5
from lab.probes.pretrained_edits import context_to_weights_c3 as c3
from lab.probes.pretrained_edits import context_to_weights_c4_binding as binding

FRESH=("The catalog lists the color for {entity} as","For {entity}, the recorded color is")
ARMS=("neural","lexical")


def normalize(x):
    x=np.asarray(x,dtype=np.float64)
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(norm<=0):
        raise ValueError("invalid feature")
    return x/norm


@torch.inference_mode()
def capture(model,ids):
    seen={}
    def hook(i):
        def read(_module,args):
            if i in seen:
                raise RuntimeError("repeated capture")
            seen[i]=args[0][0].detach().cpu().double().numpy().copy()
        return read
    handles=[model.model.layers[i].mlp.gate_proj.register_forward_pre_hook(hook(i)) for i in (2,20)]
    try:
        logits=m.direct(model,ids).cpu().clone()
    finally:
        for h in handles:
            h.remove()
    if set(seen)!={2,20} or any(len(x)!=len(ids) for x in seen.values()):
        raise RuntimeError("feature capture mismatch")
    return normalize(seen[2]),normalize(seen[20][-1]),logits


def fit_relation(positive,negative):
    p,n=normalize(positive),normalize(negative)
    x=np.concatenate((p,n),axis=0)
    weights=np.sqrt(np.concatenate((np.full(len(p),1./len(p)),np.full(len(n),1./len(n)))))
    k=x*weights[:,None]
    y=np.concatenate((np.ones(len(p)),-np.ones(len(n))))*weights
    gram=k@k.T+.01*np.eye(len(k))
    condition=float(np.linalg.cond(gram))
    if not np.isfinite(condition) or condition>1e8:
        raise ValueError("relation condition")
    coeff=k.T@np.linalg.solve(gram,y)
    if not np.isfinite(coeff).all():
        raise ValueError("nonfinite relation coefficient")
    return coeff,dict(condition=condition,norm=float(np.linalg.norm(coeff)),
                      positive=len(p),negative=len(n))


def select(ids,x,relation,bank,coefficient):
    """No query metadata or target; source bank order is fixed."""
    if len(ids)!=len(x) or len(bank)<2:
        raise ValueError("invalid query/bank")
    scores=[]
    matches=[]
    for address in bank:
        key=address["key"]
        tokens=address["ids"]
        if len(key)!=len(tokens):
            raise ValueError("address shape")
        scores.append(max((float(np.min(np.sum(x[j:j+len(key)]*key,axis=1)))
                           for j in range(len(x)-len(key)+1)),default=-1.))
        matches.append(any(ids[j:j+len(tokens)]==tokens for j in range(len(ids)-len(tokens)+1)))
    order=np.argsort(-np.asarray(scores),kind="stable")
    best,second=int(order[0]),int(order[1])
    rel=float(relation@coefficient)
    margin=scores[best]-scores[second]
    neural=best if rel>0 and scores[best]>=.85 and margin>=.05 else None
    lexical=matches.index(True) if rel>0 and sum(matches)==1 else None
    return dict(neural=neural,lexical=lexical,cosines=scores,margin=margin,relation_score=rel,
                lexical_matches=matches)


def extra_rows(tok):
    rows=[]
    for i,(e,va,vb) in enumerate(m.FACTS):
        for j,t in enumerate(FRESH):
            q=t.format(entity=e)
            suffix=m.encode(tok,q)
            bare=m.encode(tok,"\n"+q)
            labels={}
            for w,value in (("A",va),("B",vb)):
                full=m.encode(tok,"\n"+q+" "+value)
                if len(full)!=len(bare)+1 or full[:-1]!=bare:
                    raise ValueError("fresh label not single token")
                labels[w]=full[-1]
            rows.append(dict(id=f"fresh-{i}-{j}",family="fresh",entity=e,
                             template=f"F{j}",question=q,suffix=suffix,bare=bare,labels=labels))
        for j,t in enumerate(b5.NEGATIVE):
            q=t.format(entity=e)
            rows.append(dict(id=f"other-{i}-{j}",family="other_relation",entity=e,
                             question=q,suffix=m.encode(tok,q),bare=m.encode(tok,"\n"+q),labels={}))
    return rows


def route_summary(rows,routes,arm,order):
    result={}
    for group in ("learning","development","fresh"):
        rs=[r for r in rows if r["family"]==group]
        result[group]=dict(correct=sum(routes[r["id"]][arm]==order.index(r["entity"]) for r in rs),
                           total=len(rs),facts=sum(all(routes[r["id"]][arm]==order.index(e)
                                 for r in rs if r["entity"]==e) for e in order))
    for group in ("unknown","other_relation","preserve"):
        rs=[r for r in rows if r["family"]==group]
        result[group]=dict(active=sum(routes[r["id"]][arm] is not None for r in rs),total=len(rs))
    return result


def behavior(rows,scores,base,colors,world):
    out=c3.summarize(rows,scores,base,colors,world)
    rs=[r for r in rows if r["family"]=="fresh"]
    out["fresh"]=dict(hits=sum(scores[r["id"]]["metrics"][world]["correct"] for r in rs),
                       total=len(rs),facts=sum(all(scores[r["id"]]["metrics"][world]["correct"]
                             for r in rs if r["entity"]==e) for e,_,_ in m.FACTS))
    rs=[r for r in rows if r["family"]=="other_relation"]
    out["other_relation"]=dict(retained=sum(scores[r["id"]]["prediction"]==base[r["id"]]["prediction"]
                                          for r in rs),total=len(rs))
    return out


def gates(routes,metrics):
    g={f"route_{p}":routes[p]["facts"]>=8 for p in ("learning","development","fresh")}
    g.update(route_unknown=routes["unknown"]["active"]==0,
             route_other_relation=routes["other_relation"]["active"]<=1,
             route_preserve=routes["preserve"]["active"]<=1)
    g.update(c3.gate(metrics))
    for w,other in (("A","B"),("B","A")):
        q=metrics[w][w]
        g[f"{w}_fresh"]=q["fresh"]["facts"]>=6
        g[f"{w}_fresh_vs_neutral"]=q["fresh"]["facts"]-metrics["neutral"][w]["fresh"]["facts"]>=4
        g[f"{w}_fresh_vs_other"]=q["fresh"]["facts"]-metrics[other][w]["fresh"]["facts"]>=4
        g[f"{w}_other_relation"]=q["other_relation"]["retained"]>=19
    return g


def self_test():
    bank=[dict(ids=[11,12],key=np.eye(4)[:2]),dict(ids=[13,14],key=np.eye(4)[2:])]
    x=np.eye(4)[:2]
    s=select([11,12],x,np.array([1.]),bank,np.array([1.]))
    assert s["neural"]==0 and s["lexical"]==0
    s=select([11,12],x,np.array([-1.]),bank,np.array([1.]))
    assert s["neural"] is None and s["lexical"] is None
    s=select([15],np.eye(4)[:1],np.array([1.]),bank,np.array([1.]))
    assert s["neural"] is None and s["lexical"] is None
    p=np.array([[1.,0.],[1.,.1]])
    n=np.array([[-1.,0.],[-1.,.1]])
    k,_=fit_relation(p,n)
    assert np.all(p@k>0) and np.all(n@k<0)
    print("C2W_C5_SELF_TEST PASS")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from engine.repair_patch import model_id
    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-c5-factorized-address",status="INCONCLUSIVE",source_sha256=m.MODEL_SHA,
                fixture_sha256=a.FIXTURE_SHA,weights_edited=False,gradient_steps=0,
                oracle_routing=False,external_router=True,external_cache=True,heldout_scored=False)
    def save(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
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
        rows+=extra_rows(tok)
        if len(rows)!=129 or len({tuple(r["bare"]) for r in rows})!=129:
            raise ValueError("duplicate or incomplete cohort")
        order=[e for e,_,_ in m.FACTS]
        prefixes={}
        slots={}
        for w in c3.WORLDS:
            text,ids,_=c3.common_prefix(tok,w)
            encoded=tok(text,add_special_tokens=False,return_offsets_mapping=True)
            if list(encoded["input_ids"])!=ids:
                raise ValueError("prefix identity")
            slots[w]=binding.line_slots(text,encoded["offset_mapping"])
            prefixes[w]=(text,ids)
        length=len(prefixes["A"][1])
        if len(slots["A"])!=10 or any(len(ids)!=length or slots[w]!=slots["A"]
                 for w,(_,ids) in prefixes.items()):
            raise ValueError("prefix layouts")
        for r in rows:
            if m.encode(tok,"\n"+r["question"])!=r["bare"]:
                raise ValueError("bare boundary")
            for text,ids in prefixes.values():
                if m.encode(tok,text+r["question"])!=ids+r["suffix"]:
                    raise ValueError("context boundary")
        colors=set(fixture[0]["labels"].values())
        m.write(output/"manifest.json",dict(rows=rows,excluded=excluded,order=order,
                 prefixes={w:dict(text=t,ids=i,slots=slots[w]) for w,(t,i) in prefixes.items()}))
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if (model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24
                or next(model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu"):
            raise ValueError("recipient configuration")
        original=m.state_hash(model)
        save("compile_address")
        bank=[]
        for e in order:
            text="The registered color of "+e
            encoded=tok(text,add_special_tokens=False,return_offsets_mapping=True)
            ids=list(encoded["input_ids"])
            start_entity=len(text)-len(e)
            indices=[i for i,(l,r) in enumerate(encoded["offset_mapping"]) if l<len(text) and r>start_entity]
            if not indices or indices!=list(range(indices[0],indices[-1]+1)):
                raise ValueError("source address span")
            x,_,_=capture(model,ids)
            bank.append(dict(ids=[ids[i] for i in indices],key=x[indices]))
        report["bank_sha256"]=m.sha([dict(ids=v["ids"],key=v["key"].tolist()) for v in bank])
        save("fit_relation")
        # Only L rows enter fitting. Other rows captured after coefficients freeze.
        features={}
        for r in rows:
            if r["family"]=="learning":
                features[r["id"]]=capture(model,r["bare"])
        positive=np.stack([features[r["id"]][1] for r in rows if r["family"]=="learning"])
        calibration=[t.format(entity=e) for e in order for t in b5.CALIBRATION]+list(b.BACKGROUND)
        calibration_ids=[m.encode(tok,"\n"+p) for p in calibration]
        if len(set(map(tuple,calibration_ids)))!=len(calibration_ids) or set(map(tuple,calibration_ids)) & {
                tuple(r["bare"]) for r in rows}:
            raise ValueError("calibration overlap")
        negative=np.stack([capture(model,ids)[1] for ids in calibration_ids])
        coefficient,stats=fit_relation(positive,negative)
        report.update(relation_fit=stats,relation_sha256=m.sha(coefficient.tolist()))
        save("route")
        routes={}
        base={}
        baseline={}
        for r in rows:
            x,rel,logits=features.pop(r["id"]) if r["id"] in features else capture(model,r["bare"])
            routes[r["id"]]=select(r["bare"],x,rel,bank,coefficient)
            base[r["id"]]=c3.scores(logits,r,tok)
            baseline[r["id"]]=logits
        route_stats={arm:route_summary(rows,routes,arm,order) for arm in ARMS}
        report["routing"]=route_stats
        m.write(output/"routes.json",routes)
        print("C2W_C5_ROUTING",route_stats,flush=True)
        save("behavior")
        caches={w:m.prefill(model,ids) for w,(_,ids) in prefixes.items()}
        hashes={w:a.cache_hash(c,model.config,length) for w,c in caches.items()}
        results={arm:{} for arm in (*ARMS,"full")}
        for w,c in caches.items():
            for arm in results:
                results[arm][w]={}
            for r in rows:
                rid=r["id"]
                full=m.continue_prefix(model,c,r["suffix"],length)
                results["full"][w][rid]=c3.scores(full,r,tok)
                memo={}
                for arm in ARMS:
                    choice=routes[rid][arm]
                    if choice is None:
                        results[arm][w][rid]=base[rid]
                    else:
                        if choice not in memo:
                            memo[choice]=c3.scores(c3.replay(model,c,r["suffix"],length,length,slots[w][choice]),r,tok)
                        results[arm][w][rid]=memo[choice]
            print("C2W_C5_WORLD",w,flush=True)
        metrics={arm:{w:{target:behavior(rows,v,base,colors,target) for target in ("A","B")}
                        for w,v in arms.items()} for arm,arms in results.items()}
        all_gates={arm:gates(route_stats[arm],metrics[arm]) for arm in ARMS}
        for w,c in caches.items():
            if a.cache_hash(c,model.config,length)!=hashes[w]:
                raise RuntimeError("cache changed")
        for r in rows:
            if not torch.equal(m.direct(model,r["bare"]),baseline[r["id"]]):
                raise RuntimeError("baseline changed")
        if m.state_hash(model)!=original or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("state/source changed")
        evidence=dict(base=base,arms=results)
        m.write(output/"evaluation.json",evidence)
        report.update(metrics=metrics,gates=all_gates,source_unchanged=True,state_unchanged=True,
                      cache_unchanged=True,baseline_restored=True,evaluation_sha256=m.sha(evidence),
                      status="C5_NEURAL_ROUTE_SUPPORTED" if all(all_gates["neural"].values()) else
                             "C5_NEURAL_ROUTE_NOT_SUPPORTED")
        save("complete")
        print("C2W_C5_METRICS",metrics,flush=True)
        print("C2W_C5_RESULT",report["status"],all_gates,flush=True)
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
