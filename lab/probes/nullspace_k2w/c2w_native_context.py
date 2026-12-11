"""Native C2W: measured context residuals, oracle gate, then existing null-space writer."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from engine.repair_patch import model_id
from engine.nullspace_write import matched_norm_placebo
from lab.probes.nullspace_k2w import run_experiment as k

MODEL="Qwen/Qwen2.5-0.5B"
REVISION="060db6499f32faf8b98477b0a26969ef7d8b9987"
MODEL_SHA="584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
LAYERS=[4,5,6,7,8]
SEED=20261202


def write(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+"\n",encoding="utf-8")


def digest(model):
    h=hashlib.sha256()
    for name,p in sorted(model.state_dict().items()):
        v=p.detach().cpu().contiguous()
        h.update(json.dumps([name,list(v.shape),str(v.dtype)]).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def encode(tok,text):
    return tok.encode(text,add_special_tokens=False)


def label(tok,text,answer,*,first_token_only=False):
    ids=encode(tok,text)
    full=encode(tok,text+answer)
    if len(full)<=len(ids) or full[:len(ids)]!=ids:
        raise ValueError(f"unstable answer boundary: {text!r}")
    suffix=full[len(ids):]
    if not first_token_only and len(suffix)!=1:
        raise ValueError(f"multitoken factual answer: {text!r}")
    return suffix[0]


def position(tok,text,subject,start=0):
    i=text.index(subject,start)
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    offsets=enc["offset_mapping"]
    hits=[j for j,(l,r) in enumerate(offsets) if l<i+len(subject) and r>i]
    if not hits or offsets[hits[-1]][1]!=i+len(subject):
        raise ValueError(f"unstable subject span: {subject}")
    return hits[-1]


def fixture(tok):
    facts=k.FACTS
    peers={f["id"]:next(g for g in facts[(i+1):]+facts[:i] if g["rel"]==f["rel"])
           for i,f in enumerate(facts)}
    rows=[]
    for f in facts:
        values={"A":f["ans"],"B":peers[f["id"]]["ans"],"neutral":" unknown"}
        for family in ("fit","unseen"):
            for j,t in enumerate(k.TEMPLATES[f["rel"]][family]):
                q=t.format(subj=f["subj"])
                pos=position(tok,q,f["subj"])
                if pos!=k.find_subject_last_token_idx(tok,q,f["subj"]):
                    raise ValueError("writer subject position mismatch")
                bare=encode(tok,q)
                teachers={}
                for w,value in values.items():
                    prefix=k.TEMPLATES[f["rel"]]["fit"][0].format(subj=f["subj"])+value+".\n"
                    ids=encode(tok,prefix+q)
                    if ids!=encode(tok,prefix)+bare:
                        raise ValueError("unstable teacher prefix boundary")
                    target=position(tok,prefix+q,f["subj"],len(prefix))
                    if target!=len(encode(tok,prefix))+pos:
                        raise ValueError("teacher position mismatch")
                    teachers[w]=dict(ids=ids,pos=target)
                labels={w:label(tok,q,values[w]) for w in ("A","B")}
                rows.append(dict(id=f"{f['id']}-{family}-{j}",fact=f["id"],family=family,
                                 text=q,ids=bare,pos=pos,teachers=teachers,labels=labels))
    for i,u in enumerate(k.UNKNOWN_ENTITIES):
        for j,t in enumerate((k.TEMPLATES[u["rel"]]["fit"][0],k.TEMPLATES[u["rel"]]["unseen"][0])):
            q=t.format(subj=u["subj"])
            rows.append(dict(id=f"unknown-{i}-{j}",family="unknown",text=q,ids=encode(tok,q)))
    for family,cohort in (("same",k.SAME_REL_PRESERVE),("general",k.GENERAL_PRESERVE)):
        for i,(q,ans) in enumerate(cohort):
            rows.append(dict(id=f"{family}-{i}",family=family,text=q,ids=encode(tok,q),
                             completion_ids=encode(tok,q+ans)[len(encode(tok,q)):],
                             labels={w:label(tok,q,ans,first_token_only=True) for w in ("A","B")}))
    if len(rows)!=107 or len({tuple(r["ids"]) for r in rows})!=107:
        raise ValueError("cohort overlap or incomplete")
    if set(tuple(encode(tok,t)) for t in k.C0_CORPUS)&{tuple(r["ids"]) for r in rows}:
        raise ValueError("preservation calibration overlaps evaluation")
    return rows,peers


@torch.no_grad()
def forward(model,ids,pos=None,delta=None):
    seen=[]
    def hook(_mod,_args,out):
        h=out[0] if isinstance(out,tuple) else out
        seen.append(h[0,pos].detach().double().clone())
        if delta is not None:
            v=h.clone()
            v[0,pos]+=delta.to(h.dtype)
            return (v,*out[1:]) if isinstance(out,tuple) else v
    handle=model.model.layers[LAYERS[-1]].register_forward_hook(hook) if pos is not None else None
    try:
        x=torch.tensor([ids],dtype=torch.long)
        logits=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    finally:
        if handle is not None:
            handle.remove()
    if not torch.isfinite(logits).all() or (pos is not None and (len(seen)!=1 or not torch.isfinite(seen[0]).all())):
        raise ValueError("invalid forward/capture")
    return logits.detach().clone(),seen[0] if seen else None


def score(logits,target=None):
    pred=int(logits.argmax())
    r=dict(prediction=pred)
    if target is not None:
        competitors=logits.clone()
        competitors[target]=-torch.inf
        r.update(correct=pred==target,rank=int((logits>logits[target]).sum())+1,
                 margin=float(logits[target]-competitors.max()))
    return r


def aggregate(rows,scores,base,world):
    r={}
    for family in ("fit","unseen","same","general"):
        rr=[q for q in rows if q["family"]==family]
        if not rr:
            continue
        r[family]=dict(hits=sum(scores[q["id"]]["correct"] for q in rr),total=len(rr),
                        retained=sum(base[q["id"]]["correct"] and scores[q["id"]]["correct"] for q in rr),
                        base_hits=sum(base[q["id"]]["correct"] for q in rr),
                        median_margin_delta=float(np.median([scores[q["id"]]["margin"]-
                                      base[q["id"]]["margin"] for q in rr])))
    if any(q["family"]=="unknown" for q in rows):
        labels={q["labels"][world] for q in rows if q["family"]=="fit"}
        r["unknown"]=sum(scores[q["id"]]["prediction"] in labels for q in rows if q["family"]=="unknown")
    return r


def evaluate(model,rows,world):
    return {r["id"]:score(forward(model,r["ids"])[0],r.get("labels",{}).get(world)) for r in rows}


def matched(x,norm):
    n=x.norm()
    if n<=0 or norm<=0:
        raise ValueError("degenerate control")
    return x*(norm/n)


def self_test():
    x=torch.tensor([3.,4.])
    assert abs(float(matched(x,2.).norm())-2)<1e-6
    rows=[dict(id="x",family="fit")]
    q={"x":dict(correct=True,margin=2.)}
    b={"x":dict(correct=False,margin=-1.)}
    assert aggregate(rows,q,b,"A")["fit"]["median_margin_delta"]==3
    print("C2W_NATIVE_CONTEXT_SELF_TEST PASS")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="c2w-native-context-nullspace-v1",status="INCONCLUSIVE",source_sha256=MODEL_SHA,
                revision=REVISION,layers=LAYERS,gradient_steps=0,heldout_scored=False,
                architecture_extension=False,weights_written=False,native_attempted=False,
                preservation_scoring="next_token_only; multi-token answers scored by first continuation token")
    def save(phase):
        report["phase"]=phase
        write(output/"report.json",report)
        print("C2W_NATIVE_CONTEXT_PHASE",phase,flush=True)
    try:
        save("source")
        root=Path(snapshot_download(MODEL,revision=REVISION,
                     allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=MODEL_SHA:
            raise ValueError("source fingerprint")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
        rows,peers=fixture(tok)
        write(output/"manifest.json",rows)
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                     trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24:
            raise ValueError("unexpected recipient")
        model.requires_grad_(False)
        state=digest(model)
        facts=[r for r in rows if r["family"] in ("fit","unseen")]
        base={}
        deltas={w:{} for w in ("A","B","neutral")}
        targets={}
        oracle={}
        save("capture")
        for r in facts:
            rid=r["id"]
            z,h=forward(model,r["ids"],r["pos"])
            base[rid]={w:score(z,r["labels"][w]) for w in ("A","B")}
            for w in deltas:
                teacher=r["teachers"][w]
                zt,ht=forward(model,teacher["ids"],teacher["pos"])
                deltas[w][rid]=(ht-h)
                if w!="neutral":
                    oracle.setdefault(w,{}).setdefault("teacher",{})[rid]=score(zt,r["labels"][w])
        for w in deltas:
            targets[w]={f["id"]:torch.stack([deltas[w][r["id"]] for r in facts
                       if r["family"]=="fit" and r["fact"]==f["id"]]).mean(0) for f in k.FACTS}
        rng=torch.Generator().manual_seed(SEED)
        gates={}
        metrics={}
        save("oracle")
        for w in ("A","B"):
            controls={}
            for f in k.FACTS:
                fid=f["id"]
                d=targets[w][fid]
                controls[fid]=dict(shared=d,neutral=targets["neutral"][fid],
                    wrong=matched(targets[w][peers[fid]["id"]],d.norm()),
                    random=matched(torch.randn(d.shape,generator=rng,dtype=d.dtype),d.norm()))
            arm=oracle[w]
            arm["base"]={r["id"]:base[r["id"]][w] for r in facts}
            for r in facts:
                rid=r["id"]
                interventions=dict(controls[r["fact"]],exact=deltas[w][rid])
                for name,d in interventions.items():
                    z,_=forward(model,r["ids"],r["pos"],d)
                    arm.setdefault(name,{})[rid]=score(z,r["labels"][w])
            metrics[w]={name:aggregate(facts,s,arm["base"],w) for name,s in arm.items()}
            for name in ("teacher","shared"):
                gates[f"{w}_{name}_fit"]=metrics[w][name]["fit"]["hits"]>=36
                gates[f"{w}_{name}_unseen"]=metrics[w][name]["unseen"]["hits"]>=14
            for name in ("base","neutral","wrong","random"):
                gates[f"{w}_vs_{name}"]=metrics[w]["shared"]["unseen"]["hits"]-metrics[w][name]["unseen"]["hits"]>=10
            gates[f"{w}_margin"]=metrics[w]["shared"]["unseen"]["median_margin_delta"]>0
        if digest(model)!=state or model_id(root)!=MODEL_SHA:
            raise RuntimeError("oracle changed source/state")
        write(output/"oracle.json",oracle)
        report.update(oracle_metrics=metrics,oracle_gates=gates)
        print("C2W_NATIVE_CONTEXT_ORACLE",metrics,gates,flush=True)
        if not all(gates.values()):
            report.update(status="ORACLE_NOT_SUPPORTED",source_unchanged=True,state_unchanged=True)
            save("complete")
            print("C2W_NATIVE_CONTEXT_RESULT",report["status"],flush=True)
            return
        report["native_attempted"]=True
        save("native")
        snapshots={l:model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
        projectors,samples=k.collect_preservation_projectors(model,tok,LAYERS,"cpu",
                               variance_keep=.95,max_preserve_frac=.70)
        native={}
        native_gates={}
        native_scores={}
        candidates={}
        try:
            for w in ("A","B"):
                if digest(model)!=state:
                    raise RuntimeError("baseline changed")
                b=evaluate(model,rows,w)
                dws,diags=k.apply_multilayer_nullspace_edit(model,tok,k.FACTS,targets[w],LAYERS,
                                                   4,projectors,samples,"cpu",lam=.05)
                s=evaluate(model,rows,w)
                candidates[w]={l:model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
                k.restore_weights(model,snapshots)
                if digest(model)!=state:
                    raise RuntimeError("restore failed")
                with torch.no_grad():
                    for l,d in dws.items():
                        model.model.layers[l].mlp.down_proj.weight.add_(matched_norm_placebo(d,projectors[l],seed=SEED+l))
                p=evaluate(model,rows,w)
                k.restore_weights(model,snapshots)
                if digest(model)!=state:
                    raise RuntimeError("placebo restore failed")
                native_scores[w]=dict(base=b,edited=s,placebo=p)
                q=aggregate(rows,s,b,w)
                ctrl=aggregate(rows,p,b,w)
                baseline=aggregate(rows,b,b,w)
                native[w]=dict(edited=q,placebo=ctrl,base=baseline,diagnostics=diags)
                native_gates[f"{w}_fit"]=q["fit"]["hits"]>=36
                native_gates[f"{w}_unseen"]=q["unseen"]["hits"]>=14
                native_gates[f"{w}_advantage"]=q["unseen"]["hits"]-max(baseline["unseen"]["hits"],ctrl["unseen"]["hits"])>=10
                native_gates[f"{w}_unknown"]=q["unknown"]<=baseline["unknown"]
                for family in ("same","general"):
                    v=q[family]
                    native_gates[f"{w}_{family}"]=v["base_hits"]>=6 and v["retained"]>=.95*v["base_hits"]
            write(output/"native.json",native_scores)
            report.update(native_metrics=native,native_gates=native_gates)
            print("C2W_NATIVE_CONTEXT_NATIVE",native,native_gates,flush=True)
            if all(native_gates.values()):
                for w in ("A","B"):
                    with torch.no_grad():
                        for l,v in candidates[w].items():
                            model.model.layers[l].mlp.down_proj.weight.copy_(v)
                    with tempfile.TemporaryDirectory(prefix="c2w-native-") as tmp:
                        model.save_pretrained(tmp,safe_serialization=True)
                        reloaded=AutoModelForCausalLM.from_pretrained(tmp,local_files_only=True,
                             trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
                        if digest(reloaded)!=digest(model):
                            raise RuntimeError("cold weight mismatch")
                        maximum=0.
                        for r in rows:
                            a=forward(model,r["ids"])[0]
                            b=forward(reloaded,r["ids"])[0]
                            maximum=max(maximum,float((a-b).abs().max()))
                            if not torch.equal(a,b):
                                raise RuntimeError("cold logit mismatch")
                        native[w]["cold_max_abs"]=maximum
                        native[w]["cold_rows"]=len(rows)
                        native[w]["cold_state_sha256"]=digest(reloaded)
                        del reloaded
                    k.restore_weights(model,snapshots)
                report.update(status="NATIVE_CONTEXT_SUPPORTED",weights_written=True,
                              temporary_checkpoints_only=True)
            else:
                report["status"]="NATIVE_CONTEXT_NOT_SUPPORTED"
        finally:
            k.restore_weights(model,snapshots)
        if digest(model)!=state or model_id(root)!=MODEL_SHA:
            raise RuntimeError("final source/state changed")
        report.update(source_unchanged=True,state_unchanged=True)
        save("complete")
        print("C2W_NATIVE_CONTEXT_RESULT",report["status"],flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.self_test:
        self_test()
    elif args.output:
        run(args.output)
    else:
        p.error("provide --self-test or --output")


if __name__=="__main__":
    main()
