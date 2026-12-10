"""C6: architecture extension, frozen Qwen plus a persistent tensor memory head."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b
from lab.probes.pretrained_edits import context_to_weights_b5a as b5
from lab.probes.pretrained_edits import context_to_weights_c3 as c3
from lab.probes.pretrained_edits import context_to_weights_c5 as c5

ARMS=("A","B","wrong_A","wrong_B","neutral")
NEW=("Which color is listed for {entity}? It is","The recorded hue of {entity} is")
NEG=("The registered size of {entity} is","What material is {entity} made of? It is")


def compile_address(patterns,vocab):
    if not patterns or any(not p or min(p)<0 or max(p)>=vocab for p in patterns):
        raise ValueError("invalid patterns")
    if len(set(map(tuple,patterns)))!=len(patterns):
        raise ValueError("duplicate pattern")
    tokens=sorted(set(t for p in patterns for t in p))
    columns={t:i for i,t in enumerate(tokens)}
    width=max(map(len,patterns))
    emb=torch.zeros(vocab,len(tokens))
    for t,i in columns.items():
        emb[t,i]=1
    conv=torch.zeros(len(patterns),len(tokens),width)
    for i,p in enumerate(patterns):
        for j,t in enumerate(p):
            conv[i,columns[t],width-len(p)+j]=1
    bias=torch.tensor([1.-len(p) for p in patterns])
    return dict(embedding=emb,conv=conv,bias=bias)


def address(ids,p):
    x=F.embedding(ids,p["embedding"]).transpose(1,2)
    x=F.pad(x,(p["conv"].shape[-1]-1,0))
    return F.relu(F.conv1d(x,p["conv"],p["bias"])).amax(-1)


def apply_head(ids,relation,base,p):
    hit=address(ids,p)
    active=hit*(hit.sum(-1,keepdim=True)==1)*(relation@p["relation"]>0).unsqueeze(-1)
    return {arm:base+active@p["value_"+arm] for arm in ARMS},active


def self_test():
    import itertools
    patterns=[[2,3],[4,2,5],[6]]
    p=compile_address(patterns,8)
    for seq in itertools.product(range(8),repeat=3):
        expect=[float(any(list(seq[j:j+len(q)])==q for j in range(len(seq)-len(q)+1)))
                for q in patterns]
        got=address(torch.tensor([seq]),p)
        assert torch.equal(got,torch.tensor([expect]))
    p["relation"]=torch.tensor([1.])
    for arm in ARMS:
        p["value_"+arm]=torch.ones(3,2)
    for ids,rel,expected in (([2,3],1.,1.),([2,3],-1.,0.),([2,3,6],1.,0.)):
        out,act=apply_head(torch.tensor([ids]),torch.tensor([[rel]]),torch.zeros(1,2),p)
        assert float(act.sum())==expected
        assert torch.equal(out["A"],torch.full((1,2),expected))
    print("C2W_C6_SELF_TEST PASS")


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_base():
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from engine.repair_patch import model_id
    root=Path(snapshot_download(m.MODEL,revision=m.REVISION,
                  allow_patterns=["*.safetensors","*.json","*.txt"]))
    if model_id(root)!=m.MODEL_SHA:
        raise ValueError("source hash")
    tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
    if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24 or next(
            model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu":
        raise ValueError("recipient configuration")
    return root,tok,model


@torch.inference_mode()
def features(model,ids):
    x=m.tensors(ids,"cpu")
    result=model(input_ids=x,attention_mask=torch.ones_like(x),position_ids=m.positions(len(ids)),
                 use_cache=False,output_hidden_states=True,return_dict=True)
    rel=F.normalize(result.hidden_states[21][:,-1].float(),dim=-1)
    logits=result.logits[:,-1].float()
    if not torch.isfinite(rel).all() or not torch.isfinite(logits).all():
        raise ValueError("nonfinite base forward")
    return x,rel,logits


def new_rows(tok):
    rows=[]
    for i,(e,va,vb) in enumerate(m.FACTS):
        for family,templates in (("new",NEW),("other_relation",NEG)):
            for j,t in enumerate(templates):
                q=t.format(entity=e)
                ids=m.encode(tok,"\n"+q)
                labels={}
                if family=="new":
                    for w,value in (("A",va),("B",vb)):
                        full=m.encode(tok,"\n"+q+" "+value)
                        if len(full)!=len(ids)+1 or full[:-1]!=ids:
                            raise ValueError("new label boundary")
                        labels[w]=full[-1]
                rows.append(dict(id=f"c6-{family}-{i}-{j}",family=family,entity=e,
                                 question=q,bare=ids,labels=labels))
    return rows


def cold(output):
    from safetensors.torch import load_file,save_file
    from engine.repair_patch import model_id
    m.setup()
    root,_,model=load_base()
    original=m.state_hash(model)
    p=load_file(str(output/"compiled.safetensors"),device="cpu")
    queries=json.loads((output/"unlabeled.json").read_text())
    logits={arm:[] for arm in ("base",*ARMS)}
    active=[]
    with torch.inference_mode():
        for ids in queries:
            x,rel,base=features(model,ids)
            scores,selected=apply_head(x,rel,base,p)
            for arm,v in scores.items():
                if not torch.isfinite(v).all():
                    raise ValueError("nonfinite cold output")
                if not selected.any() and not torch.equal(v,base):
                    raise RuntimeError("inactive output changed")
                logits[arm].append(v[0].clone())
            logits["base"].append(base[0].clone())
            active.append(selected[0].clone())
    if m.state_hash(model)!=original or model_id(root)!=m.MODEL_SHA:
        raise RuntimeError("cold source/state changed")
    save_file({**{k:torch.stack(v) for k,v in logits.items()},"active":torch.stack(active)},
              str(output/"cold_logits.tmp.safetensors"))
    m.write(output/"cold.json",dict(state_sha256=original,checkpoint_sha256=sha_file(output/"compiled.safetensors"),
            rows=len(queries),source_unchanged=True,state_unchanged=True))
    print("C2W_C6_COLD",len(queries),flush=True)


def summarize(rows,scored,base,world,active,order):
    result={}
    for group in ("learning","development","fresh","new"):
        rs=[r for r in rows if r["family"]==group]
        result[group]=dict(hits=sum(scored[r["id"]]["metrics"][world]["correct"] for r in rs),
                           total=len(rs),facts=sum(all(scored[r["id"]]["metrics"][world]["correct"]
                             for r in rs if r["entity"]==e) for e in order),
                           median_margin_delta=float(np.median([scored[r["id"]]["metrics"][world]["margin"]-
                                      base[r["id"]]["metrics"][world]["margin"] for r in rs])))
    rs=[r for r in rows if r["family"]=="preserve" and base[r["id"]]["metrics"]["preserve"]["correct"]]
    result["preserve"]=dict(retained=sum(scored[r["id"]]["metrics"]["preserve"]["correct"] for r in rs),
                            baseline_hits=len(rs))
    for group in ("unknown","other_relation","preserve"):
        rs=[r for r in rows if r["family"]==group]
        result[group+"_route"]=sum(active[r["id"]] is not None for r in rs)
    return result


def run(output):
    from safetensors.torch import load_file,save_file
    from engine.repair_patch import model_id
    import gc
    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="c2w-c6-compiled-head-v1",status="INCONCLUSIVE",architecture_extension=True,
                base_weights_edited=False,external_cache=False,external_router=False,gradient_steps=0,
                heldout_scored=False,source_sha256=m.MODEL_SHA,fixture_sha256=a.FIXTURE_SHA)
    def save(phase):
        report["phase"]=phase
        m.write(output/"report.json",report)
        print("C2W_C6_PHASE",phase,flush=True)
    try:
        save("source")
        root,tok,model=load_base()
        fixture=m.fixture(tok)
        if m.sha(fixture)!=a.FIXTURE_SHA:
            raise ValueError("fixture mismatch")
        rows,excluded=c3.cohorts(tok,fixture)
        rows+=c5.extra_rows(tok)+new_rows(tok)
        if len(rows)!=169 or len({tuple(r["bare"]) for r in rows})!=169:
            raise ValueError("cohort overlap")
        order=[e for e,_,_ in m.FACTS]
        original=m.state_hash(model)
        save("compile")
        patterns=[]
        for e in order:
            text="The registered color of "+e
            enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
            indices=[i for i,(l,r) in enumerate(enc["offset_mapping"]) if l<len(text) and r>len(text)-len(e)]
            if not indices or indices!=list(range(indices[0],indices[-1]+1)):
                raise ValueError("source span")
            patterns.append([enc["input_ids"][i] for i in indices])
        p=compile_address(patterns,model.config.vocab_size)
        learn=[r for r in fixture if r["template"] in m.LEARNING]
        pos=[]
        vals={w:[] for w in ("A","B","neutral")}
        for e in order:
            by=[r for r in learn if r["entity"]==e]
            ds={w:[] for w in vals}
            for r in by:
                _,rel,base=features(model,r["inputs"]["bare"])
                pos.append(rel[0].double().numpy())
                for w in ds:
                    ds[w].append((m.direct(model,r["inputs"][w])-base[0]).clone())
            for w in vals:
                vals[w].append(torch.stack(ds[w]).mean(0))
        calibration=[t.format(entity=e) for e in order for t in b5.CALIBRATION]+list(b.BACKGROUND)
        neg_ids=[m.encode(tok,"\n"+q) for q in calibration]
        if len(set(map(tuple,neg_ids)))!=len(neg_ids) or set(map(tuple,neg_ids)) & {tuple(r["bare"]) for r in rows}:
            raise ValueError("calibration overlap")
        neg=[features(model,ids)[1][0].double().numpy() for ids in neg_ids]
        coef,stats=c5.fit_relation(np.stack(pos),np.stack(neg))
        p["relation"]=torch.tensor(coef,dtype=torch.float32)
        for w in vals:
            p["value_"+w]=torch.stack(vals[w]).contiguous()
        for w,col in (("A",1),("B",2)):
            perm=[next(j for j in ((i+d)%10 for d in range(1,10))
                       if m.FACTS[j][col]!=m.FACTS[i][col]) for i in range(10)]
            p["value_wrong_"+w]=p["value_"+w][perm].contiguous()
        save_file(p,str(output/"compiled.safetensors"))
        report.update(extra_parameters=sum(v.numel() for v in p.values()),
                      tensor_bytes=sum(v.numel()*v.element_size() for v in p.values()),
                      relation_fit=stats,checkpoint_sha256=sha_file(output/"compiled.safetensors"))
        m.write(output/"manifest.json",dict(rows=rows,excluded=excluded,patterns=patterns,order=order))
        m.write(output/"unlabeled.json",[r["bare"] for r in rows])
        # Baseline parity is checked across independent processes.
        reference=torch.stack([features(model,r["bare"])[2][0].clone() for r in rows])
        if m.state_hash(model)!=original or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("compiler source/state changed")
        del model
        gc.collect()
        save("cold")
        subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.context_to_weights_c6_head",
                        "--cold",str(output)],check=True)
        proof=json.loads((output/"cold.json").read_text())
        if proof["state_sha256"]!=original or proof["checkpoint_sha256"]!=report["checkpoint_sha256"]:
            raise RuntimeError("cold provenance mismatch")
        tmp=output/"cold_logits.tmp.safetensors"
        raw=load_file(str(tmp),device="cpu")
        if not torch.equal(raw["base"],reference):
            raise RuntimeError("cold base not identical")
        base={r["id"]:c3.scores(raw["base"][i],r,tok) for i,r in enumerate(rows)}
        active={}
        for i,r in enumerate(rows):
            h=raw["active"][i]
            if float(h.sum()) not in (0.,1.):
                raise RuntimeError("ambiguous address")
            active[r["id"]]=int(h.argmax()) if h.any() else None
        scored={arm:{r["id"]:c3.scores(raw[arm][i],r,tok) for i,r in enumerate(rows)} for arm in ARMS}
        tmp.unlink()
        metrics={}
        gates={}
        for w in ("A","B"):
            metrics[w]={arm:summarize(rows,scored[arm],base,w,active,order)
                        for arm in (w,"wrong_"+w,"neutral")}
            q=metrics[w][w]
            for group,minimum in (("learning",8),("development",6),("fresh",6),("new",6)):
                gates[f"{w}_{group}"]=q[group]["facts"]>=minimum
                for control in ("wrong_"+w,"neutral"):
                    gates[f"{w}_{group}_{control}"]=q[group]["facts"]-metrics[w][control][group]["facts"]>=4
            gates[f"{w}_margin"]=q["development"]["median_margin_delta"]>0
            keep=q["preserve"]
            gates[f"{w}_preserve"]=keep["baseline_hits"]>=20 and keep["retained"]>=.95*keep["baseline_hits"]
        q=metrics["A"]["A"]
        for group,limit in (("unknown",0),("other_relation",1),("preserve",1)):
            gates[group+"_route"]=q[group+"_route"]<=limit
        evidence=dict(base=base,arms=scored,active=active)
        m.write(output/"evaluation.json",evidence)
        status="C6_EXTENDED_HEAD_SUPPORTED" if all(gates.values()) else "C6_EXTENDED_HEAD_NOT_SUPPORTED"
        report.update(status=status,metrics=metrics,gates=gates,base_state_sha256=original,
                      cold_base_exact=True,source_unchanged=True,state_unchanged=True,
                      evaluation_sha256=m.sha(evidence))
        save("complete")
        print("C2W_C6_METRICS",metrics,flush=True)
        print("C2W_C6_RESULT",status,gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--cold",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.cold:
        cold(args.cold)
    elif args.output:
        run(args.output)
    else:
        parser.error("provide --self-test, --output or --cold")


if __name__=="__main__":
    main()
