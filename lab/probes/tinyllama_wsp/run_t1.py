"""TinyLlama-WSP T1: proxy donor causal bridge, not native weight surgery."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from engine.modality_bridge import fit_bridge
from engine.repair_patch import model_id

MODELS = {
    "donor": ("Qwen/Qwen2.5-1.5B", "cf341214a7c12d36db6c7fbbf8b113c7ed61502f", "qwen2"),
    "recipient": ("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "af8e934848d8dd00074cc2cd8a40a9b05c3b011e", "llama"),
}
LETTERS = "ABCD"
RANK = 32
DEMO_PAIRS = {(12,13),(23,34),(15,42),(31,64)}
DEMO = ("Calculate the answer. Choose A, B, C or D.\n"
        "12 + 13 = ?\nA. 25 B. 24 C. 35 D. 26\nAnswer: A\n"
        "34 - 23 = ?\nA. 12 B. 11 C. 21 D. 10\nAnswer: B\n"
        "15 + 42 = ?\nA. 47 B. 58 C. 57 D. 56\nAnswer: C\n"
        "64 - 31 = ?\nA. 34 B. 23 C. 32 D. 33\nAnswer: D\n")
TEXT = ("The capital of France is","The sky is usually","The opposite of hot is",
        "A dog is an","The Earth orbits the","Python is a programming",
        "Water is made of","The first month is","The plural of child is",
        "The largest ocean is","The author of Hamlet is","A triangle has")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def state(model):
    h=hashlib.sha256()
    for name,v in sorted(model.state_dict().items()):
        v=v.detach().cpu().contiguous()
        h.update(json.dumps([name,list(v.shape),str(v.dtype)]).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cohort():
    used=set(DEMO_PAIRS)
    rows=[]
    for family,n,seed in (("fit",128,1203),("test",96,1204)):
        rng=np.random.default_rng(seed)
        # Exact balance: every option, operation and (for test) prompt form.
        schedule=[(j,op,form) for j in range(4) for op in ("+","-")
                  for form in (("expr",) if family=="fit" else ("expr","verbal"))]
        schedule=schedule*(n//len(schedule))
        rng.shuffle(schedule)
        for i,(label,op,form) in enumerate(schedule):
            while True:
                a,b=map(int,rng.integers(10,100,size=2))
                pair=tuple(sorted((a,b)))
                if a!=b and pair not in used:
                    if op=="-" and a<b:
                        a,b=b,a
                    answer=a+b if op=="+" else a-b
                    alternatives=[answer+x for x in (-10,-1,1,10) if answer+x>=0]
                    if len(alternatives)>=3:
                        used.add(pair)
                        break
            wrong=list(map(int,rng.choice(alternatives,size=3,replace=False)))
            options=wrong[:label]+[answer]+wrong[label:]
            question=f"{a} {op} {b} = ?" if form=="expr" else (
                f"What is the sum of {a} and {b}?" if op=="+" else f"What remains when {b} is subtracted from {a}?")
            prompt=DEMO+question+"\n"+" ".join(f"{l}. {v}" for l,v in zip(LETTERS,options,strict=True))+"\nAnswer:"
            rows.append(dict(id=f"{family}-{i:03d}",family=family,form=form,op=op,
                             operands=[a,b],options=options,label=label,prompt=prompt))
    if len(used)!=len(rows)+len(DEMO_PAIRS) or len({r["prompt"] for r in rows})!=224:
        raise ValueError("cohort overlap")
    return rows


def pca(x):
    center=x.mean(0)
    _,s,v=np.linalg.svd(x-center,full_matrices=False)
    if len(s)<RANK or s[RANK-1]<=1e-10:
        raise ValueError("insufficient PCA rank")
    return center,v[:RANK].T.copy()


def projected_delta(h,mapped,center,basis):
    return (mapped-(h-center)@basis)@basis.T


def metric(records,rows):
    result={}
    for arm,recs in records.items():
        result[arm]={}
        for family in ("fit","test","expr","verbal"):
            group=[r for r in rows if (r["family"]==family if family in ("fit","test")
                                      else r["family"]=="test" and r["form"]==family)
                   and r["id"] in recs]
            if group:
                hits=sum(recs[r["id"]]["prediction"]==r["label"] for r in group)
                strict=sum(recs[r["id"]]["full_correct"] for r in group)
                result[arm][family]=dict(hits=hits,total=len(group),accuracy=hits/len(group),full_hits=strict)
    return result


def self_test():
    rows=cohort()
    assert len(rows)==224
    for family,n in (("fit",32),("test",24)):
        assert all(sum(r["family"]==family and r["label"]==j for r in rows)==n for j in range(4))
    rng=np.random.default_rng(42)
    x=rng.normal(size=(128,64))
    c,b=pca(x)
    h=x[0]
    target=rng.normal(size=RANK)
    delta=projected_delta(h,target,c,b)
    assert np.allclose((h+delta-c)@b,target)
    assert np.allclose(b.T@b,np.eye(RANK))
    print("TINYLLAMA_T1_SELF_TEST PASS")


def load(role):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    name,revision,kind=MODELS[role]
    root=Path(snapshot_download(name,revision=revision,
              allow_patterns=["*.safetensors","*.json","*.model","*.txt"]))
    fingerprint=model_id(root)
    tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
    model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
    if model.config.model_type!=kind:
        raise ValueError("unexpected architecture")
    model.requires_grad_(False)
    layer=(2*model.config.num_hidden_layers)//3-1
    meta=dict(model=name,revision=revision,source_sha256=fingerprint,state_sha256=state(model),
              layer=layer,depth=model.config.num_hidden_layers,hidden_size=model.config.hidden_size,
              parameters=sum(v.numel() for v in model.parameters()),dtype="float32",hook="post_block_last_query_token")
    return root,tok,model,meta


def tokenize(tok,row):
    ids=tok.encode(row["prompt"],add_special_tokens=False)
    choices=[]
    for letter in LETTERS:
        full=tok.encode(row["prompt"]+" "+letter,add_special_tokens=False)
        if full[:-1]!=ids or len(full)!=len(ids)+1:
            raise ValueError("unstable answer token boundary")
        choices.append(full[-1])
    if len(set(choices))!=4:
        raise ValueError("duplicate choice token")
    return ids,choices


@torch.inference_mode()
def forward(model,ids,layer,delta=None):
    seen=[]
    def hook(_mod,_args,out):
        h=out[0] if isinstance(out,tuple) else out
        seen.append(h[0,-1].detach().clone())
        if delta is not None:
            v=h.clone()
            v[0,-1]+=torch.as_tensor(delta,dtype=v.dtype)
            return (v,*out[1:]) if isinstance(out,tuple) else v
    handle=model.model.layers[layer].register_forward_hook(hook)
    try:
        x=torch.tensor([ids],dtype=torch.long)
        z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    finally:
        handle.remove()
    if len(seen)!=1 or not torch.isfinite(z).all() or not torch.isfinite(seen[0]).all():
        raise ValueError("invalid forward")
    return z.clone(),seen[0].double().numpy()


def score(z,choices,row,norm=0.):
    vals=z[choices]
    label=row["label"]
    others=vals.clone()
    others[label]=-torch.inf
    return dict(prediction=int(vals.argmax()),full_prediction=int(z.argmax()),
                full_correct=int(z.argmax())==choices[label],choice_logits=vals.tolist(),
                margin=float(vals[label]-others.max()),norm=float(norm))


def capture(model,tok,meta,rows):
    hidden,records,queries=[],{},[]
    for row in rows:
        ids,choices=tokenize(tok,row)
        z,h=forward(model,ids,meta["layer"])
        hidden.append(h)
        records[row["id"]]=score(z,choices,row)
        queries.append((ids,choices))
    return np.stack(hidden),records,queries


def verify(root,model,meta):
    if model_id(root)!=meta["source_sha256"] or state(model)!=meta["state_sha256"]:
        raise RuntimeError("source/model state changed")


def run(out):
    torch.set_num_threads(4)
    torch.manual_seed(1203)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t1-v1",status="INCONCLUSIVE",proxy_donor=True,
                gradient_steps=0,weights_written=False,native_compilation=False)
    def save(phase):
        report["phase"]=phase
        write(out/"report.json",report)
        print("TINYLLAMA_T1_PHASE",phase,flush=True)
    try:
        rows=cohort()
        write(out/"manifest.json",rows)
        save("donor")
        root,tok,model,dm=load("donor")
        dh,dr,dq=capture(model,tok,dm,rows)
        verify(root,model,dm)
        report["donor"]=dm
        del root,tok,model,dq
        gc.collect()
        save("recipient")
        root,tok,model,rm=load("recipient")
        rh,rr,rq=capture(model,tok,rm,rows)
        report["recipient"]=rm
        records=dict(donor=dr,base=rr)
        baseline=metric(records,rows)
        da=baseline["donor"]["test"]["accuracy"]
        ba=baseline["base"]["test"]["accuracy"]
        admission=da>=.70 and da-ba>=.20
        report.update(admission=admission,metrics=baseline)
        np.savez_compressed(out/"captures.npz",donor=dh,recipient=rh)
        report["captures_sha256"]=sha(out/"captures.npz")
        if not admission:
            verify(root,model,rm)
            write(out/"records.json",records)
            report.update(status="T1_DONOR_NOT_ADMITTED",source_unchanged=True)
            save("complete")
            print("TINYLLAMA_T1_RESULT",json.dumps(report,sort_keys=True),flush=True)
            return
        save("bridge")
        dc,dp=pca(dh[:128])
        rc,rp=pca(rh[:128])
        x=(dh-dc)@dp
        y=(rh-rc)@rp
        groups=[r["id"] for r in rows]
        binding=dict(source_sha256=dm["source_sha256"],target_sha256=rm["source_sha256"],
                     feature="fit-only PCA32 post-block last query token",layer=rm["layer"],
                     hook="post_block_last_token",visit=0)
        kwargs=dict(groups=groups,train_groups=groups[:128],test_groups=groups[128:],
                    binding=binding,method="ridge",reg_lambda=.01,seed=1203)
        bridge,geo=fit_bridge(x,y,**kwargs)
        rng=np.random.default_rng(1203)
        # Fixed cyclic permutation of fit rows; no test labels used.
        wrong_y=y.copy()
        wrong_y[:128]=np.roll(y[:128],1,axis=0)
        wrong,wrong_geo=fit_bridge(x,wrong_y,**kwargs)
        report["geometry"]=geo
        report["wrong_geometry"]=wrong_geo
        report["bridge_sha256"]=bridge.save(out/"bridge.npz")
        report["wrong_bridge_sha256"]=wrong.save(out/"wrong_bridge.npz")
        np.savez_compressed(out/"pca.npz",source_center=dc,source_basis=dp,target_center=rc,target_basis=rp)
        report["pca_sha256"]=sha(out/"pca.npz")
        mapped=bridge.apply(x[128:],binding=binding)
        wrong_map=wrong.apply(x[128:],binding=binding)
        wrong_donor=bridge.apply(np.roll(x[128:],1,axis=0),binding=binding)
        before=[forward(model,tok.encode(t,add_special_tokens=False),rm["layer"])[0] for t in TEXT]
        for a in ("bridge","mean","wrong_alignment","wrong_donor","random"):
            records[a]={}
        parity=0
        for i,row in enumerate(rows[128:]):
            ids,choices=rq[128+i]
            h=rh[128+i]
            zero,_=forward(model,ids,rm["layer"],np.zeros_like(h))
            base,_=forward(model,ids,rm["layer"])
            if not torch.equal(zero,base):
                raise RuntimeError("zero-delta parity")
            parity+=1
            delta=projected_delta(h,mapped[i],rc,rp)
            norm=float(np.linalg.norm(delta))
            direction=rng.normal(size=RANK)
            rand=direction@rp.T*(norm/np.linalg.norm(direction))
            arms=dict(bridge=delta,mean=projected_delta(h,y[:128].mean(0),rc,rp),
                      wrong_alignment=projected_delta(h,wrong_map[i],rc,rp),
                      wrong_donor=projected_delta(h,wrong_donor[i],rc,rp),random=rand)
            if abs(np.linalg.norm(rand)-norm)>1e-9*max(1.,norm):
                raise RuntimeError("random norm mismatch")
            for arm,change in arms.items():
                z,_=forward(model,ids,rm["layer"],change)
                records[arm][row["id"]]=score(z,choices,row,np.linalg.norm(change))
        after=[forward(model,tok.encode(t,add_special_tokens=False),rm["layer"])[0] for t in TEXT]
        if not all(torch.equal(a,b) for a,b in zip(before,after,strict=True)):
            raise RuntimeError("no-op text parity")
        verify(root,model,rm)
        metrics=metric(records,rows)
        b=metrics["bridge"]["test"]["accuracy"]
        gates={"admission":admission}
        for arm in ("base","mean","wrong_alignment","wrong_donor","random"):
            gates["over_"+arm]=b-metrics[arm]["test"]["accuracy"]>=.10
        gains=sum(records["bridge"][r["id"]]["prediction"]==r["label"] and
                  records["base"][r["id"]]["prediction"]!=r["label"] for r in rows[128:])
        losses=sum(records["bridge"][r["id"]]["prediction"]!=r["label"] and
                   records["base"][r["id"]]["prediction"]==r["label"] for r in rows[128:])
        gates["net_gain"]=gains-losses>=8
        gates["each_form"]=min(metrics["bridge"][f]["accuracy"] for f in ("expr","verbal"))>=.70
        write(out/"records.json",records)
        report.update(status="T1_CAUSAL_BRIDGE_SUPPORTED" if all(gates.values()) else "T1_CAUSAL_BRIDGE_NOT_SUPPORTED",
                      metrics=metrics,gates=gates,gains=gains,losses=losses,
                      zero_parity=parity,text_noop_parity=len(TEXT),source_unchanged=True)
        save("complete")
        print("TINYLLAMA_T1_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path)
    a.add_argument("--self-test",action="store_true")
    args=a.parse_args()
    if args.self_test:
        self_test()
    elif args.out:
        run(args.out.resolve())
    else:
        a.error("provide --out or --self-test")
