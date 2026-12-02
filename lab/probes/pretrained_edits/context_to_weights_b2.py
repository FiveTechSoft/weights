"""C2W B2: portability diagnostic and sequential, query-only virtual residual edits."""
import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b

LAYERS=(16,20,23)
BETAS=(.5,1.)
METHODS=("causal","teacher","wrong_fact","random")
B1_DIGESTS={
    "report.json":"1298d0c52e38f787aed7cff953eddc141eaf6e8887389ed3a9867f23054c5e59",
    "manifest.json":"4267e08612ed86aabcc658f45a903a40bcab2c331b39f8a1bdf2ee0802329e6e",
    "evaluation.json":"de9343c6d5ab237f0067c8e7239bfbe45e3f361f7f18ff4bdc60a3bf9219e2a4",
}


def audit_b1(root):
    files={n:a.read(root/n) for n in B1_DIGESTS}
    if any(m.sha(v)!=B1_DIGESTS[n] for n,v in files.items()):
        raise ValueError("B1 evidence digest mismatch")
    r=files["report.json"]
    if r["status"]!="B1_NOT_SUPPORTED" or not all(r[k] for k in ("source_unchanged","state_unchanged","baseline_restored")):
        raise ValueError("unexpected B1 status")
    return r,files["manifest.json"],files["evaluation.json"]


def entity_index(tok,row):
    question=row["question"]
    entity=row["entity"]
    if question.count(entity)!=1:
        raise ValueError("ambiguous entity span")
    text="\n"+question
    start=text.index(entity)
    end=start+len(entity)
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    if list(enc["input_ids"])!=row["inputs"]["bare"]:
        raise ValueError("entity span tokenization mismatch")
    indices=[i for i,(l,r) in enumerate(enc["offset_mapping"]) if l<end and r>start]
    if not indices:
        raise ValueError("no entity tokens")
    return indices[-1]


@torch.inference_mode()
def capture(model,ids,layer):
    """Measure keys at all tokens and last post-block state under earlier patches."""
    keys,states=[],[]
    block=model.model.layers[layer]
    def pre(_module,args):
        keys.append(args[0][0].detach().cpu().contiguous().clone())
    def post(_module,_args,output):
        h=output[0] if isinstance(output,tuple) else output
        states.append(h[0,-1].detach().cpu().contiguous().clone())
    h1=block.mlp.down_proj.register_forward_pre_hook(pre)
    h2=block.register_forward_hook(post)
    try:
        logits=m.direct(model,ids)
    finally:
        h1.remove()
        h2.remove()
    if len(keys)!=1 or len(states)!=1 or len(keys[0])!=len(ids):
        raise RuntimeError("invalid capture")
    return logits,keys[0],states[0]


@contextmanager
def installed(model,patches):
    """Apply low-rank updates at every token; no parameter mutation or routing."""
    handles=[]
    def hook(F,R):
        def apply(_module,args,output):
            return output+((args[0]@F.T)@R).to(output.dtype)
        return apply
    try:
        for layer,(F,R) in sorted(patches.items()):
            handles.append(model.model.layers[layer].mlp.down_proj.register_forward_hook(hook(F,R)))
        yield
    finally:
        for h in handles:
            h.remove()


def geometry(learning,development,keys,indices,layer,position):
    def get(row):
        x=keys[(row["id"],layer)]
        return x[indices[row["id"]] if position=="entity" else -1].double().numpy()
    X=np.stack([get(r) for r in learning])
    Y=np.stack([get(r) for r in development])
    nx=np.linalg.norm(X,axis=1)
    ny=np.linalg.norm(Y,axis=1)
    if np.any(nx==0) or np.any(ny==0):
        raise ValueError("zero diagnostic key")
    cos=(Y@X.T)/(ny[:,None]*nx[None,:])
    out=[]
    for row,v in zip(development,cos):
        nearest=learning[int(v.argmax())]
        same=np.array([r["entity"]==row["entity"] for r in learning])
        out.append(dict(id=row["id"],nearest=nearest["id"],cosine=float(v.max()),
                        entity_match=nearest["entity"]==row["entity"],
                        color_match=nearest["expected_A"]==row["expected_A"],
                        margin=float(v[same].max()-v[~same].max())))
    return dict(entity_matches=sum(r["entity_match"] for r in out),
                color_matches=sum(r["color_match"] for r in out),rows=out)


@torch.inference_mode()
def oracle(model,ids,delta):
    """Deliberately oracle-routed diagnostic, NEVER a candidate weight patch."""
    value=delta.to(device=m.device(model),dtype=torch.float32)
    def hook(_module,_args,output):
        result=output.clone()
        result[0,-1]+=value
        return result
    h=model.model.layers[20].mlp.down_proj.register_forward_hook(hook)
    try:
        return m.direct(model,ids)
    finally:
        h.remove()


def select(policies):
    valid=[beta for beta in BETAS if policies[str(beta)]["preserve"]["retained"]>=
           .95*policies[str(beta)]["preserve"]["baseline_hits"]]
    return max(valid,key=lambda v:(policies[str(v)]["development"]["facts"],
               policies[str(v)]["development"]["hits"],-v)) if valid else None


def sequential_fit(model,learning,background,desired,beta,layers=LAYERS):
    patches,stats={},{}
    for layer in layers:
        K,B,R=[],[],[]
        with installed(model,patches):
            for row in learning:
                _,x,h=capture(model,row["ids"],layer)
                K.append(x[-1].numpy())
                B.append(x[:-1].numpy())
                R.append((beta*(desired[(row["id"],layer)]-h)).numpy())
            for ids in background:
                _,x,_=capture(model,ids,layer)
                B.append(x.numpy())
        K=np.stack(K).astype(np.float64)
        B=np.concatenate(B,axis=0).astype(np.float64)
        R=np.stack(R).astype(np.float64)
        F,solve=b.dual_map(K,B)
        fit=b.fit_stats(F,R,K,B)
        patches[layer]=(torch.as_tensor(F,device=m.device(model),dtype=torch.float32),
                        torch.as_tensor(R,device=m.device(model),dtype=torch.float32))
        stats[str(layer)]=dict(solve=solve,fit=fit)
    return patches,stats


def run(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import transformers
    from safetensors.torch import load_file
    from engine.repair_patch import model_id

    m.setup()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-b2",status="INCONCLUSIVE",layers=list(LAYERS),
                model=m.MODEL,revision=m.REVISION,dtype="float32",device=args.device,
                torch=str(torch.__version__),transformers=transformers.__version__,
                weights_edited=False,online_only=True,native_oracle_routing=False,
                behavior_certified=False)
    def checkpoint(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(out/"report.json",report)
        print("C2W_B2_PHASE",phase,flush=True)
    try:
        checkpoint("audit")
        root=Path(args.a12_run)
        root34=Path(args.a34_run)
        fixture,old,entries=a.audit_a12(root)
        learn=[r for r in fixture if r["template"] in m.LEARNING]
        dev=[r for r in fixture if r["template"] in a.DIAGNOSTIC]
        a34,signals=b.audit_a34(root34,learn)
        b1,b1manifest,b1eval=audit_b1(Path(args.b1_run))
        report["verified_captures"]=100
        bare,causal,teacher={},{},{}
        for row in learn:
            rid=row["id"]
            prior={arm:a.load_archive(root,entries[(rid,arm)]) for arm in ("bare","A","neutral")}
            cap=load_file(str(root34/"captures"/(rid+"-causal.safetensors")),device="cpu")
            for layer in LAYERS:
                key=f"layer.{layer}.residual"
                bare[(rid,layer)]=prior["bare"][key]
                causal[(rid,layer)]=cap["delta."+key]
                teacher[(rid,layer)]=prior["A"][key]-prior["neutral"][key]
        path=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=m.MODEL_SHA:
            raise ValueError("checkpoint fingerprint mismatch")
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        if m.sha(m.fixture(tok))!=a.FIXTURE_SHA:
            raise ValueError("fixture mismatch")
        preserve,excluded=b.preservation(tok)
        background=[m.encode(tok,"\n"+s) for s in b.BACKGROUND]
        rows=dict(learning=b.target_rows(learn),development=b.target_rows(dev),preserve=preserve)
        if rows!=b1manifest["rows"] or background!=b1manifest["background_ids"] or excluded!=b1manifest["excluded"]:
            raise ValueError("B1 cohort mismatch")
        indices={r["id"]:entity_index(tok,r) for r in learn+dev}
        manifest=dict(rows=rows,entity_indices_diagnostic_only=indices,background_ids=background,
                      layers=list(LAYERS),betas=list(BETAS),methods=list(METHODS),
                      b1_digests=B1_DIGESTS,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        m.write(out/"manifest.json",manifest)
        report["manifest_sha256"]=m.sha(manifest)
        checkpoint("load_recipient")
        model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval().to(args.device)
        original=m.state_hash(model)
        if (model.config.num_hidden_layers!=24 or model.config.model_type!="qwen2"
                or next(model.parameters()).dtype!=torch.float32
                or original!=old["state_sha256_before"] or original!=a34["state_sha256_before"]):
            raise ValueError("fresh state mismatch")
        checkpoint("baseline")
        base={g:b.score_rows(model,r,tok) for g,r in rows.items()}
        if base!=b1eval["base"] or base!={g:b.score_rows(model,r,tok) for g,r in rows.items()}:
            raise RuntimeError("B1 baseline mismatch")
        report["base"]={g:b.summarize(rows[g],v,v) for g,v in base.items()}
        if report["base"]["preserve"]["hits"]<20:
            raise ValueError("insufficient preservation baseline")
        evaluation=dict(base=base,oracle={},policies={})
        checkpoint("geometry")
        keys={}
        for row in learn+dev:
            for layer in LAYERS:
                _,x,h=capture(model,row["inputs"]["bare"],layer)
                keys[(row["id"],layer)]=x
                if row["template"] in m.LEARNING:
                    entry=entries[(row["id"],"bare")]["tensors"]
                    if (m.tensor_sha(x[-1])!=entry[f"layer.{layer}.mlp_key"]["sha256"]
                            or m.tensor_sha(h)!=entry[f"layer.{layer}.residual"]["sha256"]):
                        raise RuntimeError("bare state differs from A12")
        report["geometry"]={str(l):{p:geometry(learn,dev,keys,indices,l,p) for p in ("final","entity")} for l in LAYERS}
        del keys
        checkpoint("oracle_portability")
        report["oracle"]={}
        order=[x[0] for x in m.FACTS]
        for kind in ("causal","teacher_residual"):
            values={e:torch.stack([signals[r["id"]][kind] for r in learn if r["entity"]==e]).mean(0) for e in order}
            for wrong in (False,True):
                name=kind+("_wrong" if wrong else "")
                scored=[]
                for row in rows["development"]:
                    e=row["entity"]
                    source=order[(order.index(e)+1)%len(order)] if wrong else e
                    logits=oracle(model,row["ids"],values[source])
                    scored.append(dict(id=row["id"],**m.metrics(logits,row["label"],tok),logits_sha256=m.tensor_sha(logits)))
                evaluation["oracle"][name]=scored
                report["oracle"][name]=b.summarize(rows["development"],scored,base["development"])
        m.write(out/"evaluation.json",evaluation)
        checkpoint("oracle_complete")
        print("C2W_B2_ORACLE",{k:(v["hits"],v["facts"]) for k,v in report["oracle"].items()},flush=True)
        wrong={}
        random={}
        for layer in LAYERS:
            rng=np.random.default_rng(m.SEED+layer)
            for row in learn:
                rid=row["id"]
                source=order[(order.index(row["entity"])+1)%len(order)]
                peer=next(r for r in learn if r["entity"]==source and r["template"]==row["template"])
                if peer["expected_A"]==row["expected_A"]:
                    raise ValueError("wrong-fact color collision")
                wrong[(rid,layer)]=causal[(peer["id"],layer)]
                v=rng.normal(size=causal[(rid,layer)].shape)
                random[(rid,layer)]=torch.from_numpy(v*(float(causal[(rid,layer)].norm())/np.linalg.norm(v))).float()
        deltas=dict(causal=causal,teacher=teacher,wrong_fact=wrong,random=random)
        report["policies"],report["selected"],report["fit"]={},{},{}
        for kind in METHODS:
            checkpoint("fit_"+kind)
            desired={k:bare[k]+v for k,v in deltas[kind].items()}
            summaries={}
            evaluation["policies"][kind]={}
            report["fit"][kind]={}
            for beta in BETAS:
                patches,fit=sequential_fit(model,rows["learning"],background,desired,beta)
                report["fit"][kind][str(beta)]=fit
                with installed(model,patches):
                    scored={g:b.score_rows(model,r,tok) for g,r in rows.items()}
                del patches
                evaluation["policies"][kind][str(beta)]=scored
                summaries[str(beta)]={g:b.summarize(rows[g],v,base[g]) for g,v in scored.items()}
                m.write(out/"evaluation.json",evaluation)
            report["policies"][kind]=summaries
            report["selected"][kind]=select(summaries)
            checkpoint("complete_"+kind)
            print("C2W_B2_POLICY",kind,report["selected"][kind],summaries,flush=True)
        def chosen(kind):
            beta=report["selected"][kind]
            return report["base"] if beta is None else report["policies"][kind][str(beta)]
        report["results"]={}
        for kind in ("causal","teacher"):
            q=chosen(kind)
            gates=dict(nonzero=report["selected"][kind] is not None,learning=q["learning"]["facts"]>=8,
                wrong_fact=q["learning"]["facts"]-chosen("wrong_fact")["learning"]["facts"]>=4,
                random=q["learning"]["facts"]-chosen("random")["learning"]["facts"]>=4,
                development=q["development"]["facts"]>=6,
                margin=q["development"]["median_margin_delta"]>0,
                preservation=q["preserve"]["baseline_hits"]>=20 and q["preserve"]["retained"]>=.95*q["preserve"]["baseline_hits"])
            if kind=="causal":
                gates["preserve_vs_B1"]=q["preserve"]["retained"]>=b1["results"]["causal"]["metrics"]["preserve"]["retained"]
            report["results"][kind]=dict(supported=all(gates.values()),gates=gates,beta=report["selected"][kind],metrics=q)
        restored={g:b.score_rows(model,r,tok) for g,r in rows.items()}
        evaluation["restored"]=restored
        m.write(out/"evaluation.json",evaluation)
        report["baseline_restored"]=restored==base
        report["source_unchanged"]=model_id(path)==m.MODEL_SHA
        report["state_unchanged"]=m.state_hash(model)==original
        if not all(report[k] for k in ("baseline_restored","source_unchanged","state_unchanged")):
            raise RuntimeError("restoration mismatch")
        report["status"]="B2_CAUSAL_SUPPORTED" if report["results"]["causal"]["supported"] else (
            "B2_TEACHER_ONLY_SUPPORTED" if report["results"]["teacher"]["supported"] else "B2_NOT_SUPPORTED")
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        checkpoint("complete")
        print("C2W_B2_RESULT",report["status"],report["results"],flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a12-run",required=True)
    parser.add_argument("--a34-run",required=True)
    parser.add_argument("--b1-run",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
