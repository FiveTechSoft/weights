"""C2W B1: query-dependent virtual down_proj update, no context at inference.

All-token hook implements W(x)+alpha*D(x); no model parameter is modified.
The cold-load holdout H1-H4 is never scored.
"""
import argparse
import hashlib
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a

LAYER=20
ALPHAS=(.25,.5,1.)
A34_DIGESTS={
    "causal_manifest.json":"e7c5ad294078d3b376991cbdec0a42d6ee1ca8042aae0e851df32de9bbef878d",
    "diagnostic.json":"2ead9f8062e091dbcf91d190e41a6416d39bc32402babe66e21c71426358036d",
    "learning_diagnostics.json":"a80cd4fc4a1bb8cdd14501096744111a4183a8f9fd3354f04a202a91fc29232e",
    "report.json":"ecd498e89fd41ad095f28330e589fc5ce597e842d016c1a2d8bc72a6f3f7bfb6",
    "selection.json":"7919cebb98a66653c2641825e04488d48f14bd8ef54f968a46f96d06e3faa08a",
}
BACKGROUND=(
    "The sun rises in the east.","A bird can fly in the sky.","The moon shines at night.",
    "A book contains many pages.","The river flows into the sea.","Plants need water to grow.",
    "A chair has four legs.","A train travels on rails.","Snow falls in winter.",
    "The ocean contains salt water.","People sleep at night.","A clock tells the time.",
    "An apple grows on a tree.","A dog has four legs.","The earth orbits the sun.",
    "A triangle has three sides.","A week has seven days.","A piano has keys.",
    "The door is made of wood.","A farmer grows food.",
)
CAPITALS=(
    ("France","Paris"),("Italy","Rome"),("Germany","Berlin"),("Spain","Madrid"),
    ("Japan","Tokyo"),("China","Beijing"),("Russia","Moscow"),("Greece","Athens"),
    ("Portugal","Lisbon"),("Egypt","Cairo"),("Austria","Vienna"),("Norway","Oslo"),
    ("Sweden","Stockholm"),("Finland","Helsinki"),("Denmark","Copenhagen"),
    ("Poland","Warsaw"),("Ireland","Dublin"),("Canada","Ottawa"),("Australia","Canberra"),
    ("Brazil","Brasilia"),
)
OPPOSITES=(
    ("hot","cold"),("day","night"),("up","down"),("left","right"),("black","white"),
    ("big","small"),("fast","slow"),("old","new"),("yes","no"),("open","closed"),
    ("true","false"),("full","empty"),("hard","soft"),("happy","sad"),("wet","dry"),
    ("light","dark"),("early","late"),("rich","poor"),("tall","short"),("high","low"),
)
METHODS=("causal","teacher_residual","teacher_attention","wrong_fact","random","logit")


def preservation(tok):
    pairs=[(f"The capital of {c} is",v) for c,v in CAPITALS]+[
        (f"The opposite of {c} is",v) for c,v in OPPOSITES]
    rows,excluded=[],[]
    for i,(prompt,answer) in enumerate(pairs):
        ids=m.encode(tok,"\n"+prompt)
        full=m.encode(tok,"\n"+prompt+" "+answer)
        if len(full)!=len(ids)+1 or full[:-1]!=ids:
            excluded.append(dict(id=f"P{i}",prompt=prompt,answer=answer,reason="non-single-token completion"))
            continue
        rows.append(dict(id=f"P{i}",ids=ids,label=full[-1],prompt=prompt,answer=answer))
    return rows,excluded


def audit_a34(root,learn):
    from safetensors.torch import load_file
    files={n:a.read(root/n) for n in A34_DIGESTS}
    if any(m.sha(v)!=A34_DIGESTS[n] for n,v in files.items()):
        raise ValueError("A34 canonical evidence mismatch")
    report=files["report.json"]
    if (report["status"]!="A3_SUPPORTED_A4_CAPTURED" or report["selected_band"]!="late"
            or not report["source_unchanged"] or not report["state_unchanged"]):
        raise ValueError("A34 gate missing")
    entries=files["causal_manifest.json"]
    if len(entries)!=20 or {e["id"] for e in entries}!={r["id"] for r in learn}:
        raise ValueError("A34 capture identity mismatch")
    selected={}
    for e in entries:
        name=e["id"]+"-causal.safetensors"
        if e["file"]!=name:
            raise ValueError("invalid causal filename")
        path=root/"captures"/name
        raw=path.read_bytes()
        if len(raw)!=e["bytes"] or hashlib.sha256(raw).hexdigest()!=e["file_sha256"]:
            raise ValueError("causal file hash mismatch")
        t=load_file(str(path),device="cpu")
        if len(t)!=432 or set(t)!=set(e["tensors"]):
            raise ValueError("causal tensor layout mismatch")
        for k,v in t.items():
            meta=e["tensors"][k]
            if (list(v.shape)!=meta["shape"] or str(v.dtype)!=meta["dtype"]
                    or v.numel()*v.element_size()!=meta["bytes"] or m.tensor_sha(v)!=meta["sha256"]
                    or not torch.isfinite(v).all()):
                raise ValueError("causal tensor hash/layout mismatch")
        selected[e["id"]]={kind:t[key].clone() for kind,key in (
            ("causal",f"delta.layer.{LAYER}.attention"),
            ("teacher_residual",f"teacher_delta.layer.{LAYER}.residual"),
            ("teacher_attention",f"teacher_delta.layer.{LAYER}.attention"))}
    return report,selected


def dual_map(keys,background):
    """Rows are observations; return F with shape n_learning x key_dim.

    D = targets.T @ F, with targets rows indexed identically to keys.
    Z = [K; sqrt(2)*B] and F = E.T @ (Z Z.T + mu I)^-1 @ Z.
    """
    K=np.asarray(keys,dtype=np.float64)
    B=np.asarray(background,dtype=np.float64)
    if K.ndim!=2 or B.ndim!=2 or K.shape[1]!=B.shape[1] or not len(K) or not len(B):
        raise ValueError("invalid key/background dimensions")
    if not np.isfinite(K).all() or not np.isfinite(B).all():
        raise ValueError("nonfinite keys")
    mu=.01*float(np.mean(np.sum(K*K,axis=1)))
    if not np.isfinite(mu) or mu<=0:
        raise ValueError("degenerate keys")
    Z=np.concatenate([K,np.sqrt(2.)*B],axis=0)
    A=Z@Z.T+mu*np.eye(len(Z))
    E=np.eye(len(Z),len(K))
    F=np.linalg.solve(A,E).T@Z
    if not np.isfinite(F).all():
        raise ValueError("nonfinite dual solution")
    return F,dict(mu=mu,condition=float(np.linalg.cond(A)),rank_bound=len(K),
                  key_dim=K.shape[1],learning_keys=len(K),background_keys=len(B))


def fit_stats(F,targets,keys,background):
    R=np.asarray(targets,dtype=np.float64)
    if R.ndim!=2 or len(R)!=len(F) or not np.isfinite(R).all():
        raise ValueError("invalid targets")
    pred=(keys@F.T)@R
    bg=(background@F.T)@R
    den=np.linalg.norm(R)
    if den<=0:
        raise ValueError("zero target signal")
    gram_r=R@R.T
    gram_f=F@F.T
    return dict(relative_fit_error=float(np.linalg.norm(pred-R)/den),
                background_rms=float(np.linalg.norm(bg)/np.sqrt(len(bg))),
                target_rms=float(den/np.sqrt(len(R))),
                delta_frobenius=float(np.sqrt(max(0.,np.sum(gram_r*gram_f)))))


@torch.inference_mode()
def key_capture(model,ids,layer=LAYER):
    keys=[]
    def hook(_module,args):
        keys.append(args[0][0].detach().cpu().contiguous().clone())
    handle=model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook)
    try:
        logits=m.direct(model,ids)
    finally:
        handle.remove()
    if len(keys)!=1 or len(keys[0])!=len(ids):
        raise RuntimeError("key capture length mismatch")
    return logits,keys[0]


@torch.inference_mode()
def virtual_score(model,ids,F,R,alpha,logit_only=False,layer=LAYER):
    """R has learning rows, F maps keys to those coefficients. No external routing."""
    if not 0<=alpha<=1:
        raise ValueError("invalid strength")
    keys=[]
    module=model.model.layers[layer].mlp.down_proj
    def hook(_module,args,output):
        x=args[0]
        if logit_only:
            keys.append(x[0,-1])
            return None
        return output+alpha*((x@F.T)@R).to(output.dtype)
    handle=module.register_forward_hook(hook)
    try:
        logits=m.direct(model,ids)
    finally:
        handle.remove()
    if logit_only:
        if len(keys)!=1:
            raise RuntimeError("logit diagnostic key mismatch")
        logits=logits+alpha*((keys[0]@F.T)@R)
    return logits


def score_rows(model,rows,tok,F=None,R=None,alpha=0.,logit_only=False):
    result=[]
    for row in rows:
        logits=m.direct(model,row["ids"]) if F is None else virtual_score(model,row["ids"],F,R,alpha,logit_only)
        result.append(dict(id=row["id"],**m.metrics(logits,row["label"],tok),logits_sha256=m.tensor_sha(logits)))
    return result


def target_rows(rows):
    return [dict(id=r["id"],entity=r["entity"],template=r["template"],ids=r["inputs"]["bare"],
                 label=r["labels"][r["expected_A"]]) for r in rows]


def fact_hits(rows,scored):
    if len(rows)!=20 or len(scored)!=20:
        raise ValueError("expected 20 target questions")
    by={}
    for row,res in zip(rows,scored):
        if row["id"]!=res["id"]:
            raise ValueError("target score identity mismatch")
        by.setdefault(row["entity"],[]).append(res["correct"])
    if len(by)!=10 or any(len(v)!=2 for v in by.values()):
        raise ValueError("expected two templates per entity")
    return sum(all(v) for v in by.values())


def summarize(rows,scored,base):
    if not len(rows)==len(scored)==len(base) or any(r["id"]!=x["id"] or x["id"]!=y["id"]
                                                      for r,x,y in zip(rows,scored,base)):
        raise ValueError("score identity mismatch")
    retained=sum(x["correct"] and y["correct"] for x,y in zip(scored,base))
    prior=sum(x["correct"] for x in base)
    ranks=[x["rank"] for x in scored]
    result=dict(hits=sum(x["correct"] for x in scored),total=len(scored),baseline_hits=prior,retained=retained,
                lost=prior-retained,gained=sum(x["correct"] and not y["correct"] for x,y in zip(scored,base)),
                median_margin_delta=statistics.median(x["margin"]-y["margin"] for x,y in zip(scored,base)),
                improved_rank=sum(x["rank"]<y["rank"] for x,y in zip(scored,base)),
                unchanged_rank=sum(x["rank"]==y["rank"] for x,y in zip(scored,base)),
                worsened_rank=sum(x["rank"]>y["rank"] for x,y in zip(scored,base)),
                mrr=float(np.mean(1./np.asarray(ranks))),topk={str(k):sum(v<=k for v in ranks) for k in (1,3,5,10,50)})
    if "entity" in rows[0]:
        result["facts"]=fact_hits(rows,scored)
    return result


def select_policy(policies):
    valid=[alpha for alpha in ALPHAS if policies[str(alpha)]["preserve"]["retained"]>=
           .95*policies[str(alpha)]["preserve"]["baseline_hits"]]
    return max(valid,key=lambda alpha:(policies[str(alpha)]["development"]["facts"],
                   policies[str(alpha)]["development"]["hits"],-alpha)) if valid else None


def run(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import transformers
    from engine.repair_patch import model_id

    m.setup()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-b1",status="INCONCLUSIVE",layer=LAYER,model=m.MODEL,revision=m.REVISION,
                dtype="float32",device=args.device,torch=str(torch.__version__),transformers=transformers.__version__,
                weights_edited=False,online_only=True,oracle_routing=False,behavior_certified=False)
    def checkpoint(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(out/"report.json",report)
        print("C2W_B1_PHASE",phase,flush=True)
    try:
        checkpoint("audit")
        root=Path(args.a12_run)
        fixture,old,entries=a.audit_a12(root)
        learn=[r for r in fixture if r["template"] in m.LEARNING]
        dev=[r for r in fixture if r["template"] in a.DIAGNOSTIC]
        a34,signals=audit_a34(Path(args.a34_run),learn)
        report.update(verified_a12_captures=80,verified_a34_captures=20)
        path=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=m.MODEL_SHA:
            raise ValueError("checkpoint fingerprint mismatch")
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        if m.sha(m.fixture(tok))!=a.FIXTURE_SHA:
            raise ValueError("fixture mismatch")
        preservation_rows,excluded=preservation(tok)
        background_ids=[m.encode(tok,"\n"+s) for s in BACKGROUND]
        rows=dict(learning=target_rows(learn),development=target_rows(dev),preserve=preservation_rows)
        manifest=dict(rows=rows,excluded=excluded,background_ids=background_ids,background_texts=list(BACKGROUND),
                      alphas=list(ALPHAS),layer=LAYER,methods=list(METHODS),a12_manifest=a.MANIFEST_SHA,
                      a34_digests=A34_DIGESTS,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        m.write(out/"manifest.json",manifest)
        report["manifest_sha256"]=m.sha(manifest)
        if len(preservation_rows)<35:
            raise ValueError("fewer than 35 valid preservation pairs")
        checkpoint("load_recipient")
        model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval().to(args.device)
        original=m.state_hash(model)
        if (model.config.num_hidden_layers!=24 or model.config.model_type!="qwen2"
                or next(model.parameters()).dtype!=torch.float32
                or original!=old["state_sha256_before"] or original!=a34["state_sha256_before"]):
            raise ValueError("fresh state mismatch")
        checkpoint("baseline")
        base={g:score_rows(model,r,tok) for g,r in rows.items()}
        if base!={g:score_rows(model,r,tok) for g,r in rows.items()}:
            raise RuntimeError("baseline repetition mismatch")
        m.write(out/"evaluation.json",dict(base=base))
        report["base"]={g:summarize(rows[g],v,v) for g,v in base.items()}
        if report["base"]["preserve"]["hits"]<20:
            raise ValueError("fewer than 20 correct preservation anchors")
        checkpoint("fit_keys")
        keys,background=[],[]
        for row in learn:
            logits,x=key_capture(model,row["inputs"]["bare"])
            expected=entries[(row["id"],"bare")]["tensors"][f"layer.{LAYER}.mlp_key"]["sha256"]
            if m.tensor_sha(x[-1])!=expected:
                raise ValueError("bare key differs from A12 capture")
            recorded=next(v for v in base["learning"] if v["id"]==row["id"])
            if m.tensor_sha(logits)!=recorded["logits_sha256"]:
                raise RuntimeError("key capture changed baseline")
            keys.append(x[-1].numpy())
            background.append(x[:-1].numpy())
        for ids in background_ids:
            _,x=key_capture(model,ids)
            background.append(x.numpy())
        K=np.stack(keys).astype(np.float64)
        B=np.concatenate(background,axis=0).astype(np.float64)
        F,solve=dual_map(K,B)
        report["solve"]=solve
        targets={kind:np.stack([signals[r["id"]][kind].numpy() for r in learn]).astype(np.float64)
                 for kind in ("causal","teacher_residual","teacher_attention")}
        perm=[]
        for row in learn:
            index=next(i for i,f in enumerate(m.FACTS) if f[0]==row["entity"])
            swapped=m.FACTS[(index+1)%10]
            if swapped[1]==row["expected_A"]:
                raise ValueError("wrong-fact control shares target color")
            perm.append(next(i for i,r in enumerate(learn) if r["entity"]==swapped[0] and r["template"]==row["template"]))
        targets["wrong_fact"]=targets["causal"][perm]
        rng=np.random.default_rng(m.SEED)
        random=rng.normal(size=targets["causal"].shape)
        targets["random"]=random*(np.linalg.norm(targets["causal"],axis=1)/np.linalg.norm(random,axis=1))[:,None]
        targets["logit"]=np.stack([(m.direct(model,r["inputs"]["A"])-m.direct(model,r["inputs"]["neutral"])).cpu().numpy()
                                   for r in learn]).astype(np.float64)
        Ft=torch.as_tensor(F,device=m.device(model),dtype=torch.float32)
        report["fit"]={kind:fit_stats(F,R,K,B) for kind,R in targets.items()}
        report["permutation"]=[learn[i]["id"] for i in perm]
        evaluations=dict(base=base,policies={})
        report["policies"]={}
        report["selected"]={}
        for kind in METHODS:
            Rt=torch.as_tensor(targets[kind],device=m.device(model),dtype=torch.float32)
            scores={}
            evaluations["policies"][kind]={}
            checkpoint("evaluate_"+kind)
            for alpha in ALPHAS:
                arms={g:score_rows(model,r,tok,Ft,Rt,alpha,kind=="logit") for g,r in rows.items()}
                evaluations["policies"][kind][str(alpha)]=arms
                scores[str(alpha)]={g:summarize(rows[g],v,base[g]) for g,v in arms.items()}
                m.write(out/"evaluation.json",evaluations)
            report["policies"][kind]=scores
            report["selected"][kind]=select_policy(scores)
            checkpoint("complete_"+kind)
            print("C2W_B1_POLICY",kind,report["selected"][kind],scores,flush=True)
            del Rt
        restored={g:score_rows(model,r,tok) for g,r in rows.items()}
        evaluations["restored"]=restored
        m.write(out/"evaluation.json",evaluations)
        report["baseline_restored"]=restored==base
        report["source_unchanged"]=model_id(path)==m.MODEL_SHA
        report["state_unchanged"]=m.state_hash(model)==original
        if not all(report[k] for k in ("baseline_restored","source_unchanged","state_unchanged")):
            raise RuntimeError("source/state or restored baseline mismatch")
        def chosen(kind):
            alpha=report["selected"][kind]
            return report["base"] if alpha is None else report["policies"][kind][str(alpha)]
        results={}
        for kind in ("causal","teacher_residual","teacher_attention"):
            q=chosen(kind)
            gates=dict(nonzero=report["selected"][kind] is not None,learning=q["learning"]["facts"]>=8,
                wrong_fact=q["learning"]["facts"]-chosen("wrong_fact")["learning"]["facts"]>=4,
                random=q["learning"]["facts"]-chosen("random")["learning"]["facts"]>=4,
                development=q["development"]["facts"]>=6,
                margin=q["development"]["median_margin_delta"]>0,
                preservation=q["preserve"]["baseline_hits"]>=20 and q["preserve"]["retained"]>=.95*q["preserve"]["baseline_hits"])
            results[kind]=dict(supported=all(gates.values()),gates=gates,selected=report["selected"][kind],metrics=q)
        report["results"]=results
        report["status"]="B1_CAUSAL_SUPPORTED" if results["causal"]["supported"] else (
            "B1_TEACHER_ONLY_SUPPORTED" if any(results[k]["supported"] for k in ("teacher_residual","teacher_attention"))
            else "B1_NOT_SUPPORTED")
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        checkpoint("complete")
        print("C2W_B1_RESULT",report["status"],results,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a12-run",required=True)
    parser.add_argument("--a34-run",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
