"""C2W B5a: offline selective SwiGLU address feasibility, no model intervention."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b

LAYER=20
THRESHOLD=.5
CALIBRATION=("The registered shape of {entity} is",
             "The location assigned to {entity} is")
NEGATIVE=("The listed material for {entity} is",
          "For {entity}, the assigned shape is")
UNKNOWNS=("Varnotek","Belmivak","Duskarin","Nezvorel","Talmuzek")


@torch.inference_mode()
def capture(model,ids,layer=LAYER):
    """Read actual gate/up inputs. No hook changes outputs or arguments."""
    mlp=model.model.layers[layer].mlp
    seen={}
    def hook(name):
        def read(_module,args):
            if name in seen:
                raise RuntimeError("repeated MLP projection")
            seen[name]=args[0][0].detach().cpu().contiguous().clone()
        return read
    h1=mlp.gate_proj.register_forward_pre_hook(hook("gate"))
    h2=mlp.up_proj.register_forward_pre_hook(hook("up"))
    try:
        m.direct(model,ids)
    finally:
        h1.remove()
        h2.remove()
    if set(seen)!={"gate","up"} or not torch.equal(seen["gate"],seen["up"]):
        raise RuntimeError("gate/up input mismatch")
    x=seen["gate"].numpy().astype(np.float64)
    if x.ndim!=2 or len(x)!=len(ids) or not np.isfinite(x).all():
        raise ValueError("invalid input capture")
    return x


def fit_detectors(positive,classes,background,nclasses):
    """Class-balanced two-output ridge per unit, no intercept, FP64."""
    P=np.asarray(positive,dtype=np.float64)
    B=np.asarray(background,dtype=np.float64)
    classes=np.asarray(classes)
    if P.ndim!=2 or B.ndim!=2 or P.shape[1]!=B.shape[1] or not len(B):
        raise ValueError("invalid feature matrices")
    if classes.shape!=(len(P),) or set(classes.tolist())!=set(range(nclasses)):
        raise ValueError("invalid class labels")
    X=np.concatenate((P,B),axis=0)
    if not np.isfinite(X).all():
        raise ValueError("nonfinite features")
    scale=float(np.sqrt(np.mean(np.sum(X*X,axis=1))))
    if not np.isfinite(scale) or scale<=0:
        raise ValueError("zero scale")
    X=X/scale
    G,U,stats=[],[],[]
    for i in range(nclasses):
        mask=np.concatenate((classes==i,np.zeros(len(B),dtype=bool)))
        w=np.where(mask,1./mask.sum(),1./(~mask).sum())
        A=X*np.sqrt(w[:,None])
        target=np.column_stack((np.where(mask,4.,-4.),mask.astype(float)))
        Y=target*np.sqrt(w[:,None])
        gram=A@A.T+.01*np.eye(len(A))
        condition=float(np.linalg.cond(gram))
        if not np.isfinite(condition) or condition>1e8:
            raise ValueError("regularized Gram outside bounds")
        coeff=(A.T@np.linalg.solve(gram,Y))/scale
        if not np.isfinite(coeff).all():
            raise ValueError("nonfinite coefficient")
        G.append(coeff[:,0])
        U.append(coeff[:,1])
        fit=(X*scale)@coeff
        stats.append(dict(unit=i,positive_count=int(mask.sum()),negative_count=int((~mask).sum()),
                          condition=condition,weighted_rmse=np.sqrt(np.sum(w[:,None]*(fit-target)**2,axis=0)/2).tolist(),
                          gate_norm=float(np.linalg.norm(coeff[:,0])),up_norm=float(np.linalg.norm(coeff[:,1]))))
    return np.stack(G),np.stack(U),dict(scale=scale,fit=stats)


def activation(x,G,U):
    g=np.asarray(x)@G.T
    u=np.asarray(x)@U.T
    # Stable SiLU: sigmoid(g)=exp(-logaddexp(0,-g)).
    result=g*np.exp(-np.logaddexp(0.,-g))*u
    if not np.isfinite(result).all():
        raise ValueError("nonfinite hypothetical activation")
    return result


def detail(row,values,expected=None):
    v=np.asarray(values,dtype=np.float64)
    if v.ndim!=2 or not len(v) or not np.isfinite(v).all():
        raise ValueError("invalid activations")
    active=v>=THRESHOLD
    d=dict(id=row["id"],ids=row["ids"],activation=v.tolist(),
           active_indices=[np.flatnonzero(r).tolist() for r in active],
           any_active=bool(active.any()))
    if expected is not None:
        last=v[-1]
        d.update(entity=row["entity"],template=row["template"],expected_unit=expected,
                 top_unit=int(last.argmax()),selective=bool(active[-1,expected] and active[-1].sum()==1),
                 target_activation=float(last[expected]),
                 margin=float(last[expected]-max(np.delete(last,expected))))
    return d


def positive_summary(rows,order):
    if len(rows)!=2*len(order):
        raise ValueError("positive cohort size")
    facts={e:all(r["selective"] for r in rows if r["entity"]==e) for e in order}
    if any(sum(r["entity"]==e for r in rows)!=2 for e in order):
        raise ValueError("positive fact denominator")
    return dict(correct=sum(r["selective"] for r in rows),total=len(rows),facts=sum(facts.values()),
                fact_flags=facts,median_margin=float(np.median([r["margin"] for r in rows])))


def negative_summary(rows):
    if not rows:
        raise ValueError("empty negative cohort")
    n=sum(r["any_active"] for r in rows)
    return dict(active_prompts=n,total=len(rows),rate=n/len(rows))


def cohorts(tok,fixture):
    order=[x[0] for x in m.FACTS]
    def positive(templates):
        return [dict(id=r["id"],entity=r["entity"],template=r["template"],ids=r["inputs"]["bare"])
                for r in fixture if r["template"] in templates]
    def texts(prefix,patterns,entities):
        return [dict(id=f"{prefix}-{i}-{j}",ids=m.encode(tok,"\n"+p.format(entity=e)))
                for i,e in enumerate(entities) for j,p in enumerate(patterns)]
    learning=positive(m.LEARNING)
    dev=positive(("D1","D2"))
    background=[dict(id=f"bg-{i}",ids=m.encode(tok,"\n"+p)) for i,p in enumerate(b.BACKGROUND)]
    calibration=texts("cal",CALIBRATION,order)
    preservation,excluded=b.preservation(tok)
    if len(preservation)!=39:
        raise ValueError("preservation cohort changed")
    negatives=dict(other_relation=texts("relation",NEGATIVE,order),
                   unknown=texts("unknown",(m.TEMPLATES["D1"],m.TEMPLATES["D2"]),UNKNOWNS),
                   preservation=[dict(id=p["id"],ids=p["ids"]) for p in preservation])
    all_rows=learning+dev+background+calibration+sum(negatives.values(),[])
    if len({tuple(r["ids"]) for r in all_rows})!=len(all_rows) or any(not r["ids"] for r in all_rows):
        raise ValueError("duplicate or empty prompt tokens")
    return order,learning,dev,background,calibration,negatives,excluded


def run(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    from engine.repair_patch import model_id

    m.setup()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-b5a-selective-address",status="INCONCLUSIVE",layer=LAYER,
                model=m.MODEL,revision=m.REVISION,dtype="float32",device=args.device,
                torch=str(torch.__version__),transformers=transformers.__version__,
                weights_edited=False,activation_modified=False,gradient_steps=0,
                sealed_scored=False,behavior_certified=False)
    def checkpoint(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(out/"report.json",report)
        print("C2W_B5A_PHASE",phase,flush=True)
    try:
        checkpoint("source")
        path=Path(snapshot_download(m.MODEL,revision=m.REVISION,
                    allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=m.MODEL_SHA:
            raise ValueError("checkpoint fingerprint mismatch")
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        fixture=m.fixture(tok)
        if m.sha(fixture)!=a.FIXTURE_SHA:
            raise ValueError("fixture mismatch")
        order,learning,dev,background,calibration,negatives,excluded=cohorts(tok,fixture)
        manifest=dict(order=order,learning=learning,development=dev,background=background,
                      calibration=calibration,negatives=negatives,excluded=excluded,layer=LAYER,
                      activation_threshold=THRESHOLD,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        m.write(out/"manifest.json",manifest)
        report["manifest_sha256"]=m.sha(manifest)
        checkpoint("load_recipient")
        model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval().to(args.device)
        if model.config.num_hidden_layers!=24 or model.config.model_type!="qwen2" or next(model.parameters()).dtype!=torch.float32:
            raise ValueError("unexpected recipient architecture")
        original=m.state_hash(model)
        checkpoint("capture_fit")
        learn_keys=[capture(model,r["ids"]) for r in learning]
        positive=np.stack([x[-1] for x in learn_keys])
        background_keys=np.concatenate([x[:-1] for x in learn_keys]+
                         [capture(model,r["ids"]) for r in background+calibration],axis=0)
        classes=[order.index(r["entity"]) for r in learning]
        G,U,fit=fit_detectors(positive,classes,background_keys,len(order))
        report["fit"]=fit
        report["rank"]={"positive":int(np.linalg.matrix_rank(positive)),
                        "background":int(np.linalg.matrix_rank(background_keys))}
        checkpoint("diagnostic")
        l=[detail(r,activation(x,G,U),i) for r,x,i in zip(learning,learn_keys,classes)]
        dev_keys=[capture(model,r["ids"]) for r in dev]
        d=[detail(r,activation(x,G,U),order.index(r["entity"])) for r,x in zip(dev,dev_keys)]
        negatives_eval={f:[detail(r,activation(capture(model,r["ids"]),G,U)) for r in rs]
                        for f,rs in negatives.items()}
        negatives_eval["earlier_development"]=[detail({**r,"ids":r["ids"][:-1]},activation(x[:-1],G,U))
                                                for r,x in zip(dev,dev_keys)]
        evaluation=dict(learning=l,development=d,negatives=negatives_eval)
        m.write(out/"evaluation.json",evaluation)
        report["evaluation_sha256"]=m.sha(evaluation)
        report["metrics"]=dict(learning=positive_summary(l,order),development=positive_summary(d,order),
                               negatives={f:negative_summary(rs) for f,rs in negatives_eval.items()})
        stats=report["metrics"]
        gates=dict(learning=stats["learning"]["facts"]>=8,development=stats["development"]["facts"]>=6,
                   **{f:v["rate"]<=.05 for f,v in stats["negatives"].items()})
        report["gates"]=gates
        report["state_sha256_before"]=original
        report["state_sha256_after"]=m.state_hash(model)
        report["state_unchanged"]=report["state_sha256_after"]==original
        report["source_unchanged"]=model_id(path)==m.MODEL_SHA
        if not report["state_unchanged"] or not report["source_unchanged"]:
            raise RuntimeError("read-only state/source mismatch")
        report["status"]="B5A_ADDRESS_SUPPORTED" if all(gates.values()) else "B5A_ADDRESS_NOT_SUPPORTED"
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        checkpoint("complete")
        print("C2W_B5A_METRICS",stats,flush=True)
        print("C2W_B5A_RESULT",report["status"],gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
