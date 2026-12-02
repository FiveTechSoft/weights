"""T1: actual FP32 candidate weights, measured utility and preservation KL."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from engine import balanced_governance as bg
from engine.repair_patch import model_id

MODEL="Qwen/Qwen2.5-0.5B"
REVISION="060db6499f32faf8b98477b0a26969ef7d8b9987"
SOURCE="584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
LAYER=20
DOSES=(0.,.1,.2,.35,.5,1.)
MATH=(("2 + 3 =","5","Adding two and three gives five."),
      ("4 + 2 =","6","The sum of four and two is six."),
      ("8 - 3 =","5","Subtracting three from eight gives five."),
      ("3 * 3 =","9","Multiplying three by three yields nine."),
      ("6 / 2 =","3","Dividing six by two gives three."),
      ("7 - 3 =","4","The difference between seven and three is four."))
CODE=(("Implement identity in Python:","def identity(x): return x","Return the argument."),
      ("Implement addition in Python:","def add(a,b): return a+b","Add the arguments."),
      ("Implement square in Python:","def square(x): return x*x","Multiply by itself."),
      ("Implement negation in Python:","def neg(x): return -x","Negate the value."),
      ("Implement length in Python:","def length(x): return len(x)","Return the length."),
      ("Implement absolute value in Python:","def absolute(x): return abs(x)","Return the absolute value."))
CALIB=("The sky is","A short example of a function","The result of adding",
       "In the morning we","A sequence of integers","The capital city",
       "An ordinary sentence about music","Python lists are","A recipe for bread",
       "An example of subtraction","The answer to this question","A brief explanation of gravity")
DEV=(("1 + 6 =",7),("3 + 5 =",8),("9 - 2 =",7),("6 - 4 =",2),
     ("2 * 4 =",8),("4 * 1 =",4),("8 / 2 =",4),("9 / 3 =",3))
HOLD=(("2 + 6 =",8),("1 + 4 =",5),("9 - 6 =",3),("7 - 2 =",5),
      ("2 * 3 =",6),("1 * 7 =",7),("6 / 3 =",2),("8 / 4 =",2))
PDEV=("def double(x):\n    return","def first(xs):\n    return",
      "for i in range(3):\n    print(","import math\nmath.sqrt(",
      "The capital of France is","Water freezes at","The largest planet is","The opposite of hot is")
PHOLD=("def cube(x):\n    return","def last(xs):\n    return",
       "for n in range(5):\n    print(","import os\nos.path.",
       "The capital of Italy is","The Sun is a","The color of grass is","The opposite of up is")


def state_hash(model):
    h=hashlib.sha256()
    for name,p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def write(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def fit_u(keys):
    k=np.asarray(keys,dtype=np.float64)
    lam=.01*np.mean(np.sum(k*k,axis=1))
    if not np.isfinite(k).all() or lam<=0:
        raise ValueError("invalid calibration keys")
    g=k@k.T+lam*np.eye(len(k))
    u=k.T@np.linalg.solve(g,np.ones(len(k)))
    if not np.isfinite(u).all():
        raise ValueError("nonfinite ridge result")
    return u,dict(lambda_=float(lam),condition=float(np.linalg.cond(g)),
                  calibration_rmse=float(np.sqrt(np.mean((k@u-1)**2))))


def main(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",model=MODEL,revision=REVISION,layer=LAYER,
                gradient_steps=0,model_files_written=False,doses=DOSES)
    try:
        root=Path(snapshot_download(MODEL,revision=REVISION,
                 allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=SOURCE:
            raise ValueError("source fingerprint")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        original=state_hash(model)
        block=model.model.layers[LAYER]
        weight=block.mlp.down_proj.weight
        if weight.dtype!=torch.float32:
            raise ValueError("weight dtype")
        saved=weight.detach().clone()
        def encode(t):
            return tok.encode(t,add_special_tokens=False)
        def label_rows(rows):
            result=[]
            for q,a in rows:
                ids=encode(q)
                answer=encode(q+" "+str(a))
                if len(answer)<=len(ids) or answer[:len(ids)]!=ids:
                    raise ValueError("answer continuation boundary mismatch: "+q)
                result.append((ids,answer[len(ids):]))
            return result
        @torch.inference_mode()
        def forward(ids):
            return model(input_ids=torch.tensor([ids]),use_cache=False).logits[0,-1].detach().cpu().numpy().copy()
        def capture(ids,where):
            data=[]
            if where=="residual":
                def hook(_m,_a,o):
                    x=o[0] if isinstance(o,tuple) else o
                    data.append(x[0,-1].detach().double().cpu().numpy().copy())
                handle=block.register_forward_hook(hook)
            else:
                def hook(_m,a):
                    data.append(a[0][0,-1].detach().double().cpu().numpy().copy())
                handle=block.mlp.down_proj.register_forward_pre_hook(hook)
            try:
                forward(ids)
            finally:
                handle.remove()
            if len(data)!=1:
                raise RuntimeError("capture count")
            return data[0]
        def contrast(rows):
            return np.mean([capture(encode(q+" "+pos),"residual")-
                            capture(encode(q+" "+neg),"residual") for q,pos,neg in rows],axis=0)
        dev,hold=label_rows(DEV),label_rows(HOLD)
        pdev,phold=[encode(q) for q in PDEV],[encode(q) for q in PHOLD]
        all_queries=[ids for ids,_ in dev+hold]+pdev+phold+[encode(q) for q in CALIB]
        if len(set(map(tuple,all_queries)))!=len(all_queries):
            raise ValueError("cohort overlap")
        d,p=contrast(MATH),contrast(CODE)
        balanced,geometry=bg.project(d,p[None,:])
        random=np.random.default_rng(2026).normal(size=d.shape)
        random*=np.linalg.norm(balanced.astype(np.float64))/np.linalg.norm(random)
        u,fit=fit_u([capture(encode(q),"key") for q in CALIB])
        report.update(geometry=geometry,ridge=fit,source_sha256=SOURCE,base_state_sha256=original)
        def logits(rows):
            return np.stack([forward(x) for x in rows])
        def sequence_logits(rows):
            return [[forward(ids+target[:i]) for i in range(len(target))]
                    for ids,target in rows]
        def objective(raw,rows):
            records=[]
            for values,(_,target) in zip(raw,rows,strict=True):
                x=np.stack(values)
                if len(x)!=len(target):
                    raise ValueError("sequence scoring mismatch")
                lp=bg.logsoftmax(x)
                scores=lp[np.arange(len(target)),target]
                predictions=x.argmax(-1).tolist()
                records.append(dict(target=target,prediction=predictions,
                                    logprob=float(scores.sum()),correct=predictions==target))
            return dict(utility=float(np.mean([r["logprob"] for r in records])),
                        hits=sum(r["correct"] for r in records),total=len(records),rows=records)
        base_dev=sequence_logits(dev)
        base_pdev=logits(pdev)
        base_hold=sequence_logits(hold)
        base_phold=logits(phold)
        report["answer_token_lengths"]={"dev":[len(y) for _,y in dev],"holdout":[len(y) for _,y in hold]}
        def write_candidate(v,alpha):
            with torch.no_grad():
                delta=torch.from_numpy(alpha*np.outer(v,u))
                weight.copy_((saved.double()+delta).float())
                ratio=float((weight.double()-saved.double()).norm()/saved.double().norm())
            return ratio
        def restore():
            with torch.no_grad():
                weight.copy_(saved)
        result={}
        selections={}
        for name,v in (("original",d),("balanced",balanced.astype(np.float64)),("random",random)):
            edited=[]
            utilities=[]
            ratios=[]
            dev_metrics=[]
            for alpha in DOSES:
                ratio=write_candidate(v,alpha)
                try:
                    score=objective(sequence_logits(dev),dev)
                    pres=logits(pdev)
                    edited.append(pres)
                    utilities.append(score["utility"])
                    ratios.append([ratio])
                    dev_metrics.append(score)
                finally:
                    restore()
                print("TIKUN_T1_DOSE",name,alpha,score,"ratio",ratio,flush=True)
            file=output/f"{name}.npz"
            np.savez_compressed(file,base=base_pdev,edited=np.stack(edited),
                doses=np.array(DOSES)[:,None],utility=np.array(utilities),norm_ratios=np.array(ratios))
            selection=bg.dose_report(file,.04,.02)
            result[name]=dict(selection=selection,dev_metrics=dev_metrics)
            selections[name]=selection["selected"]["doses"][0]
        write(output/"frozen_selection.json",selections)
        report["baseline"]=dict(dev=objective(base_dev,dev),holdout=objective(base_hold,hold))
        for name,v in (("original",d),("balanced",balanced.astype(np.float64)),("random",random)):
            ratio=write_candidate(v,selections[name])
            try:
                score=objective(sequence_logits(hold),hold)
                pres=logits(phold)
                lp,lq=bg.logsoftmax(base_phold),bg.logsoftmax(pres)
                kl=np.maximum(np.sum(np.exp(lp)*(lp-lq),axis=-1),0)
                score.update(max_kl=float(kl.max()),mean_kl=float(kl.mean()),kl_rows=kl.tolist(),
                             preserved_top1=int(np.sum(pres.argmax(-1)==base_phold.argmax(-1))),
                             norm_ratio=ratio)
                result[name]["holdout"]=score
            finally:
                restore()
        if state_hash(model)!=original or model_id(root)!=SOURCE:
            raise RuntimeError("source or weights not restored")
        for rows,expected in ((pdev,base_pdev),(phold,base_phold)):
            if not np.array_equal(logits(rows),expected):
                raise RuntimeError("preservation logits not restored")
        for rows,expected in ((dev,base_dev),(hold,base_hold)):
            if any(not np.array_equal(np.stack(a),np.stack(b))
                   for a,b in zip(sequence_logits(rows),expected,strict=True)):
                raise RuntimeError("answer sequence logits not restored")
        b=result["balanced"]
        h=b["holdout"]
        gates=dict(nonzero=selections["balanced"]>0,
                   dev=b["selection"]["improves_measured_utility"],
                   holdout=h["utility"]>report["baseline"]["holdout"]["utility"],
                   kl=h["max_kl"]<=.04,preserve=h["preserved_top1"]==8,
                   random_control=h["utility"]>=result["random"]["holdout"]["utility"])
        report.update(status="T1_SUPPORTED" if all(gates.values()) else "T1_NOT_SUPPORTED",
                      results=result,gates=gates,weights_restored=True,baseline_exact=True)
        write(output/"report.json",report)
        print("TIKUN_T1_RESULT",json.dumps(dict(status=report["status"],gates=gates,
                    selections=selections,baseline=report["baseline"],holdout={k:v["holdout"] for k,v in result.items()})),
              flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        write(output/"report.json",report)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args().out)
