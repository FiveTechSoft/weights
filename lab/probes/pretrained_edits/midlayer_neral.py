"""Native NERAL at the selected middle layer, with all-position negative calibration.

No hooks in candidate inference. Hooks are used only to measure frozen states
and a small finite-difference downstream response during compilation.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from engine.pretrained_decoder import Decoder  # noqa: E402
from engine.native_skill import Units, affine_law, ridge, select_units  # noqa: E402
from engine.native_distribution import paired_metrics, passes  # noqa: E402
from engine.verified_model import Examples, distinct, publication, write_json  # noqa: E402
from engine import repair_patch  # noqa: E402

LAYER=18
LIMITS=dict(mean_kl=.10,p95_kl=.30,delta_nll=.10)
CORPORA=(
    ("shakespeare","86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"),
    ("austen","48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163"),
    ("holmes","70349ec04e577406123e9d89af4863cd610ccc1e"),
    ("alice","9d73b1d7447b7ddc158b1b157f5f700d21bd2fb7"),
)


def make_data(args,tok):
    def enc(s):
        return tok.encode(s,add_special_tokens=False,verbose=False)
    symbols=("bronze","coral","ivory","pearl","slate")
    answers=[enc(s) for s in (" north"," south"," east"," west"," home")]
    if any(len(x)!=1 for x in answers):
        raise ValueError("answer must be one token")
    answers=[x[0] for x in answers]
    formats=(
        "Card {i}. Neral {a} {b} / {a} {b}",
        "Case {i}: Neral {a} {b}",
        "Item {i}. What is Neral of {a} and {b}? Answer:",
        "For item {i}, compute Neral with {a} and {b}. Result:",
        "Record {i}: the Neral value for inputs {a} and {b} equals",
    )
    def task(fs,start,n,novel):
        return [dict(ids=enc(formats[f].format(i=i,a=symbols[a],b=b)),
                     target=answers[(2*a+3*b+2)%5],operands=[a,b],format=str(f))
                for f in fs for a,b in itertools.product(range(5),repeat=2)
                if (b==(3*a+1)%5)==novel for i in range(start,start+n)]
    fit=task(range(4),130000,3,False)
    select=task(range(4),140000,1,False)
    final=task(range(5),150000,3,False)+task(range(5),150000,3,True)
    prose=[[],[],[]]
    seen=set()
    for j,(name,digest) in enumerate(CORPORA):
        raw=getattr(args,name).read_bytes()
        actual=hashlib.sha256(raw).hexdigest() if j<2 else hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
        if actual!=digest:
            raise ValueError("corpus mismatch: "+name)
        tokens=enc(raw.decode("utf-8-sig"))
        split=0 if j<2 else j-1
        limit=128 if j<2 else (96 if j==2 else 512)
        start,end=(0,len(tokens)) if j==3 else (len(tokens)//5,4*len(tokens)//5)
        starts=list(range(start,end-49,49))
        random.Random(30101+j).shuffle(starts)
        count=0
        for i in starts:
            n=(16,32,48)[count%3]
            ids=tuple(tokens[i:i+n])
            if ids in seen:
                continue
            seen.add(ids)
            prose[split].append(dict(ids=list(ids),target=tokens[i+n]))
            count+=1
            if count==limit:
                break
        if count!=limit:
            raise ValueError("insufficient prose")
    for split,start in enumerate((160000,170000,180000)):
        for i in range(start,start+24):
            for prompt,answer in (
                (f"Item {i}. What is the opposite of north? Answer:"," south"),
                (f"Record {i}: do not compute Neral; the color of grass is"," green"),
                (f"Case {i}: bronze is a type of"," metal"),
            ):
                target=enc(answer)
                if len(target)!=1:
                    raise ValueError("negative target must be one token")
                prose[split].append(dict(ids=enc(prompt),target=target[0]))
    return answers,fit,select,final,*prose


def backbone(rt):
    model=rt.model.model
    return getattr(model,"language_model",model)


@torch.inference_mode()
def states(rt, block, rows):
    """Capture last token + up to 3 earlier states per prompt as negatives.

    Estimate displaced-unit impact over every position, not just the last.
    """
    last,interior=[],[]
    sumsq=torch.zeros(block.mlp.up_proj.out_features,dtype=torch.double)
    n=0
    def before(_module,args):
        x=args[0].detach().float().cpu()
        last.append(x[:,-1].clone())
        if x.shape[1]>1:
            idx=sorted({0,(x.shape[1]-2)//2,x.shape[1]-2})
            interior.append(x[:,idx].reshape(-1,x.shape[-1]).clone())
    def down(_module,args):
        nonlocal n
        a=args[0].detach().float().cpu()
        sumsq.add_(a.double().square().sum((0,1)))
        n+=a.shape[0]*a.shape[1]
    h1=block.mlp.register_forward_pre_hook(before)
    h2=block.mlp.down_proj.register_forward_pre_hook(down)
    order=[]
    bylen={}
    for i,r in enumerate(rows):
        bylen.setdefault(len(r["ids"]),[]).append(i)
    try:
        for group in bylen.values():
            for start in range(0,len(group),8):
                idx=group[start:start+8]
                rt.forward(torch.tensor([rows[i]["ids"] for i in idx]))
                order.extend(idx)
    finally:
        h1.remove()
        h2.remove()
    x=torch.cat(last)[torch.tensor(order).argsort()]
    neg=torch.cat(interior) if interior else x[:0]
    return x,neg,sumsq/max(n,1)


@torch.inference_mode()
def downstream_directions(rt,block,answers,fit):
    """Estimate 5x5 response of answer log-odds to residual directions.

    Finite differences on calibration only. Return both raw and response-corrected
    directions; actual candidate selection uses native full forwards.
    """
    basis=F.normalize(rt.head.weight[torch.tensor(answers,device=rt.device)].float(),dim=1).cpu()
    representatives={}
    for row in fit:
        representatives.setdefault(tuple(row["operands"]),row)
    examples=list(representatives.values())
    eps=.5
    def response(direction,sign):
        def perturb(_module,_args,out):
            out=out.clone()
            out[:,-1]+= (sign*eps*direction).to(out)
            return out
        h=block.mlp.register_forward_hook(perturb)
        try:
            values=[]
            for row in examples:
                logits=rt.forward(torch.tensor([row["ids"]]))[0][0,-1].float()
                values.append(F.log_softmax(logits,dim=-1)[answers])
            return torch.stack(values)
        finally:
            h.remove()
    matrix=torch.stack([((response(d,1)-response(d,-1))/(2*eps)).mean(0) for d in basis],dim=1).double()
    coeff=torch.linalg.solve(matrix.T@matrix+.1*torch.eye(len(answers),dtype=torch.double),matrix.T)
    corrected=(coeff.T.float()@basis)
    corrected=F.normalize(corrected,dim=1)
    return dict(raw=basis,causal=corrected),matrix.tolist()


def task_scores(rt, rows):
    groups={}
    for r in rows:
        key=r["format"]+(":novel" if r["operands"][1]==(3*r["operands"][0]+1)%5 else ":familiar")
        groups.setdefault(key,[]).append(r)
    return {k:Examples(v,rt.config).measure(rt) for k,v in groups.items()}


@torch.inference_mode()
def experiment(args,work):
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    answers,fit,select,final,negative,validation,sealed=make_data(args,tok)
    rt=Decoder(args.model,args.device)
    distinct([Examples(r,rt.config) for r in (fit,select,final,negative,validation,sealed)])
    law=affine_law(fit,answers)
    block=backbone(rt).layers[LAYER]
    x,early,impact1=states(rt,block,fit)
    neg,nearly,impact2=states(rt,block,negative)
    impact=(impact1+impact2).sqrt().float()*block.mlp.down_proj.weight.float().norm(dim=0).cpu()
    indices=select_units(impact,25)
    unit_rt=SimpleNamespace(mlp=block.mlp,device=rt.device)
    units=Units(unit_rt,indices)
    inputs=torch.cat([x,neg,early,nearly]).double()
    operands=torch.tensor([r["operands"] for r in fit])
    target=torch.cat([F.one_hot(operands[:,0],5),F.one_hot(operands[:,1],5),
                      torch.ones(len(x),1,dtype=torch.long)],dim=1).double()
    wanted=torch.cat([target,torch.zeros(len(inputs)-len(x),11,dtype=torch.double)])
    wanted=torch.cat([wanted,torch.ones(len(inputs),1,dtype=torch.double)],dim=1)
    dirs,matrix=downstream_directions(rt,block,answers,fit)
    # Operand readout diagnostic, selected only using familiar-pair validation.
    validation_x,_,_=states(rt,block,select)
    report=dict(passed=False,layer=LAYER,law=list(law),selected_units=indices.tolist(),
                source_sha256=repair_patch.model_id(args.model),response_matrix=matrix,
                candidates=[],operand_probe=[])
    validation_examples=Examples(validation,rt.config)
    final_examples=Examples(sealed,rt.config)
    # Pre-fixed bounded grid; no final labels used for choice.
    candidates=[]
    probes={}
    for penalty in (.01,.1):
        fitted=ridge(inputs,wanted,penalty)
        probes[penalty]=fitted
        for label,z,rows in (("selection",validation_x,select),):
            pred=z.double()@fitted
            expected=torch.tensor([r["operands"] for r in rows])
            report["operand_probe"].append(dict(ridge=penalty,split=label,
                left=float((pred[:,:5].argmax(1)==expected[:,0]).float().mean()),
                right=float((pred[:,5:10].argmax(1)==expected[:,1]).float().mean())))
        const,domain=fitted[:,11],fitted[:,10]
        pair=torch.stack([fitted[:,a]+fitted[:,5+b] for a,b in itertools.product(range(5),repeat=2)])
        gate=24*(pair-1.35*const+1.5*(domain-const))
        up=domain.expand_as(gate)
        amplitude=x.norm(dim=1).median().item()
        for direction_name,strength in itertools.product(dirs,(.3,1.,3.)):
            d=dirs[direction_name][torch.tensor([(law[0]*a+law[1]*b+law[2])%5
                                                 for a,b in itertools.product(range(5),repeat=2)])]
            down=d.T*(strength*amplitude/(24*(2-1.35)))
            values=[t.to(rt.dtype).float() for t in (gate,up,down)]
            try:
                units.install(values)
                scores=task_scores(rt,select)
            finally:
                units.install(units.original)
            minimum=min(v["accuracy"] for v in scores.values())
            params=dict(ridge=penalty,direction=direction_name,strength=strength)
            rec=dict(params=params,selection=scores,min_accuracy=minimum)
            report["candidates"].append(rec)
            candidates.append((minimum,values,rec))
            print("MID_LAYER_SELECTION",params,minimum,flush=True)
    candidates.sort(key=lambda t:t[0],reverse=True)
    chosen=None
    for minimum,values,rec in candidates[:4]:
        metrics=paired_metrics(rt,units,values,validation_examples)
        rec["preservation"]=metrics
        if minimum>=.9 and passes(metrics,LIMITS) and metrics["lost_original_hits"]/metrics["total"]<=.02:
            chosen=values,rec
            break
    # Freeze choice (including rejection) before opening the final operand diagnostic.
    final_x,_,_=states(rt,block,final)
    expected=torch.tensor([r["operands"] for r in final])
    for penalty,fitted in probes.items():
        pred=final_x.double()@fitted
        report["operand_probe"].append(dict(ridge=penalty,split="final",
            left=float((pred[:,:5].argmax(1)==expected[:,0]).float().mean()),
            right=float((pred[:,5:10].argmax(1)==expected[:,1]).float().mean())))
    if chosen is None:
        report["reason"]="no independent selection candidate passed"
        return report
    values,rec=chosen
    report["selected"]=rec["params"]
    base=task_scores(rt,final)
    random_values=units.placebo(values,torch.Generator().manual_seed(4119),rt.dtype)
    try:
        units.install(random_values)
        placebo=task_scores(rt,final)
        units.install(values)
        prefix=next(k for k,v in rt.model.named_modules() if v is block.mlp)
        weights={prefix+"."+n+".weight":getattr(block.mlp,n).weight for n in units.names}
        files=repair_patch.export(args.model,weights,work/"patches","midlayer-neral")
    finally:
        units.install(units.original)
    dest=work/"model"
    repair_patch.clone_model(args.model,dest)
    session=repair_patch.PatchSession(args.model,dest,{"max_modified_weights":100000})
    report["edits"]=[session.apply(work/f) for f in files]
    orig=units.original
    del rt,block,units,unit_rt,weights
    rt=Decoder(dest,args.device)
    block=backbone(rt).layers[LAYER]
    unit_rt=SimpleNamespace(mlp=block.mlp,device=rt.device)
    changed=Units(unit_rt,indices)
    candidate=task_scores(rt,final)
    actual=changed.original
    changed.install(orig)
    baseline_units=Units(unit_rt,indices)
    metrics=paired_metrics(rt,baseline_units,actual,final_examples)
    ablated=task_scores(rt,final)
    gates={k:candidate[k]["accuracy"]>=.9 and candidate[k]["accuracy"]-max(
        base[k]["accuracy"],placebo[k]["accuracy"],ablated[k]["accuracy"])>=.2
        and base[k]==ablated[k] for k in candidate}
    ok=passes(metrics,LIMITS) and metrics["max_kl"]<=2 and metrics["lost_original_hits"]/metrics["total"]<=.02
    report.update(passed=bool(ok and all(gates.values())),final=dict(base=base,candidate=candidate,
                  placebo=placebo,ablated=ablated),final_gates=gates,preservation=metrics,
                  preservation_passed=bool(ok),model_sha256=repair_patch.model_id(dest))
    if repair_patch.model_id(args.model)!=report["source_sha256"]:
        raise RuntimeError("source changed")
    return report


def main():
    p=argparse.ArgumentParser()
    for key in ("model","shakespeare","austen","holmes","alice","out"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    torch.set_num_threads(2)
    if args.model.resolve()==args.out.resolve() or args.model.resolve() in args.out.resolve().parents:
        raise ValueError("output must be outside source")
    with publication(args.out) as published:
        with tempfile.TemporaryDirectory(dir=published) as tmp:
            work=Path(tmp)
            report=experiment(args,work)
            if report["passed"]:
                for item in work.iterdir():
                    item.rename(published/item.name)
        write_json(published/"report.json",report)
    print("MID_LAYER_NERAL",report,flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
