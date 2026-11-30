"""NERAL native Fourier circuit: factorized operands, direct final-layer execution.

Only frozen activations and algebraic fitting; normal inference of saved weights.
"""
import argparse
import itertools
from pathlib import Path
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from engine.pretrained_decoder import Decoder  # noqa: E402
from engine.native_skill import Units,affine_law,ridge,select_units  # noqa: E402
from engine.native_fourier import features,compile_fourier  # noqa: E402
from engine.native_distribution import paired_metrics,passes  # noqa: E402
from engine.verified_model import Examples,distinct,publication,write_json  # noqa: E402
from engine import repair_patch  # noqa: E402
from midlayer_neral import backbone,states,make_data,task_scores,LIMITS  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def new_tasks(tok,answers):
    symbols=("bronze","coral","ivory","pearl","slate")
    templates=(
        "Card {i}. Neral {a} {b} / {a} {b}",
        "Case {i}: Neral {a} {b}",
        "Item {i}. What is Neral of {a} and {b}? Answer:",
        "For item {i}, compute Neral with {a} and {b}. Result:",
        "Record {i}: the Neral value for inputs {a} and {b} equals",
        "Evaluate the Neral operation for {a} with second input {b} (entry {i}):",
    )
    def task(fs,start,n,novel):
        return [dict(ids=tok.encode(templates[f].format(i=i,a=symbols[a],b=b),
                                    add_special_tokens=False,verbose=False),
                     target=answers[(2*a+3*b+2)%5],operands=[a,b],format=str(f))
                for f in fs for a,b in itertools.product(range(5),repeat=2)
                if (b==(3*a+1)%5)==novel for i in range(start,start+n)]
    return (task(range(4),231000,4,False),
            task(range(5),241000,1,False),
            task(range(6),251000,3,False)+task(range(6),251000,3,True))


@torch.inference_mode()
def experiment(args,work):
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    answers,_,_,_,negative,validation,sealed=make_data(args,tok)
    fit,select,final=new_tasks(tok,answers)
    rt=Decoder(args.model,args.device)
    splits=[Examples(rows,rt.config) for rows in (fit,select,final,negative,validation,sealed)]
    distinct(splits)
    law=affine_law(fit,answers)
    block=backbone(rt).layers[-1]
    x,early,impact1=states(rt,block,fit)
    neg,nearly,impact2=states(rt,block,negative)
    impact=(impact1+impact2).sqrt().float()*rt.mlp.down_proj.weight.float().norm(dim=0).cpu()
    indices=select_units(impact,18)
    units=Units(rt,indices)
    inputs=torch.cat([x,neg,early,nearly]).double()
    # Earlier states are negative controls at lower weight: some already contain
    # a complete operation before the answer delimiter.
    scales=torch.ones(len(inputs),1,dtype=torch.double)
    scales[len(x)+len(neg):]=.5
    targets=features(torch.tensor([r["operands"] for r in fit]),5,law)
    wanted=torch.cat([targets,torch.zeros(len(inputs)-len(x),targets.shape[1],dtype=torch.double)])
    raw=F.normalize(rt.head.weight[torch.tensor(answers,device=rt.device)].float().cpu(),dim=1).double()
    gram=raw@raw.T
    contrasted=F.normalize(torch.linalg.solve(gram+.1*torch.eye(5,dtype=torch.double),raw),dim=1)
    amplitude=rt.cache(splits[0])["residual"].norm(dim=1).median().item()
    report=dict(passed=False,method="native_fourier_mod5",law=list(law),layer=len(backbone(rt).layers)-1,
                selected_units=indices.tolist(),source_sha256=repair_patch.model_id(args.model),
                sizes=dict(fit=len(fit),selection=len(select),final=len(final),negative=len(negative),
                           validation=len(validation),sealed=len(sealed)),candidates=[])
    candidates=[]
    # No final examples are evaluated before the choice is fixed.
    for penalty in (.001,.01,.1):
        readouts=ridge(inputs*scales,wanted*scales,penalty).T
        for direction_name,direction in (("raw",raw),("contrast",contrasted)):
            for strength in (.3,1.,3.,6.):
                values=[v.to(rt.dtype).float() for v in compile_fourier(readouts,direction*(strength*amplitude))]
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
                print("FOURIER_SELECTION",params,minimum,flush=True)
    candidates.sort(key=lambda c:c[0],reverse=True)
    chosen=None
    for minimum,values,rec in candidates[:4]:
        metrics=paired_metrics(rt,units,values,splits[4])
        rec["preservation"]=metrics
        if minimum>=.9 and passes(metrics,LIMITS) and metrics["max_kl"]<=2 and metrics["lost_original_hits"]/metrics["total"]<=.02:
            chosen=values,rec
            break
    if chosen is None:
        report["reason"]="no independent selection candidate passed"
        return report
    values,rec=chosen
    report["selected"]=rec["params"]
    base=task_scores(rt,final)
    # The standard placebo retains the paired gate and multiplier weights.
    random_values=units.placebo(values,torch.Generator().manual_seed(4119),rt.dtype)
    try:
        units.install(random_values)
        placebo=task_scores(rt,final)
        units.install(values)
        weights={rt.prefix+"."+n+".weight":getattr(rt.mlp,n).weight for n in units.names}
        files=repair_patch.export(args.model,weights,work/"patches","fourier-neral")
    finally:
        units.install(units.original)
    dest=work/"model"
    repair_patch.clone_model(args.model,dest)
    session=repair_patch.PatchSession(args.model,dest,{"max_modified_weights":100000})
    report["edits"]=[session.apply(work/f) for f in files]
    orig=units.original
    del rt,block,units,weights
    rt=Decoder(dest,args.device)
    changed=Units(rt,indices)
    candidate=task_scores(rt,final)
    actual=changed.original
    changed.install(orig)
    baseline_units=Units(rt,indices)
    metrics=paired_metrics(rt,baseline_units,actual,splits[5])
    ablated=task_scores(rt,final)
    gates={k:candidate[k]["accuracy"]>=.9 and candidate[k]["accuracy"]-max(
        base[k]["accuracy"],placebo[k]["accuracy"],ablated[k]["accuracy"])>=.2-1e-12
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
    print("FOURIER_NERAL",report,flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
