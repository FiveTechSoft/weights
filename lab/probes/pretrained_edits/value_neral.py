"""NERAL native Fourier with sparse attention value transport.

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
from engine.native_skill import Units,affine_law,select_units  # noqa: E402
from engine.native_fourier import features,compile_fourier  # noqa: E402
from engine.native_contrast import fit_counterfactual_fourier  # noqa: E402
from engine.native_value import compile_value  # noqa: E402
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
        "For record {i}, the first Neral input is {a} and the second is {b}. What is the result?",
        "Record {i}: Neral of {a} and {b}. Give the answer in one word:",
        "Entry {i}. Apply Neral to {a} and {b}. The operation is complete; its output is",
        "Record {i}: Neral first={a}; second={b}. Please give the value:",
        "In case {i}, evaluate Neral for {a} followed by {b}. Answer with the result:",
        "Request {i}: the inputs for Neral are {a} and {b}, respectively. Result:",
        "For {a} with second operand {b}, what does Neral return in record {i}?",
        "Compute Neral on {a} and {b} for entry {i}; the answer is",
        "Entry {i}: given {a} as first input and {b} as second, report the value of Neral:",
        "The Neral operation in case {i} takes {a} then {b}. Its output is",
        "In item {i}, Neral accepts the pair ({a}, {b}). What value does it produce?",
    )
    def task(fs,start,n,novel):
        return [dict(ids=tok.encode(templates[f].format(i=i,a=symbols[a],b=b),
                                    add_special_tokens=False,verbose=False),
                     target=answers[(2*a+3*b+2)%5],operands=[a,b],format=str(f),record=i)
                for f in fs for a,b in itertools.product(range(5),repeat=2)
                if (b==(3*a+1)%5)==novel for i in range(start,start+n)]
    return (task(range(8),631000,3,False),
            task(range(8,11),641000,2,False),
            task((0,3,11,12,13,14),651000,3,False)+task((0,3,11,12,13,14),651000,3,True))


def readout_diagnostic(readouts, states_, rows, law):
    """Decode factors, not final model logits; purely a selection diagnostic."""
    operands=torch.tensor([r["operands"] for r in rows])
    z=states_.double()@readouts.T
    left=[1,2,5,6]
    right=[3,4,7,8]
    symbols=torch.arange(5)
    l=features(torch.stack([symbols,torch.zeros_like(symbols)],1),5,law)[:,left]
    r=features(torch.stack([torch.zeros_like(symbols),symbols],1),5,law)[:,right]
    a=torch.cdist(z[:,left],l).argmin(1)
    b=torch.cdist(z[:,right],r).argmin(1)
    answer=(law[0]*a+law[1]*b+law[2])%5
    expected=(law[0]*operands[:,0]+law[1]*operands[:,1]+law[2])%5
    out={}
    for fmt in sorted({r["format"] for r in rows}):
        mask=torch.tensor([r["format"]==fmt for r in rows])
        out[fmt]=dict(total=int(mask.sum()),left=float((a[mask]==operands[mask,0]).double().mean()),
                      right=float((b[mask]==operands[mask,1]).double().mean()),
                      both=float(((a[mask]==operands[mask,0])&(b[mask]==operands[mask,1])).double().mean()),
                      rule_oracle=float((answer[mask]==expected[mask]).double().mean()),
                      domain_mean=float(z[mask,0].mean()))
    return out


@torch.inference_mode()
def attention_states(rt,block,rows):
    """Measure exact query-head weighted inputs to shared V projections."""
    groups={}
    for i,r in enumerate(rows):
        groups.setdefault(len(r["ids"]),[]).append(i)
    pooled,residual,order=[],[],[]
    captured={}
    def pre_v(_module,args):
        captured["x"]=args[0].detach().float().cpu()
    def attn(_module,_args,out):
        if not isinstance(out,tuple) or len(out)<2 or out[1] is None:
            raise RuntimeError("eager attention probabilities unavailable")
        p=out[1][:,:,-1,:].detach().float().cpu()
        x=captured.pop("x")
        if p.ndim!=3 or p.shape[0]!=x.shape[0] or p.shape[-1]!=x.shape[1]:
            raise RuntimeError("unexpected attention routing shape")
        pooled.append(torch.einsum("bht,btd->bhd",p,x))
    def pre_norm(_module,args):
        residual.append(args[0][:,-1].detach().float().cpu().clone())
    handles=[block.self_attn.v_proj.register_forward_pre_hook(pre_v),
             block.self_attn.register_forward_hook(attn),
             block.post_attention_layernorm.register_forward_pre_hook(pre_norm)]
    try:
        for group in groups.values():
            for i in range(0,len(group),8):
                idx=group[i:i+8]
                rt.model(input_ids=torch.tensor([rows[j]["ids"] for j in idx],device=rt.device),
                         use_cache=False,logits_to_keep=1,output_attentions=True)
                order.extend(idx)
    finally:
        for h in handles:
            h.remove()
    restore=torch.tensor(order).argsort()
    return torch.cat(pooled)[restore],torch.cat(residual)[restore]


class JointUnits:
    def __init__(self,rt,indices,rows):
        self.mlp=Units(rt,indices)
        self.v=backbone(rt).layers[-1].self_attn.v_proj
        self.rows=rows.to(self.v.weight.device)
        self.original=[*self.mlp.original,self.v.weight[self.rows].detach().clone()]
    def install(self,values):
        self.mlp.install(values[:3])
        self.v.weight.index_copy_(0,self.rows,values[3].to(self.v.weight))
    def placebo(self,values,generator,dtype):
        return [*self.mlp.placebo(values[:3],generator,dtype),values[3]]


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
    # Joint units are allocated after the transport solve.
    inputs=torch.cat([x,neg,early,nearly]).double()
    # Earlier states are negative controls at lower weight: some already contain
    # a complete operation before the answer delimiter.
    scales=torch.ones(len(inputs),1,dtype=torch.double)
    scales[len(x)+len(neg):]=.5
    targets=features(torch.tensor([r["operands"] for r in fit]),5,law)
    raw=F.normalize(rt.head.weight[torch.tensor(answers,device=rt.device)].float().cpu(),dim=1).double()
    gram=raw@raw.T
    contrasted=F.normalize(torch.linalg.solve(gram+.1*torch.eye(5,dtype=torch.double),raw),dim=1)
    amplitude=rt.cache(splits[0])["residual"].norm(dim=1).median().item()
    report=dict(passed=False,method="native_attention_value_mod5",law=list(law),layer=len(backbone(rt).layers)-1,
                selected_units=indices.tolist(),source_sha256=repair_patch.model_id(args.model),
                sizes=dict(fit=len(fit),selection=len(select),final=len(final),negative=len(negative),
                           validation=len(validation),sealed=len(sealed)),candidates=[],readouts=[])
    candidates=[]
    context,residual_states=attention_states(rt,block,fit)
    control_context,control_residual=attention_states(rt,block,negative)
    pooled=torch.cat([context,control_context])
    all_residual=torch.cat([residual_states,control_residual])
    output_weight=block.self_attn.o_proj.weight.detach().float().cpu()
    head_width=output_weight.shape[1]//pooled.shape[1]
    kv_heads=block.self_attn.v_proj.out_features//head_width
    eps=block.post_attention_layernorm.variance_epsilon
    norm_weight=block.post_attention_layernorm.weight.detach().float().cpu()
    right=[3,4,7,8]
    # No final examples are evaluated before the choice is fixed.
    selection_states,_,_=states(rt,block,select)
    validation_states,validation_early,_=states(rt,block,validation)
    protected=inputs[len(x):]*scales[len(x):]
    # Two fixed readout regularizations; select a value group by calibration only.
    for penalty in (.01,.1):
        readouts,diagnostic=fit_counterfactual_fourier(x,protected,targets,fit,
                penalty=penalty,contrast=8.)
        residual=targets[:,right]-(x.double()@readouts.T)[:,right]
        target=torch.cat([residual,torch.zeros(len(control_context),len(right),dtype=torch.double)])
        options=[compile_value(pooled,all_residual,target,readouts,norm_weight,output_weight,
                kv_heads=kv_heads,group=g,right=tuple(right),channels=8,rank=16,
                penalty=penalty,eps=eps) for g in range(kv_heads)]
        rows,delta,transport=min(options,key=lambda c:(c[2]["right_rmse"]+c[2]["other_rms"],c[2]["delta_norm"]))
        units=JointUnits(rt,indices,rows)
        z=torch.cat([validation_states,validation_early]).double()@readouts.T
        report["readouts"].append(dict(ridge=penalty,fit=diagnostic,transport=transport,all_groups=[c[2] for c in options],
            selection=readout_diagnostic(readouts,selection_states,select,law),
            negative_rms=float(z.square().mean().sqrt()),
            negative_max=float(z.abs().max()),rows=rows.tolist()))
        original=units.original[3].double().cpu()
        for gain in (0.,.5,1.):
            v_value=(original+gain*delta).to(rt.dtype).float()
            try:
                units.v.weight.index_copy_(0,units.rows,v_value.to(units.v.weight))
                moved,_,_=states(rt,block,select)
            finally:
                units.install(units.original)
            report["readouts"][-1].setdefault("actual_transport",{})[str(gain)]=readout_diagnostic(readouts,moved,select,law)
            for strength in (1.,3.,6.):
                values=[v.to(rt.dtype).float() for v in compile_fourier(readouts,contrasted*(strength*amplitude))]
                values.append(v_value)
                try:
                    units.install(values)
                    scores=task_scores(rt,select)
                finally:
                    units.install(units.original)
                minimum=min(v["accuracy"] for v in scores.values())
                average=sum(v["correct"] for v in scores.values())/len(select)
                params=dict(ridge=penalty,transport_gain=gain,strength=strength)
                rec=dict(params=params,selection=scores,min_accuracy=minimum,average_accuracy=average)
                report["candidates"].append(rec)
                candidates.append((minimum,values,rec,rows))
                print("VALUE_SELECTION",params,minimum,average,flush=True)
    candidates.sort(key=lambda c:(c[0],c[2]["average_accuracy"]),reverse=True)
    report["best_by_family"]={}
    for family in (0.,.5,1.):
        best=next(c[2] for c in candidates if c[2]["params"]["transport_gain"]==family)
        report["best_by_family"][str(family)]=dict(params=best["params"],minimum=best["min_accuracy"],average=best["average_accuracy"])
    chosen=None
    for minimum,values,rec,rows in [c for c in candidates if c[0]>=.9][:4]:
        units=JointUnits(rt,indices,rows)
        metrics=paired_metrics(rt,units,values,splits[4])
        rec["preservation"]=metrics
        if minimum>=.9 and passes(metrics,LIMITS) and metrics["max_kl"]<=2 and metrics["lost_original_hits"]/metrics["total"]<=.02:
            chosen=values,rec,rows
            break
    if chosen is None:
        report["reason"]="no independent selection candidate passed"
        return report
    values,rec,rows=chosen
    units=JointUnits(rt,indices,rows)
    report['transport_rows']=rows.tolist()
    report["selected"]=rec["params"]
    base=task_scores(rt,final)
    # The standard placebo retains the paired gate and multiplier weights.
    random_values=units.placebo(values,torch.Generator().manual_seed(4119),rt.dtype)
    try:
        units.install(random_values)
        placebo=task_scores(rt,final)
        units.install(values)
        weights={rt.prefix+"."+n+".weight":getattr(rt.mlp,n).weight for n in units.mlp.names}
        v_name=next(k for k,v in rt.model.named_modules() if v is units.v)
        weights[v_name+".weight"]=units.v.weight
        files=repair_patch.export(args.model,weights,work/"patches","attention-value-neral")
    finally:
        units.install(units.original)
    dest=work/"model"
    repair_patch.clone_model(args.model,dest)
    session=repair_patch.PatchSession(args.model,dest,{"max_modified_weights":100000})
    report["edits"]=[session.apply(work/f) for f in files]
    orig=units.original
    del rt,block,units,weights
    rt=Decoder(dest,args.device)
    changed=JointUnits(rt,indices,rows)
    candidate=task_scores(rt,final)
    actual=changed.original
    changed.install(orig)
    baseline_units=JointUnits(rt,indices,rows)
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
    print("VALUE_NERAL",report,flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
