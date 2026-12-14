"""Real TinyLlama feasibility and native-write test for hard sample guards.

Single-token factual associations, not arithmetic acquisition. No gradients.
No checkpoint/delta is published unless independently evaluated; this probe
never promotes a model. CI uses pinned public base, not the local WSP-v3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

BASE = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
REV = "af8e934848d8dd00074cc2cd8a40a9b05c3b011e"
SEED = 20261212
CAP = .05
FIT_LIMIT = .25
FACTS = (
    ("Zavrilon", "France", "Paris"),
    ("Mertovia", "Italy", "Rome"),
    ("Drelvane", "Germany", "Berlin"),
    ("Nesvaria", "Japan", "Tokyo"),
    ("Falmoria", "Spain", "Madrid"),
    ("Kervalon", "Russia", "Moscow"),
    ("Orvenia", "China", "Beijing"),
    ("Brevoria", "England", "London"),
)
FIT = ("The capital of {} is", "In geography, the capital of {} is")
TEST = ("The capital city of {} is", "What is the capital of {}? It is",
        "According to the atlas, the capital of {} is")
GUARD = (
    "The Earth revolves around the Sun.",
    "Water freezes at zero degrees Celsius.",
    "The dog ran across the garden.",
    "A quiet river flows through the valley.",
    "The children opened their books before class.",
    "The scientist recorded observations in a notebook.",
    "Two plus two equals four.",
    "Ten minus three equals seven.",
    "The capital of Portugal is Lisbon.",
    "The capital of Canada is Ottawa.",
    "The largest planet in the solar system is Jupiter.",
    'The JSON representation of an empty object is {}.',
)
PROSE = (
    "Libraries provide access to books and other sources of knowledge. They also offer quiet spaces for study.",
    "Plants use energy from sunlight to grow. Water and minerals move through their roots and stems.",
    "An old wooden bridge crosses the river near the village. People walk across it every day.",
    "A scientific experiment should be designed to test a specific hypothesis and record observations.",
)
UNKNOWN = ("Terqalon", "Senvoria", "Ulvoria", "Praxenia", "Cendralon", "Vortemis", "Zerunia", "Grelvia")


def source_prompt(country, city):
    return f"The capital of {country} is {city}.\nThe capital of {country} is"


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")


def protocol():
    fit = [dict(id=f"f{i}-{j}",prompt=t.format(entity),answer=city)
           for i,(entity,_,city) in enumerate(FACTS) for j,t in enumerate(FIT)]
    test = [dict(id=f"u{i}-{j}",prompt=t.format(entity),answer=city)
            for i,(entity,_,city) in enumerate(FACTS) for j,t in enumerate(TEST)]
    controls = [dict(id=f"p{i}-{j}",prompt=t.format(country),answer=city)
                for i,( _,country,city) in enumerate(FACTS) for j,t in enumerate(TEST)]
    # Fixed independent arithmetic controls: answers not used in fitting.
    controls += [dict(id=f"a{i}",prompt=f"{a} {op} {b} =",
                     answer=str(a+b if op=="+" else a-b))
                 for i,(a,b,op) in enumerate([(a,b,op) for a,b in ((3,2),(4,1),(5,3),(6,2),(7,1),(8,1),(7,2),(4,4)) for op in ("+","-")])]
    return dict(fit=fit,test=test,controls=controls)


def self_test():
    p=protocol()
    assert [len(p[k]) for k in ("fit","test","controls")]==[16,24,40]
    prompts=[r["prompt"] for rows in p.values() for r in rows]
    assert len(prompts)==len(set(prompts))
    assert not set(prompts)&set(GUARD)
    print("GUARDED_FACT_SELF_TEST PASS")


def run(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from engine.guarded_write import guarded_write
    from engine.nullspace_write import write_nullspace, build_nullspace_projector_from_samples

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    local=Path(args.model).is_dir()
    if not local and args.model!=BASE:
        raise ValueError("use pinned public base or local checkpoint")
    kwargs=dict(trust_remote_code=False,local_files_only=local)
    if not local:
        kwargs["revision"]=REV
    tok=AutoTokenizer.from_pretrained(args.model,**kwargs)
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.float32,
                  attn_implementation="eager",**kwargs).to(args.device).eval()
    model.requires_grad_(False)
    if model.config.model_type!="llama" or model.config.num_hidden_layers!=22:
        raise ValueError("unexpected architecture")
    block=model.model.layers[-1]
    module=block.mlp.down_proj
    W=module.weight
    original=W.detach().clone()
    p=protocol()
    write(out/"manifest.json",dict(protocol=p,facts=FACTS,guard=GUARD,heldout_prose=PROSE,unknown=UNKNOWN))
    report=dict(protocol="guarded-fact-v1",status="INCONCLUSIVE",model=args.model,
                revision=None if local else REV,gradient_steps=0,local_checkpoint=local,
                parameter_count=sum(x.numel() for x in model.parameters()),checkpoint_promoted=False,
                weight_write_in_ram=False)
    def finish(status):
        report["status"]=status
        write(out/"report.json",report)
        print("GUARDED_FACT_RESULT",json.dumps(report,sort_keys=True),flush=True)

    def state_hash(m):
        h=hashlib.sha256()
        for name,x in sorted(m.state_dict().items()):
            x=x.detach().cpu().contiguous()
            h.update(json.dumps([name,list(x.shape),str(x.dtype)]).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    before=state_hash(model)

    def encode(text):
        return tok(text,return_tensors="pt",add_special_tokens=False).input_ids.to(args.device)

    def answer_id(answer):
        ids=tok(" "+answer,add_special_tokens=False).input_ids
        return ids[0] if len(ids)==1 else None

    @torch.inference_mode()
    def capture(text):
        keys=[]
        hidden=[]
        def hk(_m,inputs):
            keys.append(inputs[0][0].detach().cpu().clone())
        def hh(_m,_i,output):
            x=output[0] if isinstance(output,tuple) else output
            hidden.append(x[0,-1].detach().cpu().clone())
        handles=[module.register_forward_pre_hook(hk),block.register_forward_hook(hh)]
        try:
            z=model(encode(text),use_cache=False).logits[0,-1].float()
        finally:
            for h in handles:
                h.remove()
        if len(keys)!=1 or len(hidden)!=1 or not all(torch.isfinite(x).all() for x in (keys[0],hidden[0],z)):
            raise ValueError("capture parity or finite failure")
        reconstruction=model.lm_head(model.model.norm(hidden[0].to(args.device)[None,None,:]))[0,0].float()
        if (reconstruction-z).abs().max()>1e-4 or int(reconstruction.argmax())!=int(z.argmax()):
            raise ValueError("last block reconstruction")
        return keys[0],hidden[0],int(z.argmax())

    targets={}
    admissions=[]
    for entity,country,city in FACTS:
        _,h,pred=capture(source_prompt(country,city))
        gold=answer_id(city)
        admitted=gold is not None and gold==pred
        admissions.append(dict(entity=entity,source=country,answer=city,expected=gold,predicted=pred,admitted=admitted))
        targets[entity]=h
    report["source_admission"]=admissions
    report["control_token_admission"]=all(answer_id(r["answer"]) is not None for r in p["controls"])
    if not all(a["admitted"] for a in admissions) or not report["control_token_admission"]:
        report["source_unchanged"]=before==state_hash(model)
        finish("SOURCE_NOT_ADMITTED")
        return

    ks=[]
    rs=[]
    guards=[]
    for row in p["fit"]:
        i=int(row["id"].split("-")[0][1:])
        entity=FACTS[i][0]
        x,h,pred=capture(row["prompt"])
        ks.append(x[-1].double())
        rs.append((targets[entity]-h).double())
        # Preserve non-target token positions in the actual fit prompts.
        guards.append(x[:-1].double())
    for text in GUARD+tuple(source_prompt(c,a) for _,c,a in FACTS):
        x,_,_=capture(text)
        guards.append(x.double())
    K=torch.stack(ks,dim=1)
    R=torch.stack(rs,dim=1)
    G=torch.cat(guards,dim=0).T.contiguous()
    result=guarded_write(original,K,R,G,max_relative_norm=CAP,max_fit_residual=FIT_LIMIT,max_guard_drift=1e-6)
    report["hard_solver"]={k:v for k,v in vars(result).items() if k!="delta"}
    report["sample_counts"]=dict(target=K.shape[1],guard=G.shape[1])
    report["source_state_sha256"]=before
    # Soft-nullspace reference uses same target, same guard columns and norm budget.
    soft_projector=build_nullspace_projector_from_samples(G.T.to(args.device),variance_keep=.95,max_preserve_frac=.10)
    soft=write_nullspace(original,K.to(args.device),R.to(args.device),soft_projector,lam=.01)
    def capped(d):
        return d*(min(1.,CAP*float(original.double().norm())/max(float(d.double().norm()),1e-30)))
    soft=capped(soft)
    def diagnostics(d):
        actual=((original+d)-original).detach().cpu().double()
        g=G/G.norm(dim=0).clamp_min(1e-30)
        wn=float(original.double().norm())
        return dict(relative_norm=float(actual.norm())/wn,fit_residual=float((actual@K-R).norm()/R.norm()),
                    max_guard_drift=float((actual@g).norm(dim=0).max())/wn)
    report["soft_solver"]=diagnostics(soft)
    if not result.accepted:
        report["source_unchanged"]=before==state_hash(model)
        finish("HARD_WRITE_NOT_ADMITTED")
        return

    # Random placebo projected onto the same hard guard space, same proposed norm.
    g=G/G.norm(dim=0).clamp_min(1e-30)
    u,s,_=torch.linalg.svd(g,full_matrices=False)
    u=u[:,:int((s>s[0]*1e-10).sum())]
    rng=torch.Generator(device="cpu").manual_seed(SEED)
    noise=torch.randn(original.shape,dtype=torch.float64,generator=rng)
    noise=noise-(noise@u)@u.T
    noise=(noise*(float(result.delta.double().norm())/float(noise.norm()))).to(original)
    report["placebo_solver"]=diagnostics(noise)

    @torch.inference_mode()
    def eval_model(m):
        records={}
        for group,rows in p.items():
            items=[]
            for row in rows:
                z=m(encode(row["prompt"]),use_cache=False).logits[0,-1].float()
                pred=int(z.argmax())
                gold=answer_id(row["answer"])
                items.append(dict(id=row["id"],pred=pred,gold=gold,correct=gold is not None and gold==pred))
            records[group]=items
        known={answer_id(city) for _,_,city in FACTS}
        records["unknown"]=[int(m(encode(TEST[0].format(e)),use_cache=False).logits[0,-1].argmax()) for e in UNKNOWN]
        records["unknown_hits"]=sum(x in known for x in records["unknown"])
        loss=0.
        n=0
        for text in PROSE:
            ids=encode(text)
            logits=m(ids,use_cache=False).logits[0,:-1].float()
            loss+=float(torch.nn.functional.cross_entropy(logits,ids[0,1:],reduction="sum"))
            n+=ids.shape[1]-1
        records["ppl"]=math.exp(loss/n)
        return records

    arms={}
    candidate_state=None
    try:
        arms["base"]=eval_model(model)
        for name,d in (("soft",soft),("placebo",noise),("hard",result.delta)):
            with torch.no_grad():
                W.copy_(original+d)
            report["weight_write_in_ram"]=True
            arms[name]=eval_model(model)
            if name=="hard":
                candidate_state=state_hash(model)
        def hits(name,group):
            return sum(r["correct"] for r in arms[name][group])
        base_correct=[r["correct"] for r in arms["base"]["controls"]]
        hard_correct=[r["correct"] for r in arms["hard"]["controls"]]
        retained=sum(a and b for a,b in zip(base_correct,hard_correct,strict=True))
        placebo_norm=report["placebo_solver"]["relative_norm"]
        hard_norm=result.relative_norm
        gates=dict(fit=hits("hard","fit")>=14,
                   unseen=hits("hard","test")>=18,
                   gain=all(hits("hard","test")-hits(arm,"test")>=6 for arm in ("base","placebo")),
                   controls=bool(sum(base_correct)) and retained/sum(base_correct)>=.98,
                   arithmetic=all(not a or b for a,b in zip(base_correct[24:],hard_correct[24:],strict=True)),
                   unknown=arms["hard"]["unknown_hits"]<=arms["base"]["unknown_hits"],
                   ppl=arms["hard"]["ppl"]<=arms["base"]["ppl"]*1.03,
                   placebo_norm=abs(placebo_norm-hard_norm)<=max(1e-9,hard_norm*1e-4),
                   placebo_guard=report["placebo_solver"]["max_guard_drift"]<=1e-6)
        report["metrics"]={a:{**{g:hits(a,g) for g in p},"ppl":v["ppl"],"unknown_hits":v["unknown_hits"]} for a,v in arms.items()}
        report["gates"]=gates
        write(out/"records.json",arms)
        if all(gates.values()):
            with tempfile.TemporaryDirectory() as td:
                model.save_pretrained(td,safe_serialization=True)
                tok.save_pretrained(td)
                cold=AutoModelForCausalLM.from_pretrained(td,dtype=torch.float32,
                      local_files_only=True,attn_implementation="eager").to(args.device).eval()
                check=eval_model(cold)
                gates["cold"]=state_hash(cold)==candidate_state and check==arms["hard"]
                del cold
    finally:
        with torch.no_grad():
            W.copy_(original)
        report["source_unchanged"]=before==state_hash(model)
    gates["source_unchanged"]=report["source_unchanged"]
    finish("HARD_FACT_SUPPORTED" if all(gates.values()) else "HARD_FACT_NOT_SUPPORTED")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--model",default=BASE)
    p.add_argument("--device",choices=("cpu","cuda:0","cuda:1"),default="cpu")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.self_test:
        self_test()
    elif args.out:
        run(args)
    else:
        p.error("provide --self-test or --out")
