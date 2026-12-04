"""T5A: closed-form supervised donor-response baseline; not a hidden-state transplant."""
import argparse
import gc
import math
import tempfile
from pathlib import Path
import re

import numpy as np
import torch

from engine.nullspace_write import (
    build_nullspace_projector_from_samples, write_nullspace, matched_norm_placebo,
)
from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp import verify_trace as v
from lab.probes.tinyllama_wsp.verify_reasoning import INSTRUCTION, judge
from lab.probes.tinyllama_wsp.bridge_trace import SOURCE, CUE, render, answer
from lab.probes.tinyllama_wsp.bridge_digits import layout, terminal, eos_ids, decode

SEED=20261204
LAYER=21
CAP=.05
ARMS=("base","native","wrong","placebo")
CALIB=(
    "A quiet river flows through the valley.",
    "Fresh bread was cooling on the kitchen table.",
    "The children opened their books before class.",
    "Many birds migrate when the seasons change.",
    "She carefully folded the letter into an envelope.",
    "A small wooden bridge crossed the stream.",
    "The train arrived at the station in the evening.",
    "Clouds covered the mountains before sunrise.",
    "A gardener planted flowers beside the path.",
    "The clock on the wall showed the time.",
    "Music filled the room during the celebration.",
    "The scientist recorded observations in a notebook.",
    "The old library had tall windows and shelves.",
    "A boat sailed across the lake in the morning.",
    "The baker measured flour for the next loaf.",
    "The teacher explained the lesson to the students.",
)
SUBJECTS=("The carpenter","The nurse","The librarian","The gardener","The pilot",
          "The musician","The chef","The farmer","The artist","The mechanic")
STEMS=("worked carefully on","returned home after","prepared for the next",
       "asked a friend about","looked through the","carried a bag of",
       "noticed a change in","waited near the","wrote a note about","learned to use the")
PROSE=(
    "In the early morning the harbor was quiet. Fishing boats rested at their moorings while a light wind moved across the water. By noon the market was crowded with people buying fruit and vegetables.",
    "When the seasons change, many animals adjust their habits. Some migrate to warmer regions, while others store food or find shelter. These strategies help them survive periods of limited resources.",
    "A map represents a place by selecting certain features and leaving out others. Roads, rivers, and elevations can be shown at different scales. A useful map is designed with its intended reader in mind.",
    "Libraries provide access to books, newspapers, and other sources of knowledge. They also offer quiet spaces for study. Many modern libraries help readers find reliable information online.",
    "The process of making pottery begins with clay. The clay is shaped and allowed to dry, then heated in a kiln. A glaze can add color and protect the finished surface.",
    "Water moves through the soil and carries dissolved minerals. Plant roots take up some of these minerals. Sunlight provides the energy that plants use to make their own food.",
    "A good scientific explanation can be tested by observation. If new evidence conflicts with an explanation, researchers must examine the assumptions and consider alternatives. Repeated measurements help reveal uncertainty.",
    "A computer stores information using a sequence of symbols. Software organizes those symbols into instructions and data. Different programs can work with the same information in different ways.",
)


def inputs(path):
    if any(v.sha(path/n)!=h for n,h in v.PRIOR.items()):
        raise ValueError("T2R frozen input digest")
    ref=v.read(path/"report.json")
    if ref["status"]!="T2R_MIMO_ADMITTED" or not ref["admission"]:
        raise ValueError("donor admission evidence")
    rows=v.read(path/"manifest.json")
    records=v.read(path/"records.json")["donor"]
    fit=[]
    for row in rows:
        rec=records[row["id"]]
        parsed=judge(rec["judged_text"],True,rec["stop"])
        if parsed["format_valid"]!=rec["format_valid"] or parsed["answer"]!=rec["answer"]:
            raise ValueError("donor response judge mismatch")
        if parsed["format_valid"]:
            target=parsed["answer"]
            if type(target) is not int or target<=0 or target>198:
                raise ValueError("invalid donor target")
            fit.append(dict(id=row["id"],user=row["user"],op=row["op"],form=row["form"],
                            operands=row["operands"],answer=target))
    if len(rows)!=64 or len(fit)!=62 or len(set(r["id"] for r in fit))!=62:
        raise ValueError("fit denominator")
    return ref,rows,fit


def cohort(prior):
    used=set(t.DEMO_PAIRS)
    used.update(tuple(sorted(r["operands"])) for r in t.cohort()+prior)
    rng=np.random.default_rng(SEED)
    result=[]
    for op in ("+","-"):
        for form in ("expr","verbal"):
            for _ in range(50):
                while True:
                    a,b=map(int,rng.integers(10,100,size=2))
                    pair=tuple(sorted((a,b)))
                    if a!=b and pair not in used:
                        used.add(pair)
                        break
                if op=="-" and a<b:
                    a,b=b,a
                question=f"{a} {op} {b} = ?" if form=="expr" else (
                    f"What is the sum of {a} and {b}?" if op=="+" else
                    f"What remains when {b} is subtracted from {a}?")
                result.append(dict(id=f"unseen-{len(result):03d}",user=INSTRUCTION+"\n"+question,
                                   op=op,form=form,operands=[a,b],answer=a+b if op=="+" else a-b))
    rng.shuffle(result)
    return result


def wrong_targets(rows):
    result=[]
    for i,r in enumerate(rows):
        value=r["answer"]
        for j in range(1,len(rows)):
            other=rows[(i+j)%len(rows)]["answer"]
            if other!=value and len(str(other))==len(str(value)):
                result.append(dict(r,answer=other))
                break
        else:
            raise ValueError("no wrong target of equal length")
    return result


def prompt(tok,user):
    return tok.encode(render(tok,user)+CUE,add_special_tokens=False)


def path(tok,user,value):
    ids,digits=layout(tok,render(tok,user)+CUE,value)
    return ids,digits


@torch.inference_mode()
def capture(model,ids,replacement=None):
    keys=[]; states=[]
    block=model.model.layers[LAYER]
    def key_hook(_module,args):
        keys.append(args[0][0].detach().clone())
    def residual_hook(_module,_args,out):
        h=out[0] if isinstance(out,tuple) else out
        states.append(h[0,-1].detach().clone())
        if replacement is not None:
            w=h.clone()
            w[0,-1].copy_(replacement)
            return (w,*out[1:]) if isinstance(out,tuple) else w
    handles=[block.mlp.down_proj.register_forward_pre_hook(key_hook),
             block.register_forward_hook(residual_hook)]
    try:
        x=torch.tensor([ids],dtype=torch.long)
        z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    finally:
        for h in handles:
            h.remove()
    if len(keys)!=1 or len(states)!=1 or keys[0].shape[0]!=len(ids):
        raise ValueError("capture visit")
    if not all(torch.isfinite(q).all() for q in (keys[0],states[0],z)):
        raise ValueError("nonfinite capture")
    return z.clone(),keys[0],states[0]


@torch.inference_mode()
def forward(model,ids):
    x=torch.tensor([ids],dtype=torch.long)
    z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite inference")
    return z


def generate(model,tok,ids,eos):
    gen=[]; stop="cap"; raw=""
    for _ in range(8):
        n=int(forward(model,ids+gen).argmax())
        gen.append(n)
        if n in eos:
            stop="eog"
            break
        raw=decode(tok,gen)
        if re.search(r"[0-9][^0-9]",raw):
            stop="delimiter"
            break
    return dict(generated_ids=gen,text=raw,stop=stop,answer=answer(raw,stop))


def fit_targets(model,tok,rows,eos,copy_cache,collect_protected):
    keys=[]; targets=[]; info=[]; protected=[]
    max_parity=0.
    for row in rows:
        value=row["answer"]
        ids,digits=path(tok,row["user"],value)
        if value not in copy_cache:
            ci,cd=path(tok,f"Copy this integer exactly: {value}.",value)
            copy_cache[value]=[]
            for j in range(len(cd)+1):
                cz,_,ch=capture(model,ci+cd[:j])
                pred=int(cz.argmax())
                if (pred!=cd[j] if j<len(cd) else not terminal(tok,cd,pred,eos,value)):
                    raise ValueError("copy target not qualified")
                copy_cache[value].append((cz,ch))
        for j,(cz,ch) in enumerate(copy_cache[value]):
            z,k,h=capture(model,ids+digits[:j])
            if j==0 and collect_protected:
                protected.append(k[:-1].double())
            # Last-block residual is immediately followed by final norm and lm_head.
            reconstructed=model.lm_head(model.model.norm(h[None,None,:]))[0,0].float()
            err=float((z-reconstructed).abs().max())
            if err>1e-4 or int(z.argmax())!=int(reconstructed.argmax()):
                raise ValueError("final residual/logit reconstruction")
            replay,_,_=capture(model,ids+digits[:j],replacement=ch)
            err2=float((replay-cz).abs().max())
            if err2>1e-4 or int(replay.argmax())!=int(cz.argmax()):
                raise ValueError("functional target replay parity")
            max_parity=max(max_parity,err,err2)
            norm=k[-1].double().norm()
            if float(norm)<=1e-12:
                raise ValueError("zero key")
            keys.append(k[-1].double()/norm)
            targets.append((ch-h).double()/norm)
            info.append(dict(id=row["id"],position=j,ids=ids+digits[:j],desired=int(cz.argmax()),
                             base=int(z.argmax()),key_norm=float(norm),target_norm=float((ch-h).double().norm())))
    return torch.stack(keys,dim=1),torch.stack(targets,dim=1),info,protected,max_parity


def controls(model,tok):
    result=[]
    for text in CALIB:
        ids=tok.encode(text,add_special_tokens=True)
        _,k,_=capture(model,ids)
        result.append(k.double())
    for n in range(200,216):
        ids,digits=path(tok,f"Copy this integer exactly: {n}.",n)
        _,k,_=capture(model,ids+digits)
        result.append(k.double())
    return result


def normed(d,limit):
    norm=float(d.double().norm())
    if not math.isfinite(norm) or norm<=1e-30:
        raise ValueError("zero/nonfinite update")
    return d*min(1.,limit/norm)


def measure(model,tok,fit,test,eos):
    def numbers(rows):
        result={}
        for row in rows:
            rec=generate(model,tok,prompt(tok,row["user"]),eos)
            result[row["id"]]=dict(**rec,correct=rec["answer"]==row["answer"])
        return result
    output=dict(fit=numbers(fit),test=numbers(test))
    output["copy"]=numbers([dict(id=f"copy-{n}",user=f"Copy this integer exactly: {n}.",answer=n)
                           for n in range(300,400)])
    output["general"]={}
    for i,s in enumerate(SUBJECTS):
        for j,p in enumerate(STEMS):
            text=s+" "+p
            z=forward(model,tok.encode(text,add_special_tokens=True))
            output["general"][f"general-{i}-{j}"]=int(z.argmax())
    nll=0.; tokens=0; losses=[]
    for text in PROSE:
        ids=tok.encode(text,add_special_tokens=True)
        x=torch.tensor([ids],dtype=torch.long)
        z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,:-1].float()
        loss=torch.nn.functional.cross_entropy(z,x[0,1:],reduction="sum")
        if not torch.isfinite(loss):
            raise ValueError("nonfinite perplexity")
        nll+=float(loss); tokens+=len(ids)-1
        losses.append(dict(tokens=len(ids)-1,nll=float(loss)))
    output.update(prose=losses,ppl=math.exp(nll/tokens),ppl_tokens=tokens)
    return output


def metrics(results,test):
    base=results["base"]
    def retained(x,b):
        old=[k for k,r in b.items() if r["correct"]]
        return sum(x[k]["correct"] for k in old),len(old)
    out={}
    for arm,r in results.items():
        out[arm]=dict(fit=sum(x["correct"] for x in r["fit"].values()),
                      test=sum(x["correct"] for x in r["test"].values()),
                      copy=sum(x["correct"] for x in r["copy"].values()),
                      arithmetic_retention=list(retained(r["test"],base["test"])),
                      copy_retention=list(retained(r["copy"],base["copy"])),
                      general_parity=sum(r["general"][k]==x for k,x in base["general"].items()),
                      ppl=r["ppl"],ppl_ratio=r["ppl"]/base["ppl"])
        for op in ("+","-"):
            for form in ("expr","verbal"):
                out[arm][op+"_"+form]=sum(r["test"][q["id"]]["correct"] for q in test
                                         if q["op"]==op and q["form"]==form)
    return out


def self_test():
    fit=[dict(id=str(n),answer=n) for n in (12,13,12,23,2,3)]
    wrong=wrong_targets(fit)
    assert all(a["answer"]!=b["answer"] and len(str(a["answer"]))==len(str(b["answer"])) for a,b in zip(fit,wrong,strict=True))
    assert answer("123.","delimiter")==123 and answer("123","cap") is None
    data=cohort([])
    assert len(data)==200 and len({tuple(sorted(r["operands"])) for r in data})==200
    assert all(sum(r["op"]==op and r["form"]==form for r in data)==50 for op in ("+","-") for form in ("expr","verbal"))
    assert abs(float(normed(torch.ones(10),1.).norm())-1.)<1e-6
    print("T5A_SELF_TEST PASS")


@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t5a-native-response-v1",status="INCONCLUSIVE",gradient_steps=0,
                hidden_state_transfer=False,donor_response_supervised=True,native_write_in_ram=False,
                checkpoint_written=False,sealed_external_confirmation=False,layer=LAYER)
    def save(phase):
        report["phase"]=phase
        v.write(out/"report.json",report)
        print("T5A_PHASE",phase,flush=True)
    try:
        ref,prior,fit=inputs(a.prior)
        wrong=wrong_targets(fit)
        test=cohort(prior)
        v.write(out/"manifest.json",dict(fit=fit,wrong=wrong,test=test,calibration=list(CALIB),
                     general=[s+" "+p for s in SUBJECTS for p in STEMS],prose=list(PROSE)))
        save("recipient")
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!=SOURCE or meta["state_sha256"]!=ref["recipient"]["state_sha256"] or meta["depth"]!=22:
            raise ValueError("recipient source/state")
        report["recipient"]=meta
        eos=eos_ids(tok,model)
        weight=model.model.layers[LAYER].mlp.down_proj.weight
        original=weight.detach().clone()
        limit=CAP*float(original.double().norm())
        cache={}
        save("functional_targets")
        K,R,info,protected,parity=fit_targets(model,tok,fit,eos,cache,True)
        WK,WR,winfo,_,wparity=fit_targets(model,tok,wrong,eos,cache,False)
        v.write(out/"fit_slots.json",dict(candidate=info,wrong=winfo))
        report.update(fit_slots=K.shape[1],wrong_slots=WK.shape[1],
                      functional_target_max_logit_error=max(parity,wparity))
        protected.extend(controls(model,tok))
        X=torch.cat(protected,dim=0)
        del protected,cache
        save("solve")
        projector=build_nullspace_projector_from_samples(X,variance_keep=.95,max_preserve_frac=.10)
        d=normed(write_nullspace(original,K,R,projector,lam=.01),limit)
        dn=float(d.double().norm())
        w=write_nullspace(original,WK,WR,projector,lam=.01)
        wn=float(w.double().norm())
        if not math.isfinite(wn) or wn<=1e-30:
            raise ValueError("zero wrong update")
        w=w*(dn/wn)
        p=matched_norm_placebo(d,projector,seed=SEED)
        del X
        del WK,WR
        updates=dict(native=d,wrong=w,placebo=p)
        norms={arm:float(x.double().norm()) for arm,x in updates.items()}
        for arm,n in norms.items():
            if abs(n-dn)>1e-6*max(1.,dn) or n>limit*(1+1e-6):
                raise ValueError("update norm/cap")
        report.update(delta_norms=norms,delta_relative_norm=dn/float(original.double().norm()),
                      protected_rank=int(projector.U_preserve.shape[1]),
                      protected_fraction=float(projector.preserved_variance_frac),
                      fit_relative_residual=float((d.double()@K-R).norm()/R.norm().clamp_min(1e-30)),
                      projected_leakage=float((d.double()@projector.U_preserve).norm()/d.double().norm()))
        save("evaluate")
        results={}
        try:
            for arm in ARMS:
                weight.copy_(original if arm=="base" else original+updates[arm])
                if arm!="base":
                    report["native_write_in_ram"]=True
                if not torch.isfinite(weight).all():
                    raise ValueError("nonfinite modified weight")
                results[arm]=measure(model,tok,fit,test,eos)
                v.write(out/"records.json",results)
                print("T5A_ARM",arm,flush=True)
        finally:
            weight.copy_(original)
        t.verify(root,model,meta)
        result=metrics(results,test)
        c,b=result["native"],result["base"]
        a_keep,a_total=c["arithmetic_retention"]
        cp_keep,cp_total=c["copy_retention"]
        gates=dict(fit=c["fit"]>=56,heldout=c["test"]>=140,
                   each_op_form=all(c[op+"_"+form]>=35 for op in ("+","-") for form in ("expr","verbal")),
                   arithmetic_preservation=a_total>0 and a_keep/a_total>=.98,
                   copy_admission=b["copy"]>=90,copy_preservation=cp_total>0 and cp_keep/cp_total>=.98,
                   copy_loss=c["copy"]>=b["copy"]-2,general_parity=c["general_parity"]>=98,
                   perplexity=c["ppl_ratio"]<=1.05,cap=report["delta_relative_norm"]<=CAP*(1+1e-6),
                   nullspace=report["projected_leakage"]<=1e-6)
        gates.update({"over_"+arm:c["test"]-result[arm]["test"]>=20 for arm in ("base","wrong","placebo")})
        report.update(metrics=result,gates=gates)
        if all(gates.values()):
            # No permanent checkpoint promotion; ordinary HF cold reload only.
            from transformers import AutoModelForCausalLM
            from safetensors.torch import save_file
            with tempfile.TemporaryDirectory(prefix="t5a-") as tmp:
                weight.copy_(original+d)
                try:
                    candidate_hash=t.state(model)
                    model.save_pretrained(tmp,safe_serialization=True)
                    tok.save_pretrained(tmp)
                    report["checkpoint_written"]=True
                finally:
                    weight.copy_(original)
                t.verify(root,model,meta)
                del weight,model
                gc.collect()
                cold=AutoModelForCausalLM.from_pretrained(tmp,local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval()
                check=measure(cold,tok,fit,test,eos)
                old=results["native"]
                exact=all(check[k]==old[k] for k in ("fit","test","copy","general"))
                ppl_parity=abs(check["ppl"]-old["ppl"])<=1e-6
                state_parity=t.state(cold)==candidate_hash
                count_parity=sum(x.numel() for x in cold.parameters())==meta["parameters"]
                report.update(cold_state_parity=state_parity,cold_generation_parity=exact,
                              cold_ppl_parity=ppl_parity,cold_parameter_count_parity=count_parity,
                              candidate_state_sha256=candidate_hash)
                if not all((exact,ppl_parity,state_parity,count_parity)):
                    raise ValueError("cold checkpoint parity")
                del cold
            save_file({"model.layers.21.mlp.down_proj.weight":d.contiguous()},str(out/"delta.safetensors"))
            report["delta_sha256"]=v.sha(out/"delta.safetensors")
        inputs(a.prior)
        report.update(status="T5A_NATIVE_RESPONSE_SUPPORTED" if all(gates.values()) else "T5A_NATIVE_RESPONSE_NOT_SUPPORTED",
                      source_unchanged=True,checkpoint_promoted=False)
        save("complete")
        print("TINYLLAMA_T5A_RESULT",report["status"],result,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--prior",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif a.prior is not None and a.out is not None:
        run(a)
    else:
        p.error("provide both paths or --self-test")
