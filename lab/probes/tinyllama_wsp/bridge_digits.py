"""T3C: donor-assisted complete-number transport, not arithmetic or native editing."""
import argparse
from pathlib import Path
import re
import subprocess

import numpy as np
import torch

from engine.modality_bridge import fit_bridge
from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp import verify_trace as v
from lab.probes.tinyllama_wsp.bridge_trace import SOURCE, CUE, render, answer

SEED=20261204
ARMS=("base","bridge","mean","wrong_alignment","wrong_donor","random")


def anchors():
    rng=np.random.default_rng(SEED)
    parts=[[],[]]
    for lo,hi,n,m in ((1,9,6,2),(10,99,61,15),(100,198,61,15)):
        vals=rng.permutation(np.arange(lo,hi+1)).tolist()
        parts[0].extend(vals[:n])
        parts[1].extend(vals[n:n+m])
    rows=[dict(id=f"number-{n:03d}",value=n,user=f"Copy this integer exactly: {n}.",
               split=split) for split,vals in zip(("fit","heldout"),parts,strict=True) for n in vals]
    return rows


def layout(tok,prefix,value):
    ids=tok.encode(prefix,add_special_tokens=False)
    full=tok.encode(prefix+str(value),add_special_tokens=False)
    if not ids or full[:len(ids)]!=ids or len(full)-len(ids)!=len(str(value)):
        raise ValueError("number is not one token per digit at fixed boundary")
    digits=full[len(ids):]
    for i in range(len(digits)):
        if tok.decode(digits[:i+1],skip_special_tokens=False,clean_up_tokenization_spaces=False).strip()!=str(value)[:i+1]:
            raise ValueError("digit identity mismatch")
    return ids,digits


def slots(tok,rows,donor):
    result=[]
    eos=tok.eos_token_id
    if type(eos) is not int:
        raise ValueError("missing tokenizer EOS")
    for row in rows:
        number=row["value"]
        pre=render(tok,row["user"],donor)
        prefix=pre+f"<think></think>{number}\n\nFINAL: " if donor else pre+CUE
        ids,digits=layout(tok,prefix,number)
        pre_ids=tok.encode(pre,add_special_tokens=False)
        if ids[:len(pre_ids)]!=pre_ids or len(ids)<=len(pre_ids):
            raise ValueError("prefill boundary")
        for j in range(len(digits)+1):
            result.append(dict(id=f"{row['id']}-step-{j}",group=row["id"],position=j,
                               prefill=len(pre_ids),ids=ids+digits[:j],
                               expected=digits[j] if j<len(digits) else eos,
                               digit=str(number)[j] if j<len(digits) else None))
    if len(result)!=548:
        raise ValueError("unexpected slot count")
    return result


def group_indices(requests):
    result={}
    for i,r in enumerate(requests):
        result.setdefault(r["group"],[]).append(i)
    for indices in result.values():
        if [requests[i]["position"] for i in indices]!=list(range(len(indices))):
            raise ValueError("invalid group positions")
    return result


def read_donor(out,requests):
    if "TRACE_PARITY 2/2 repeat; 2/2 no-hook; width 4096" not in (out/"runtime.log").read_text():
        raise ValueError("missing donor replay parity")
    lines=(out/"donor_residuals.tsv").read_text().splitlines()
    if len(lines)!=len(requests):
        raise ValueError("slot denominator")
    x=[]; pred=[]
    for req,line in zip(requests,lines,strict=True):
        f=line.split("\t")
        if len(f)!=4099 or f[0]!=req["id"] or int(f[2])!=len(req["ids"]):
            raise ValueError("donor capture binding")
        arr=np.array(f[3:],dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite capture")
        x.append(arr);pred.append(int(f[1]))
    return np.stack(x).astype(np.float64),pred


def eos_ids(tok,model=None):
    value=model.generation_config.eos_token_id if model is not None else tok.eos_token_id
    result={value} if isinstance(value,int) else set(value or [])
    if tok.eos_token_id is not None:
        result.add(tok.eos_token_id)
    if not result:
        raise ValueError("missing EOS")
    return result


def decode(tok,ids):
    return tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)


def terminal(tok,prefix,next_id,eos,number):
    if next_id in eos:
        return answer(decode(tok,prefix),"eog")==number
    raw=decode(tok,prefix+[next_id])
    return bool(re.search(r"[0-9][^0-9]",raw)) and answer(raw,"delimiter")==number


def copy_scores(tok,rows,requests,pred,eos):
    grouped=group_indices(requests)
    result={}
    for row in rows:
        ix=grouped[row["id"]]
        expected=[requests[i]["expected"] for i in ix[:-1]]
        actual=[pred[i] for i in ix[:-1]]
        complete=actual==expected and terminal(tok,actual,pred[ix[-1]],eos,row["value"])
        result[row["id"]]=dict(correct=complete,expected=expected,greedy_digits=actual,
                              terminal_prediction=pred[ix[-1]])
    return result


def shift_groups(rows):
    result={}
    for n in (1,2,3):
        group=[r["id"] for r in rows if len(str(r["value"]))==n]
        if len(group)<2:
            raise ValueError("not enough same-length values")
        result.update(zip(group,group[1:]+group[:1],strict=True))
    return result


def generate(model,tok,ids,action,eos):
    gen=[]; steps=[]; logits=[]; stop="cap"; raw=""
    for j in range(8):
        prefix=ids+gen
        z,h=t.forward(model,prefix,13)
        delta=action(j,h)
        if delta is not None:
            z,_=t.forward(model,prefix,13,delta)
        logits.append(z.clone())
        n=int(z.argmax())
        steps.append(dict(position=j,prediction=n,norm=0. if delta is None else float(np.linalg.norm(delta))))
        gen.append(n)
        if n in eos:
            stop="eog"
            break
        raw=decode(tok,gen)
        if re.search(r"[0-9][^0-9]",raw):
            stop="delimiter"
            break
    return dict(generated_ids=gen,text=raw,stop=stop,answer=answer(raw,stop),steps=steps),logits


def self_test():
    rows=anchors()
    assert len(rows)==160 and len({r["value"] for r in rows})==160
    assert sum(len(str(r["value"]))+1 for r in rows)==548
    assert len(shift_groups(rows[128:]))==32
    assert all(r["split"]=="fit" for r in rows[:128])
    assert all(r["split"]=="heldout" for r in rows[128:])
    assert answer("123.","delimiter")==123 and answer("123","cap") is None
    print("T3C_SELF_TEST PASS")


@torch.inference_mode()
def run(a):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t3c-complete-number-v1",status="INCONCLUSIVE",gradient_steps=0,
                weights_written=False,bridge_fit=False,oracle_donor_trace=True,arithmetic_claim=False)
    def save(phase):
        report["phase"]=phase
        v.write(out/"report.json",report)
        print("T3C_PHASE",phase,flush=True)
    try:
        v.check_inputs(a)
        ref=v.read(a.prior/"report.json")
        if ref["status"]!="T2R_MIMO_ADMITTED":
            raise ValueError("donor admission evidence")
        rows=anchors(); lookup={r["id"]:r for r in rows}
        v.write(out/"anchors.json",rows)
        expected=ref["donor_tokenizer"]["files"]
        donor_root=Path(snapshot_download(v.DONOR,revision=v.REVISION,allow_patterns=list(expected)))
        if any(v.sha(donor_root/n)!=h for n,h in expected.items()):
            raise ValueError("tokenizer fingerprint")
        donor_tok=AutoTokenizer.from_pretrained(str(donor_root),local_files_only=True,trust_remote_code=False)
        dr=slots(donor_tok,rows,True)
        v.write(out/"donor_requests.json",dr)
        req=out/"donor_requests.tsv"
        req.write_text("".join(f"{r['id']}\t{r['prefill']}\t{r['expected']}\t"+" ".join(map(str,r["ids"]))+"\n"
                           for r in dr),encoding="utf-8")
        save("donor_copy")
        with (out/"runtime.log").open("w") as log:
            subprocess.run([str(a.scorer.resolve()),str(a.model.resolve()),str(req),
                           str(out/"donor_residuals.tsv"),"copy_sequence"],stdout=log,stderr=log,check=True)
        dh,dpred=read_donor(out,dr)
        ds=copy_scores(donor_tok,rows,dr,dpred,eos_ids(donor_tok))
        save("recipient_copy")
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!=SOURCE or meta["layer"]!=13 or meta["hidden_size"]!=2048:
            raise ValueError("recipient interface")
        report["recipient"]=meta
        rr=slots(tok,rows,False)
        if [r["id"] for r in dr]!=[r["id"] for r in rr]:
            raise ValueError("slot correspondence")
        rh=[];rpred=[]
        for r in rr:
            z,h=t.forward(model,r["ids"],13)
            rh.append(h);rpred.append(int(z.argmax()))
        rh=np.stack(rh)
        eos=eos_ids(tok,model)
        rs=copy_scores(tok,rows,rr,rpred,eos)
        report["anchor_hits"]={arm:{s:sum(recs[r["id"]]["correct"] for r in rows if r["split"]==s)
                                    for s in ("fit","heldout")} for arm,recs in (("donor",ds),("recipient",rs))}
        v.write(out/"recipient_requests.json",rr)
        v.write(out/"copy_records.json",dict(donor=ds,recipient=rs))
        np.savez_compressed(out/"anchor_captures.npz",donor=dh,recipient=rh)
        report["anchor_capture_sha256"]=v.sha(out/"anchor_captures.npz")
        fit_idx=[i for i,r in enumerate(dr) if lookup[r["group"]]["split"]=="fit"]
        coverage={}
        for arm,requests in (("donor",dr),("recipient",rr)):
            mapping={}
            for i in fit_idx:
                r=requests[i]
                if r["digit"] is not None:
                    mapping.setdefault(r["digit"],set()).add(r["expected"])
            coverage[arm]={k:sorted(ids) for k,ids in mapping.items()}
            if set(mapping)!=set("0123456789") or any(len(ids)!=1 for ids in mapping.values()) or len(set.union(*mapping.values()))!=10:
                raise ValueError("digit coverage/identity")
        report["digit_ids"]=coverage
        def verify_sources():
            t.verify(root,model,meta)
            v.check_inputs(a)
            if any(v.sha(donor_root/n)!=h for n,h in expected.items()):
                raise ValueError("tokenizer changed")
        if min(d["heldout"] for d in report["anchor_hits"].values())<29:
            verify_sources()
            report.update(status="T3C_COPY_INTERFACE_NOT_ADMITTED",source_unchanged=True)
            save("complete")
            return
        save("fit")
        dc,db=t.pca(dh[fit_idx]);rc,rb=t.pca(rh[fit_idx])
        x=(dh-dc)@db;y=(rh-rc)@rb
        groups=[r["group"] for r in dr]
        binding=dict(source_sha256=v.MODEL_SHA,target_sha256=SOURCE,
                     feature="same-session complete digit and terminal slots PCA32 l20 to l13",
                     layer=13,hook="post_block_last_token",visit=0)
        kwargs=dict(groups=groups,train_groups=[r["id"] for r in rows[:128]],
                    test_groups=[r["id"] for r in rows[128:]],binding=binding,
                    method="ridge",reg_lambda=.01,seed=SEED)
        bridge,geo=fit_bridge(x,y,**kwargs)
        grouped=group_indices(dr)
        swapped=shift_groups(rows[:128])
        wy=y.copy()
        for key,other in swapped.items():
            wy[grouped[key]]=y[grouped[other]]
        wrong,wgeo=fit_bridge(x,wy,**kwargs)
        report.update(bridge_fit=True,geometry=geo,wrong_geometry=wgeo,
                      bridge_sha256=bridge.save(out/"bridge.npz"),wrong_sha256=wrong.save(out/"wrong.npz"))
        np.savez_compressed(out/"pca.npz",donor_mean=dc,donor_basis=db,recipient_mean=rc,recipient_basis=rb)
        report["pca_sha256"]=v.sha(out/"pca.npz")
        good=bridge.apply(x,binding=binding);bad=wrong.apply(x,binding=binding)
        mean=y[fit_idx].mean(0)
        shift=shift_groups(rows[128:])
        records={arm:{} for arm in ARMS}
        rng=np.random.default_rng(SEED)
        save("counterfactual")
        for row in rows[128:]:
            key=row["id"];other=shift[key]
            requested=lookup[other]
            ids=tok.encode(render(tok,requested["user"])+CUE,add_special_tokens=False)
            ix=grouped[key];wx=grouped[other]
            if len(ix)!=len(wx):
                raise ValueError("wrong donor length")
            directions=rng.normal(size=(8,32))
            def action(arm):
                def step(j,h):
                    if arm=="base" or j>=len(ix):
                        return None
                    if arm=="zero":
                        return np.zeros_like(h)
                    d=t.projected_delta(h,good[ix[j]],rc,rb)
                    if arm=="bridge":
                        return d
                    if arm=="random":
                        u=directions[j]@rb.T
                        return u*(np.linalg.norm(d)/np.linalg.norm(u))
                    mapped=mean if arm=="mean" else bad[ix[j]] if arm=="wrong_alignment" else good[wx[j]]
                    return t.projected_delta(h,mapped,rc,rb)
                return step
            base,bz=generate(model,tok,ids,action("base"),eos)
            zero,zz=generate(model,tok,ids,action("zero"),eos)
            if base!=zero or len(bz)!=len(zz) or any(not torch.equal(p,q) for p,q in zip(bz,zz,strict=True)):
                raise RuntimeError("zero-dose parity")
            for arm in ARMS:
                result=base if arm=="base" else generate(model,tok,ids,action(arm),eos)[0]
                records[arm][key]=dict(**result,desired=row["value"],requested=requested["value"],
                                      correct=result["answer"]==row["value"],
                                      copied_recipient=result["answer"]==requested["value"])
            print("T3C_COUNTERFACTUAL",key,flush=True)
        v.write(out/"records.json",records)
        metrics={arm:{str(n):sum(recs[r["id"]]["correct"] for r in rows[128:]
                                 if n==0 or len(str(r["value"]))==n) for n in (0,1,2,3)}
                 for arm,recs in records.items()}
        candidate=metrics["bridge"]["0"]
        gates={"minimum":candidate>=23,"net_gain":candidate-metrics["base"]["0"]>=8,
               "each_length":all(metrics["bridge"][str(n)]/sum(len(str(r["value"]))==n for r in rows[128:])>=.70
                                 for n in (1,2,3))}
        gates.update({"over_"+arm:candidate-metrics[arm]["0"]>=4 for arm in ARMS if arm!="bridge"})
        verify_sources()
        report.update(status="T3C_COUNTERFACTUAL_SUPPORTED" if all(gates.values()) else "T3C_COUNTERFACTUAL_NOT_SUPPORTED",
                      metrics=metrics,gates=gates,zero_parity=32,source_unchanged=True,
                      recipient_copy_hits={arm:sum(x["copied_recipient"] for x in recs.values()) for arm,recs in records.items()})
        save("complete")
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for n in ("model","prior","scorer","llama-src","out"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif all(getattr(a,n) is not None for n in ("model","prior","scorer","llama_src","out")):
        run(a)
    else:
        p.error("provide all paths or --self-test")
