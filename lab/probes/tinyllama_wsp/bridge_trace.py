"""T3B: donor-assisted numeric answer interface; not autonomous arithmetic."""
import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

from engine.modality_bridge import fit_bridge
from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp import verify_trace as v

TRACE={
    "captures.npz":"0f14b52c401d5632517fad6d02901b560a328dfd5863ab8149c3428b6c4ae15e",
    "report.json":"f37b64197c742659856747549a322314b976f3d76e08daa3c961195d007b523a",
    "requests.json":"7faf47af8e6b2a7cc143453b10e95c79c8b05d29a60d79c3b053a7f3e2a22fa7",
}
SOURCE="494ad841dd48da724f17a87323083bd96663fd3fa69548be14107ecec1c182bc"
SEED=20261203
CUE="The answer is "
ARMS=("base","answer_bridge","prompt_bridge","mean","wrong_alignment","wrong_donor","random")


def anchors():
    rng=np.random.default_rng(SEED)
    values=rng.permutation(np.arange(200,360)).tolist()
    return [dict(id=f"copy-{n}",value=n,user=f"Copy this integer exactly: {n}.",
                 split="fit" if i<128 else "heldout") for i,n in enumerate(values)]


def boundary(tok,prefix,value):
    ids=tok.encode(prefix,add_special_tokens=False)
    full=tok.encode(prefix+str(value),add_special_tokens=False)
    if not ids or full[:len(ids)]!=ids or len(full)<=len(ids):
        raise ValueError("unstable numeric anchor token boundary")
    return ids,full[len(ids)]


def render(tok,user,donor=False):
    return tok.apply_chat_template([{"role":"user","content":user}],tokenize=False,
                 add_generation_prompt=True,**({"enable_thinking":True} if donor else {}))


def anchor_requests(tok,rows):
    requests=[]
    for r in rows:
        pre=render(tok,r["user"],True)
        full=pre+f"<think></think>{r['value']}\n\nFINAL: "
        ids,expected=boundary(tok,full,r["value"])
        pre_ids=tok.encode(pre,add_special_tokens=False)
        if ids[:len(pre_ids)]!=pre_ids or len(ids)<=len(pre_ids):
            raise ValueError("unstable donor prefill")
        requests.append(dict(id=r["id"],prefill=len(pre_ids),ids=ids,expected=expected))
    return requests


def check_trace(a):
    if any(v.sha(a.trace/n)!=h for n,h in TRACE.items()):
        raise ValueError("T3A frozen digest")
    rep=v.read(a.trace/"report.json")
    if rep["status"]!="T3A_TRACE_CAPTURE_SUPPORTED" or rep["next_token_parity"]!=126:
        raise ValueError("T3A not supported")
    requests=v.read(a.trace/"requests.json")
    with np.load(a.trace/"captures.npz",allow_pickle=False) as archive:
        x=archive["features"]
        ids=archive["ids"].tolist()
    if x.shape!=(126,4096) or x.dtype!=np.float32 or not np.isfinite(x).all() or ids!=[r["id"] for r in requests] or len(set(ids))!=126:
        raise ValueError("capture schema")
    donor=v.read(a.prior/"records.json")["donor"]
    for r in requests:
        ref=donor[r["row"]]
        k=len(r["ids"])-len(ref["prompt_ids"])
        if k<0 or r["ids"]!=ref["prompt_ids"]+ref["generated_ids"][:k] or r["expected"]!=ref["generated_ids"][k]:
            raise ValueError("capture trace binding")
    return dict(zip(ids,x.astype(np.float64),strict=True))


def read_anchors(out,requests):
    log=(out/"runtime.log").read_text()
    if "TRACE_PARITY 2/2 repeat; 2/2 no-hook; width 4096" not in log:
        raise ValueError("anchor replay parity")
    lines=(out/"anchor_residuals.tsv").read_text().splitlines()
    if len(lines)!=160:
        raise ValueError("anchor denominator")
    x=[]; records=[]
    for r,line in zip(requests,lines,strict=True):
        f=line.split("\t")
        if len(f)!=4099 or f[0]!=r["id"] or int(f[2])!=len(r["ids"]):
            raise ValueError("anchor capture binding")
        arr=np.array(f[3:],dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("nonfinite anchor")
        pred=int(f[1])
        x.append(arr)
        records.append(dict(id=r["id"],expected=r["expected"],prediction=pred,correct=pred==r["expected"]))
    return np.stack(x).astype(np.float64),records


def answer(text,stop):
    m=re.fullmatch(r"\s*([+-]?[0-9]+)\s*\.?\s*",text)
    return int(m[1]) if m and stop!="cap" else None


@torch.inference_mode()
def generate(model,tok,ids,layer,delta):
    visits=[]
    def hook(_module,_args,out):
        h=out[0] if isinstance(out,tuple) else out
        visits.append(h.shape[1])
        if delta is None:
            return None
        w=h.clone()
        w[0,-1]+=torch.as_tensor(delta,dtype=w.dtype)
        if not torch.isfinite(w).all():
            raise ValueError("nonfinite intervention")
        return (w,*out[1:]) if isinstance(out,tuple) else w
    x=torch.tensor([ids],dtype=torch.long)
    handle=model.model.layers[layer].register_forward_hook(hook)
    try:
        o=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=True)
    finally:
        handle.remove()
    if visits!=[len(ids)]:
        raise ValueError("prefill intervention visit")
    first=o.logits[0,-1].float().clone()
    eos=model.generation_config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos or [tok.eos_token_id])
    gen=[]; stop="cap"; raw=""
    for j in range(8):
        z=o.logits[0,-1].float()
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite generation logits")
        n=int(z.argmax())
        gen.append(n)
        if n in eos:
            stop="eog"
            break
        raw=tok.decode(gen,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        if re.search(r"[0-9][^0-9]",raw):
            stop="delimiter"
            break
        if j<7:
            o=model(input_ids=torch.tensor([[n]]),past_key_values=o.past_key_values,
                    attention_mask=torch.ones((1,len(ids)+len(gen)),dtype=torch.long),use_cache=True)
    return dict(generated_ids=gen,text=raw,stop=stop,answer=answer(raw,stop)),first


def self_test():
    rows=anchors()
    assert len(rows)==160 and len({r["value"] for r in rows})==160
    assert sum(r["split"]=="fit" for r in rows)==128
    assert answer(" 47.","delimiter")==47
    assert answer("47","eog")==47
    assert answer("47","cap") is None
    assert answer("47 because","delimiter") is None
    rng=np.random.default_rng(42)
    x=rng.normal(size=(128,64))
    c,b=t.pca(x)
    h=x[0]; target=rng.normal(size=32)
    assert np.allclose((h+t.projected_delta(h,target,c,b)-c)@b,target)
    print("T3B_SELF_TEST PASS")


def run(a):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t3b-numeric-copy-v1",status="INCONCLUSIVE",gradient_steps=0,
                weights_written=False,oracle_donor_trace=True,native_compilation=False,
                sealed_confirmation=False,bridge_fit=False)
    def save(phase):
        report["phase"]=phase
        v.write(out/"report.json",report)
        print("T3B_PHASE",phase,flush=True)
    try:
        v.check_inputs(a)
        trace=check_trace(a)
        ref=v.read(a.prior/"report.json")
        if ref["status"]!="T2R_MIMO_ADMITTED":
            raise ValueError("donor admission")
        rows=v.read(a.prior/"manifest.json")
        ar=anchors()
        if len(rows)!=64 or set(r["answer"] for r in rows)&set(r["value"] for r in ar):
            raise ValueError("anchor answer overlap")
        v.write(out/"anchors.json",ar)
        save("donor_copy")
        expected=ref["donor_tokenizer"]["files"]
        donor_root=Path(snapshot_download(v.DONOR,revision=v.REVISION,allow_patterns=list(expected)))
        if any(v.sha(donor_root/n)!=h for n,h in expected.items()):
            raise ValueError("tokenizer fingerprint")
        donor_tok=AutoTokenizer.from_pretrained(str(donor_root),local_files_only=True,trust_remote_code=False)
        requests=anchor_requests(donor_tok,ar)
        v.write(out/"anchor_requests.json",requests)
        req=out/"anchor_requests.tsv"
        req.write_text("".join(f"{r['id']}\t{r['prefill']}\t{r['expected']}\t"+" ".join(map(str,r["ids"]))+"\n"
                           for r in requests),encoding="utf-8")
        with (out/"runtime.log").open("w") as log:
            subprocess.run([str(a.scorer.resolve()),str(a.model.resolve()),str(req),
                           str(out/"anchor_residuals.tsv"),"anchors"],stdout=log,stderr=log,check=True)
        dh,dr=read_anchors(out,requests)
        del donor_tok
        save("recipient_copy")
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!=SOURCE or meta["layer"]!=13 or meta["hidden_size"]!=2048:
            raise ValueError("recipient interface")
        report["recipient"]=meta
        rh=[]; rr=[]
        for r in ar:
            ids,expected_id=boundary(tok,render(tok,r["user"])+CUE,r["value"])
            z,h=t.forward(model,ids,13)
            pred=int(z.argmax())
            rh.append(h)
            rr.append(dict(id=r["id"],ids=ids,expected=expected_id,prediction=pred,correct=pred==expected_id))
        rh=np.stack(rh)
        v.write(out/"anchor_records.json",dict(donor=dr,recipient=rr))
        np.savez_compressed(out/"anchor_captures.npz",donor=dh,recipient=rh)
        report["anchor_capture_sha256"]=v.sha(out/"anchor_captures.npz")
        report["anchor_hits"]={arm:{split:sum(r["correct"] for r in recs[sl]) for split,sl in (
            ("fit",slice(0,128)),("heldout",slice(128,None)))} for arm,recs in (("donor",dr),("recipient",rr))}
        if min(d["heldout"] for d in report["anchor_hits"].values())<29:
            t.verify(root,model,meta)
            v.check_inputs(a)
            report.update(status="T3B_COPY_INTERFACE_NOT_ADMITTED",source_unchanged=True)
            save("complete")
            return
        save("fit")
        dc,dp=t.pca(dh[:128]); rc,rp=t.pca(rh[:128])
        x=(dh-dc)@dp; y=(rh-rc)@rp
        groups=[r["id"] for r in ar]
        binding=dict(source_sha256=v.MODEL_SHA,target_sha256=SOURCE,feature="copy anchor PCA32 layer20 to layer13",
                     layer=13,hook="post_block_last_token",visit=0)
        kwargs=dict(groups=groups,train_groups=groups[:128],test_groups=groups[128:],binding=binding,
                    method="ridge",reg_lambda=.01,seed=SEED)
        bridge,geo=fit_bridge(x,y,**kwargs)
        wy=y.copy(); wy[:128]=np.roll(wy[:128],1,axis=0)
        wrong,wgeo=fit_bridge(x,wy,**kwargs)
        report.update(bridge_fit=True,geometry=geo,wrong_geometry=wgeo,
                      bridge_sha256=bridge.save(out/"bridge.npz"),wrong_sha256=wrong.save(out/"wrong.npz"))
        np.savez_compressed(out/"pca.npz",donor_mean=dc,donor_basis=dp,recipient_mean=rc,recipient_basis=rp)
        report["pca_sha256"]=v.sha(out/"pca.npz")
        def mapped(feature,adapter):
            return adapter.apply(((feature-dc)@dp)[None,:],binding=binding)[0]
        available=[r["id"] for r in rows if r["id"]+"-answer" in trace]
        if len(available)!=62:
            raise ValueError("answer capture count")
        shifted=dict(zip(available,available[1:]+available[:1],strict=True))
        records={arm:{} for arm in ARMS}
        rng=np.random.default_rng(SEED)
        save("causal")
        for r in rows:
            key=r["id"]
            # The recipient sees the original user question and a fixed cue only.
            ids=tok.encode(render(tok,r["user"])+CUE,add_special_tokens=False)
            _,h=t.forward(model,ids,13)
            base,z=generate(model,tok,ids,13,None)
            zero,z0=generate(model,tok,ids,13,np.zeros_like(h))
            if not torch.equal(z,z0) or base!=zero:
                raise RuntimeError("zero-dose parity")
            prompt_delta=t.projected_delta(h,mapped(trace[key+"-prompt"],bridge),rc,rp)
            changes=dict(prompt_bridge=prompt_delta)
            if key in shifted:
                feature=trace[key+"-answer"]
                delta=t.projected_delta(h,mapped(feature,bridge),rc,rp)
                direction=rng.normal(size=32)
                norm=float(np.linalg.norm(delta))
                rand=direction@rp.T*(norm/np.linalg.norm(direction))
                if not np.isclose(np.linalg.norm(rand),norm,rtol=1e-10,atol=1e-10):
                    raise ValueError("random norm mismatch")
                changes.update(answer_bridge=delta,mean=t.projected_delta(h,y[:128].mean(0),rc,rp),
                      wrong_alignment=t.projected_delta(h,mapped(feature,wrong),rc,rp),
                      wrong_donor=t.projected_delta(h,mapped(trace[shifted[key]+"-answer"],bridge),rc,rp),
                      random=rand)
            records["base"][key]=dict(**base,norm=0.,relative_norm=0.,correct=base["answer"]==r["answer"])
            for arm in ARMS[1:]:
                change=changes.get(arm)
                result=base if change is None else generate(model,tok,ids,13,change)[0]
                norm=0. if change is None else float(np.linalg.norm(change))
                records[arm][key]=dict(**result,norm=norm,relative_norm=norm/max(float(np.linalg.norm(h)),1e-30),
                                      correct=result["answer"]==r["answer"])
            print("T3B_CAUSAL",key,flush=True)
        metrics={arm:{g:sum(recs[r["id"]]["correct"] for r in rows if g=="all" or r["op"]==g)
                      for g in ("all","+","-")} for arm,recs in records.items()}
        candidate=metrics["answer_bridge"]["all"]
        gates={"minimum":candidate>=45,"each_op":min(metrics["answer_bridge"][g] for g in ("+","-"))>=23,
               "net_gain":candidate-metrics["base"]["all"]>=8}
        gates.update({"over_"+arm:candidate-metrics[arm]["all"]>=7 for arm in ARMS if arm!="answer_bridge"})
        v.write(out/"records.json",records)
        t.verify(root,model,meta)
        v.check_inputs(a)
        check_trace(a)
        if any(v.sha(donor_root/n)!=h for n,h in expected.items()):
            raise ValueError("tokenizer changed")
        report.update(status="T3B_NUMERIC_BRIDGE_SUPPORTED" if all(gates.values()) else "T3B_NUMERIC_BRIDGE_NOT_SUPPORTED",
                      metrics=metrics,gates=gates,zero_parity=64,source_unchanged=True,
                      unavailable=sorted(set(r["id"] for r in rows)-set(available)))
        save("complete")
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for n in ("model","prior","trace","scorer","llama-src","out"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif all(getattr(a,n) is not None for n in ("model","prior","trace","scorer","llama_src","out")):
        run(a)
    else:
        p.error("provide all paths or --self-test")
