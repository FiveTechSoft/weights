"""Native contextual residual compilation with no inference hooks or memory."""
import argparse
from pathlib import Path
import tempfile

import torch

from engine.repair_patch import model_id
from engine.nullspace_write import (build_nullspace_projector_from_samples,
    write_nullspace, matched_norm_placebo, fit_diagnostics)
from lab.probes.nullspace_k2w import c2w_multislot as m
from lab.probes.nullspace_k2w import c2w_kv_persist as p
from lab.probes.nullspace_k2w import c2w_kv_factor as kv

LAYERS=tuple(range(9,24))
CAP=.05


def hidden(out):
    return out[0] if isinstance(out,tuple) else out


@torch.no_grad()
def plain(model,ids):
    x=torch.tensor([ids],dtype=torch.long)
    z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite logits")
    return z.clone()


@torch.no_grad()
def teacher(model,ids,suffix_length):
    values,handles={},[]
    def hook(l):
        def collect(_mod,_args,out):
            if l in values:
                raise RuntimeError("repeated layer")
            values[l]=hidden(out)[0,-suffix_length:].detach().clone()
        return collect
    try:
        for l in LAYERS:
            handles.append(model.model.layers[l].register_forward_hook(hook(l)))
        plain(model,ids)
    finally:
        for h in handles:
            h.remove()
    if set(values)!=set(LAYERS) or any(not torch.isfinite(v).all() for v in values.values()):
        raise RuntimeError("invalid teacher capture")
    return values


@torch.no_grad()
def local(model,ids,l,need_residual=True):
    keys,states=[],[]
    block=model.model.layers[l]
    def pre(_mod,args):
        keys.append(args[0][0].detach().clone())
    def post(_mod,_args,out):
        states.append(hidden(out)[0].detach().clone())
    handles=[block.mlp.down_proj.register_forward_pre_hook(pre)]
    if need_residual:
        handles.append(block.register_forward_hook(post))
    try:
        plain(model,ids)
    finally:
        for h in handles:
            h.remove()
    if len(keys)!=1 or len(states)!=int(need_residual):
        raise RuntimeError("invalid local capture")
    return keys[0],states[0] if states else None


def normalize_pairs(K,R):
    scale=K.double().norm(dim=0).clamp_min(1e-12)
    return K.double()/scale,R.double()/scale


def self_test():
    K=torch.tensor([[3.,0.],[4.,2.]])
    R=torch.tensor([[5.,4.]])
    a,b=normalize_pairs(K,R)
    assert torch.allclose(a.norm(dim=0),torch.ones(2,dtype=torch.float64))
    assert torch.equal(b,torch.tensor([[1.,2.]],dtype=torch.float64))
    bare=torch.tensor([[10.,20.]])
    factual=torch.tensor([[110.,210.]])
    neutral=torch.tensor([[109.,212.]])
    assert torch.equal(contrast_target(bare,factual,neutral),torch.tensor([[11.,18.]]))
    print("C2W_NATIVE_DISTILL_SELF_TEST PASS")


def extras(tok,rows):
    result=[]
    for i,u in enumerate(m.k.UNKNOWN_ENTITIES):
        for j,t in enumerate((m.k.TEMPLATES[u["rel"]]["fit"][0],m.k.TEMPLATES[u["rel"]]["unseen"][0])):
            q=t.format(subj=u["subj"])
            result.append(dict(id=f"unknown-{i}-{j}",family="unknown",ids=tok.encode(q,add_special_tokens=False)))
    for family,cohort in (("same",m.k.SAME_REL_PRESERVE),("general",m.k.GENERAL_PRESERVE)):
        for i,(q,ans) in enumerate(cohort):
            ids=tok.encode(q,add_special_tokens=False)
            full=tok.encode(q+ans,add_special_tokens=False)
            if full[:len(ids)]!=ids or len(full)<=len(ids):
                raise ValueError("preservation boundary")
            result.append(dict(id=f"{family}-{i}",family=family,ids=ids,labels={w:full[len(ids)] for w in ("A","B")}))
    allrows=rows+result
    if len(allrows)!=127 or len({tuple(r["ids"]) for r in allrows})!=127:
        raise ValueError("invalid evaluation cohort")
    return allrows


@torch.no_grad()
def evaluate(model,rows):
    results={w:{} for w in ("A","B")}
    for r in rows:
        z=plain(model,r["ids"])
        for w in results:
            results[w][r["id"]]=m.score(z,r["labels"][w]) if "labels" in r else dict(prediction=int(z.argmax()))
    return results


def state_hashes(model):
    import hashlib
    return {name:hashlib.sha256(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()
            for name,t in model.state_dict().items()}


def contrast_target(bare, factual, neutral):
    if bare.shape!=factual.shape or bare.shape!=neutral.shape:
        raise ValueError("contrast alignment")
    result=(bare.double()+factual.double()-neutral.double()).to(bare.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite factual contrast")
    return result


@torch.no_grad()
def contrast_targets(model,fit,w):
    targets={}
    stats={l:{"raw2":0.,"contrast2":0.,"base2":0.,"dot":0.} for l in LAYERS}
    for r in fit:
        kv.aligned(r)
        length=len(r["ids"])
        b=teacher(model,r["ids"],length)
        f=teacher(model,r["teachers"][w],length)
        n=teacher(model,r["teachers"]["neutral"],length)
        targets[r["id"]]={l:contrast_target(b[l],f[l],n[l]) for l in LAYERS}
        pos=r["pos"]
        for l in LAYERS:
            base=b[l][pos:].double()
            raw=f[l][pos:].double()-base
            diff=f[l][pos:].double()-n[l][pos:].double()
            d=stats[l]
            d["raw2"]+=float(raw.square().sum())
            d["contrast2"]+=float(diff.square().sum())
            d["base2"]+=float(base.square().sum())
            d["dot"]+=float((raw*diff).sum())
    report={}
    for l,d in stats.items():
        raw,contrast,base=(d[k]**.5 for k in ("raw2","contrast2","base2"))
        report[str(l)]=dict(raw_relative_to_base=raw/max(base,1e-30),
            contrast_relative_to_base=contrast/max(base,1e-30),
            contrast_over_raw=contrast/max(raw,1e-30),
            cosine=d["dot"]/max(raw*contrast,1e-30))
    return targets,report


@torch.no_grad()
def run(out,contrast=False):
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="c2w-native-contrast-v1" if contrast else "c2w-native-distill-v1",status="INCONCLUSIVE",gradient_steps=0,
                weights_written=False,in_memory_edits_attempted=False,source_sha256=m.SOURCE,revision=m.REVISION,layers=list(LAYERS),
                architecture_extension=False,sealed_confirmation=False,oracle_entity_identity=False)
    def save(phase):
        report["phase"]=phase
        m.write(out/"report.json",report)
    try:
        save("source")
        root,tok,model=p.setup()
        state=m.digest(model)
        state_map=state_hashes(model)
        rows=p.extended_rows(tok)
        fit=[r for r in rows if r["family"]=="fit"]
        allrows=extras(tok,rows)
        calib=[tok.encode(q,add_special_tokens=False) for q in m.k.C0_CORPUS]
        if len(fit)!=40 or set(map(tuple,calib))&{tuple(r["ids"]) for r in allrows}:
            raise ValueError("fit/calibration overlap")
        m.write(out/"manifest.json",allrows)
        original={l:model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
        permitted={f"model.layers.{l}.mlp.down_proj.weight" for l in LAYERS}
        if not permitted<=set(state_map):
            raise ValueError("writer identity")
        def restore():
            for l,W in original.items():
                model.model.layers[l].mlp.down_proj.weight.copy_(W)
            if m.digest(model)!=state:
                raise RuntimeError("restore mismatch")
        def check_writer():
            current=state_hashes(model)
            if current.keys()!=state_map.keys() or any(current[n]!=v for n,v in state_map.items() if n not in permitted):
                raise RuntimeError("nonwriter changed")
            if any(not torch.isfinite(model.model.layers[l].mlp.down_proj.weight).all() for l in LAYERS):
                raise RuntimeError("nonfinite writer")
        baseline=evaluate(model,allrows)
        candidates,diagnostics={},{}
        report["diagnostics"]=diagnostics
        if contrast:
            report["contrast_geometry"]={}
        evaluations={"base":baseline}
        for w in ("A","B"):
            restore()
            save("capture_"+w)
            if contrast:
                targets,geometry=contrast_targets(model,fit,w)
                report["contrast_geometry"][w]=geometry
            else:
                targets={r["id"]:teacher(model,r["teachers"][w],len(r["ids"])) for r in fit}
            placebo_weights={}
            diagnostics[w]={}
            try:
                for l in LAYERS:
                    save(f"compile_{w}_{l}")
                    W=model.model.layers[l].mlp.down_proj.weight
                    X=torch.cat([local(model,ids,l,False)[0] for ids in calib],dim=0)
                    projector=build_nullspace_projector_from_samples(X,variance_keep=.95,max_preserve_frac=.70)
                    keys,residuals=[],[]
                    for r in fit:
                        x,h=local(model,r["ids"],l)
                        pos=r["pos"]
                        if not 0<=pos<len(x) or h.shape!=targets[r["id"]][l].shape:
                            raise ValueError("unaligned fit state")
                        keys.append(x[pos:])
                        residuals.append(targets[r["id"]][l][pos:]-h[pos:])
                    K,R=normalize_pairs(torch.cat(keys).T,torch.cat(residuals).T)
                    delta=write_nullspace(W,K,R,projector,lam=.05)
                    norm=float(delta.double().norm())
                    limit=CAP*float(original[l].double().norm())
                    scale=min(1.,limit/max(norm,1e-30))
                    report["in_memory_edits_attempted"]=True
                    W.add_(delta*scale)
                    realized=W-original[l]
                    d=fit_diagnostics(original[l],realized,K,R,projector.U_preserve)
                    d.update(cap_scale=scale,fit_positions=K.shape[1],preserved_rank=projector.U_preserve.shape[1])
                    if d["delta_rel_norm"]>.050001 or not torch.isfinite(W).all():
                        raise RuntimeError("realized cap/nonfinite failure")
                    diagnostics[w][str(l)]=d
                    placebo_weights[l]=original[l]+matched_norm_placebo(realized,projector,seed=m.SEED+l)
                    del X,projector,K,R,delta
                check_writer()
                candidates[w]={l:model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in LAYERS}
                evaluations[w]=evaluate(model,allrows)
                restore()
                for l,W in placebo_weights.items():
                    model.model.layers[l].mlp.down_proj.weight.copy_(W)
                    got=float((W-original[l]).double().norm())
                    want=float((candidates[w][l]-original[l]).double().norm())
                    if abs(got-want)>1e-5*max(want,1e-6):
                        raise RuntimeError("placebo norm mismatch")
                check_writer()
                evaluations["placebo_"+w]=evaluate(model,allrows)
            finally:
                restore()
            del targets,placebo_weights
        metrics,gates={},{}
        for w,other in (("A","B"),("B","A")):
            arms={a:evaluations[name][w] for a,name in (("base","base"),("native",w),("wrong",other),("placebo","placebo_"+w))}
            metrics[w]=p.summarize(rows,{a:{r["id"]:s[r["id"]] for r in rows} for a,s in arms.items()})
            q=metrics[w]
            gates[w+"_fit"]=q["native"]["fit"]["hits"]>=36
            for fam in ("unseen","fresh"):
                n=q["native"][fam]["hits"]
                gates[w+"_"+fam]=n>=14
                for a in ("base","wrong","placebo"):
                    gates[w+"_"+fam+"_vs_"+a]=n-q[a][fam]["hits"]>=10
                gates[w+"_"+fam+"_margin"]=q["native"][fam]["median_margin_delta"]>0
            labels={r["labels"][w] for r in rows}
            unknown=[r["id"] for r in allrows if r["family"]=="unknown"]
            counts={a:sum(s[i]["prediction"] in labels for i in unknown) for a,s in arms.items()}
            metrics[w]["unknown"]=counts
            gates[w+"_unknown"]=counts["native"]<=counts["base"]
            for fam in ("same","general"):
                ids=[r["id"] for r in allrows if r["family"]==fam]
                bh=sum(arms["base"][i]["correct"] for i in ids)
                kept=sum(arms["base"][i]["correct"] and arms["native"][i]["correct"] for i in ids)
                metrics[w][fam]=dict(base_hits=bh,retained=kept,total=len(ids))
                gates[w+"_"+fam]=bh>=6 and kept>=.95*bh
        m.write(out/"oracle.json",evaluations)
        report.update(metrics=metrics,gates=gates,diagnostics=diagnostics)
        save("evaluated")
        if all(gates.values()):
            from transformers import AutoModelForCausalLM
            cold={}
            for w in ("A","B"):
                try:
                    for l,W in candidates[w].items():
                        model.model.layers[l].mlp.down_proj.weight.copy_(W)
                    check_writer()
                    with tempfile.TemporaryDirectory(prefix="c2w-native-") as tmp:
                        model.save_pretrained(tmp,safe_serialization=True)
                        reloaded=AutoModelForCausalLM.from_pretrained(tmp,local_files_only=True,
                                trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
                        if m.digest(reloaded)!=m.digest(model):
                            raise RuntimeError("cold state mismatch")
                        for r in allrows:
                            if not torch.equal(plain(model,r["ids"]),plain(reloaded,r["ids"])):
                                raise RuntimeError("cold logits mismatch")
                        cold[w]=dict(rows=len(allrows),max_abs=0.,state_sha256=m.digest(reloaded))
                        del reloaded
                finally:
                    restore()
            report.update(status="NATIVE_CONTRAST_SUPPORTED" if contrast else "NATIVE_DISTILL_SUPPORTED",weights_written=True,temporary_checkpoints_only=True,cold=cold)
        else:
            report["status"]="NATIVE_CONTRAST_NOT_SUPPORTED" if contrast else "NATIVE_DISTILL_NOT_SUPPORTED"
        if m.digest(model)!=state or model_id(root)!=m.SOURCE:
            raise RuntimeError("source changed")
        report.update(state_unchanged=True,source_unchanged=True)
        save("complete")
        print("C2W_NATIVE_CONTRAST_RESULT" if contrast else "C2W_NATIVE_DISTILL_RESULT",report["status"],metrics,gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path)
    a.add_argument("--self-test",action="store_true")
    a.add_argument("--contrast",action="store_true")
    args=a.parse_args()
    if args.self_test:
        self_test()
    elif args.out:
        run(args.out.resolve(),contrast=args.contrast)
    else:
        a.error("provide --out or --self-test")
