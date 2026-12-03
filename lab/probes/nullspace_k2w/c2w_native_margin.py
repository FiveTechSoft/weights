"""Native gradient-free decision-margin compiler; no contextual hidden targets."""
import argparse
from pathlib import Path
import tempfile

import torch

from engine.repair_patch import model_id
from engine.nullspace_write import build_nullspace_projector_from_samples, matched_norm_placebo
from lab.probes.nullspace_k2w import c2w_multislot as m
from lab.probes.nullspace_k2w import c2w_prefix_factor as f
from lab.probes.nullspace_k2w import c2w_kv_factor as kv
from lab.probes.nullspace_k2w import c2w_kv_persist as p
from lab.probes.nullspace_k2w import c2w_native_distill as d

LAYER=23
CAP=.05
SWEEPS=32


def rms(h,eps):
    return (h.float().square().mean(dim=-1,keepdim=True)+eps).sqrt()


def raw_scores(h,u):
    return h.float()@u.T


def reconstructed_logits(h,u,eps):
    return raw_scores(h,u)/rms(h,eps)


def worst_rivals(scores,labels):
    target=scores.gather(1,labels[:,None]).squeeze(1)
    other=scores.clone()
    other.scatter_(1,labels[:,None],-torch.inf)
    rival_score,rivals=other.max(dim=1)
    return target-rival_score,rivals


def solve(K,H,U,labels,Kp,eps,limit):
    """Fixed cyclic halfspace corrections in the projected key span."""
    K,H,Kp=K.double(),H.double(),Kp.double()
    if K.shape!=Kp.shape or H.shape[0]!=K.shape[1] or H.shape[1]!=U.shape[1]:
        raise ValueError("solver dimensions")
    G=Kp.T@Kp
    cross=Kp.T@K
    if not torch.allclose(cross,G,atol=1e-8,rtol=1e-8):
        raise ValueError("key projection inconsistency")
    if float(cross.diagonal().min())<=1e-20:
        raise ValueError("degenerate protected key")
    Z=torch.zeros(H.shape[1],K.shape[1],dtype=torch.float64)
    target_margin=rms(H,eps).squeeze(1).double()
    trace=[]
    for sweep in range(SWEEPS+1):
        states=H+cross.T@Z.T
        margins,rivals=worst_rivals(raw_scores(states,U),labels)
        norm=float((Z*(Z@G)).sum().clamp_min(0).sqrt())
        violations=int((margins.double()<target_margin).sum())
        trace.append(dict(sweep=sweep,violations=violations,raw_min_margin=float(margins.min()),
                          predicted_hits=int((margins>0).sum()),delta_norm=norm))
        if not violations or sweep==SWEEPS:
            break
        for i in range(len(labels)):
            diff=U[int(labels[i])].double()-U[int(rivals[i])].double()
            state=H[i]+Z@cross[:,i]
            violation=float(target_margin[i]-diff@state)
            den=float(diff.square().sum()*cross[i,i])
            if den<=1e-20:
                raise ValueError("degenerate vocabulary contrast")
            if violation>0:
                Z[:,i].add_(diff,alpha=violation/den)
        norm=float((Z*(Z@G)).sum().clamp_min(0).sqrt())
        if norm>limit:
            Z.mul_(limit/norm)
    delta=Z@Kp.T
    if not torch.isfinite(delta).all():
        raise ValueError("nonfinite solution")
    return delta,trace


def self_test():
    K=torch.eye(2,dtype=torch.float64)
    H=torch.zeros(2,2,dtype=torch.float64)
    U=torch.eye(2)
    labels=torch.tensor([0,1])
    delta,trace=solve(K,H,U,labels,K,1e-6,1.)
    margins,_=worst_rivals(raw_scores(H+K.T@delta.T,U),labels)
    assert bool((margins>0).all()) and trace[-1]["violations"]==0
    assert float(delta.norm())<=1.
    print("C2W_NATIVE_MARGIN_SELF_TEST PASS")


@torch.no_grad()
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="c2w-native-margin-v1",status="INCONCLUSIVE",source_sha256=m.SOURCE,
        revision=m.REVISION,layers=[LAYER],gradient_steps=0,in_memory_edits_attempted=False,
        weights_written=False,architecture_extension=False,sealed_confirmation=False,
        oracle_entity_identity=False,label_directed=True)
    def save(phase):
        report["phase"]=phase
        m.write(out/"report.json",report)
    try:
        save("source")
        root,tok,model=p.setup()
        state=m.digest(model)
        state_map=d.state_hashes(model)
        rows=p.extended_rows(tok)
        fit=[r for r in rows if r["family"]=="fit"]
        allrows=d.extras(tok,rows)
        calib=[tok.encode(q,add_special_tokens=False) for q in m.k.C0_CORPUS]
        if len(fit)!=40 or set(map(tuple,calib))&{tuple(r["ids"]) for r in allrows}:
            raise ValueError("calibration overlap or denominator")
        m.write(out/"manifest.json",allrows)
        W=model.model.layers[LAYER].mlp.down_proj.weight
        original=W.detach().clone()
        permitted=f"model.layers.{LAYER}.mlp.down_proj.weight"
        if permitted not in state_map:
            raise ValueError("writer identity")
        def restore():
            W.copy_(original)
            if m.digest(model)!=state:
                raise RuntimeError("restore mismatch")
        def check_writer():
            current=d.state_hashes(model)
            if current.keys()!=state_map.keys() or any(current[n]!=v for n,v in state_map.items() if n!=permitted):
                raise RuntimeError("nonwriter changed")
            if not torch.isfinite(W).all():
                raise RuntimeError("nonfinite weight")
        norm=model.model.norm
        if model.lm_head.bias is not None or not hasattr(norm,"variance_epsilon"):
            raise ValueError("unsupported final interface")
        eps=float(norm.variance_epsilon)
        if not eps>0 or norm.weight.shape!=(W.shape[0],):
            raise ValueError("invalid RMSNorm")
        U=(model.lm_head.weight.detach()*norm.weight.detach()[None,:]).contiguous()
        if U.shape!=(model.config.vocab_size,W.shape[0]) or U.dtype!=torch.float32 or not torch.isfinite(U).all():
            raise ValueError("invalid effective output embedding")
        save("fit_capture")
        keys,states,preflight,targets=[],[],{},{"A":[],"B":[]}
        for r in fit:
            x,h=d.local(model,r["ids"],LAYER)
            keys.append(x[-1])
            states.append(h[-1])
            actual=d.plain(model,r["ids"])
            predicted=reconstructed_logits(h[-1:],U,eps)[0]
            preflight[r["id"]]=f.parity(actual,predicted)
            _,slot=kv.aligned(r)
            for w in targets:
                y=r["teachers"][w][slot]
                if y!=r["labels"][w]:
                    raise ValueError("donor answer token mismatch")
                targets[w].append(y)
        report["preflight"]=preflight
        if not all(v["passed"] for v in preflight.values()):
            raise ValueError("final interface parity")
        K=torch.stack(keys).T.contiguous()
        H=torch.stack(states)
        X=torch.cat([d.local(model,ids,LAYER,False)[0] for ids in calib],dim=0)
        projector=build_nullspace_projector_from_samples(X,variance_keep=.95,max_preserve_frac=.70)
        Kp=projector.project(K)
        limit=CAP*float(original.double().norm())
        baseline=d.evaluate(model,allrows)
        evaluations={"base":baseline}
        candidates={}
        report["solver"]={}
        report["fit_parity"]={}
        for w in ("A","B"):
            restore()
            save("solve_"+w)
            labels=torch.tensor(targets[w],dtype=torch.long)
            delta,trace=solve(K,H,U,labels,Kp,eps,limit)
            report["solver"][w]=dict(trace=trace,fit_rows=len(fit),
                                    preserved_rank=projector.U_preserve.shape[1])
            try:
                report["in_memory_edits_attempted"]=True
                W.add_(delta.to(W.dtype))
                realized=W-original
                realized_norm=float(realized.double().norm())
                P=projector.U_preserve
                drift=float((realized.double()@P).norm()/((original.double()@P).norm().clamp_min(1e-30)))
                ratio=realized_norm/float(original.double().norm())
                report["solver"][w].update(realized_relative_norm=ratio,protected_drift=drift)
                if ratio>.050001 or drift>1e-6:
                    raise RuntimeError("realized norm/protection guard")
                check_writer()
                new_H=H.double()+K.double().T@realized.double().T
                predicted=reconstructed_logits(new_H,U,eps)
                parity={r["id"]:f.parity(d.plain(model,r["ids"]),predicted[i]) for i,r in enumerate(fit)}
                report["fit_parity"][w]=parity
                if not all(v["passed"] for v in parity.values()):
                    raise RuntimeError("materialized final-interface parity")
                candidates[w]=W.detach().clone()
                evaluations[w]=d.evaluate(model,allrows)
                restore()
                W.add_(matched_norm_placebo(realized,projector,seed=m.SEED+LAYER))
                got=float((W-original).double().norm())
                if abs(got-realized_norm)>1e-5*max(realized_norm,1e-6):
                    raise RuntimeError("placebo norm mismatch")
                check_writer()
                evaluations["placebo_"+w]=d.evaluate(model,allrows)
            finally:
                restore()
        metrics,gates={},{}
        for w,other in (("A","B"),("B","A")):
            arms={a:evaluations[n][w] for a,n in (("base","base"),("native",w),("wrong",other),("placebo","placebo_"+w))}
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
        report.update(metrics=metrics,gates=gates)
        save("evaluated")
        if all(gates.values()):
            from transformers import AutoModelForCausalLM
            cold={}
            for w in ("A","B"):
                try:
                    W.copy_(candidates[w])
                    check_writer()
                    with tempfile.TemporaryDirectory(prefix="c2w-margin-") as tmp:
                        model.save_pretrained(tmp,safe_serialization=True)
                        reloaded=AutoModelForCausalLM.from_pretrained(tmp,local_files_only=True,
                                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
                        if m.digest(reloaded)!=m.digest(model):
                            raise RuntimeError("cold state mismatch")
                        for r in allrows:
                            if not torch.equal(d.plain(model,r["ids"]),d.plain(reloaded,r["ids"])):
                                raise RuntimeError("cold logits mismatch")
                        cold[w]=dict(rows=len(allrows),max_abs=0.,state_sha256=m.digest(reloaded))
                        del reloaded
                finally:
                    restore()
            report.update(status="NATIVE_MARGIN_SUPPORTED",weights_written=True,
                          temporary_checkpoints_only=True,cold=cold)
        else:
            report["status"]="NATIVE_MARGIN_NOT_SUPPORTED"
        if m.digest(model)!=state or model_id(root)!=m.SOURCE:
            raise RuntimeError("source changed")
        report.update(state_unchanged=True,source_unchanged=True)
        save("complete")
        print("C2W_NATIVE_MARGIN_RESULT",report["status"],metrics,gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path)
    a.add_argument("--self-test",action="store_true")
    args=a.parse_args()
    if args.self_test:
        self_test()
    elif args.out:
        run(args.out.resolve())
    else:
        a.error("provide --out or --self-test")
