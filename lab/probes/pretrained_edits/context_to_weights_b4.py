"""C2W B4: answer-independent identity code via native V, residual readout via MLP.

Both corrections are all-token linear maps, algebraically compilable into two
ordinary weights. Fit uses entity spans, evaluation uses only input token IDs.
No external runtime router, persistent edits, or H1-H4 scoring.
"""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b
from lab.probes.pretrained_edits import context_to_weights_b2 as b2
from lab.probes.pretrained_edits import context_to_weights_b3 as b3

LAYER=20
ARMS=("bridge","decoder_only","wrong_fact","random","encoder_only")
B3_DIGESTS={
    "report.json":"3bec4e76063f6119475507253b1d5678bf3ceec6bf4bcee4247e6bf7b4722f34",
    "manifest.json":"5fe756d7146007acac15148d1505696106f7bce16a6473906f9d542dde3c0a6c",
    "evaluation.json":"97bc7a1964b795642708233cf77ec61e5478cfcd6d9b9b5ed3bdf82c8a573d95",
}


def audit_b3(root):
    files={n:a.read(root/n) for n in B3_DIGESTS}
    if any(m.sha(v)!=B3_DIGESTS[n] for n,v in files.items()):
        raise ValueError("B3 evidence digest mismatch")
    r=files["report.json"]
    e=files["evaluation.json"]
    if (r["status"]!="B3_ORACLE_NOT_SUPPORTED" or r["selected_rule"] is not None
            or not all(r[k] for k in ("source_unchanged","state_unchanged","baseline_restored"))
            or e["native"] or e["base"]!=e["restored"]):
        raise ValueError("unexpected B3 result")
    return files["manifest.json"],e


def identity_codes(n,heads,head_dim,scale):
    """Fixed answer-independent orthogonal codes, replicated across KV heads."""
    if not 0<n<=head_dim or heads<=0 or not np.isfinite(scale) or scale<=0:
        raise ValueError("invalid code dimensions or scale")
    q,r=np.linalg.qr(np.random.default_rng(m.SEED).normal(size=(head_dim,n)))
    q=q*np.where(np.diag(r)<0,-1.,1.)
    result=np.tile(q.T,(1,heads))*(scale/np.sqrt(heads))
    return result


def factor(model,K,B,R):
    K=np.stack(K).astype(np.float64)
    B=np.concatenate(B,axis=0).astype(np.float64)
    R=np.stack(R).astype(np.float64)
    F,solve=b.dual_map(K,B)
    fit=b.fit_stats(F,R,K,B)
    return (torch.as_tensor(F,device=m.device(model),dtype=torch.float32),
            torch.as_tensor(R,device=m.device(model),dtype=torch.float32)),dict(solve=solve,fit=fit)


def fit_encoder(model,learn,indices,background,order):
    K,B,native,base_v=[],[],[],{}
    for row in learn:
        _,x,v=b3.capture_v(model,row["inputs"]["bare"],LAYER)
        j=indices[row["id"]]
        K.append(x[j].numpy())
        B.append(torch.cat([x[:j],x[j+1:]],dim=0).numpy())
        native.append(v[j])
        base_v[row["id"]]=v
    for i,ids in enumerate(background):
        _,x,v=b3.capture_v(model,ids,LAYER)
        B.append(x.numpy())
        base_v[f"background-{i}"]=v
    heads=model.config.num_key_value_heads
    dim=getattr(model.config,"head_dim",None) or model.config.hidden_size//model.config.num_attention_heads
    scale=float(np.median([float(x.norm()) for x in native]))
    codes=identity_codes(len(order),heads,dim,scale)
    R=[codes[order.index(row["entity"])] for row in learn]
    patch,stats=factor(model,K,B,R)
    stats.update(scale=scale,code_shape=list(codes.shape),codes_sha256=m.sha(codes.tolist()),
                 orthogonality_max_error=float(np.max(np.abs(codes@codes.T-scale**2*np.eye(len(order))))))
    entity_errors,background_deltas=[],[]
    with b3.native_hooks(model,{LAYER:patch}):
        for row,target in zip(learn,R):
            _,_,v=b3.capture_v(model,row["inputs"]["bare"],LAYER)
            delta=(v-base_v[row["id"]]).double().numpy()
            j=indices[row["id"]]
            entity_errors.append(delta[j]-target)
            background_deltas.append(np.concatenate([delta[:j],delta[j+1:]],axis=0))
        for i,ids in enumerate(background):
            _,_,v=b3.capture_v(model,ids,LAYER)
            background_deltas.append((v-base_v[f"background-{i}"]).double().numpy())
    bg=np.concatenate(background_deltas,axis=0)
    stats["measured_relative_fit_error"]=float(np.linalg.norm(entity_errors)/np.linalg.norm(R))
    stats["measured_background_rms"]=float(np.linalg.norm(bg)/np.sqrt(len(bg)))
    return patch,stats


def fit_decoder(model,learn,background,desired,encoder):
    K,B,R=[],[],[]
    with b3.native_hooks(model,encoder):
        for row in learn:
            _,x,h=b2.capture(model,row["inputs"]["bare"],LAYER)
            K.append(x[-1].numpy())
            B.append(x[:-1].numpy())
            R.append((desired[row["id"]]-h).numpy())
        for ids in background:
            _,x,_=b2.capture(model,ids,LAYER)
            B.append(x.numpy())
    return factor(model,K,B,R)


def gate(metrics):
    q=metrics["bridge"]
    gates=dict(learning=q["learning"]["facts"]>=8,development=q["development"]["facts"]>=6,
                decoder_advantage=q["development"]["facts"]-metrics["decoder_only"]["development"]["facts"]>=2,
                margin=q["development"]["median_margin_delta"]>0,
                preservation=q["preserve"]["baseline_hits"]>=20 and
                    q["preserve"]["retained"]==q["preserve"]["baseline_hits"])
    for arm in ("wrong_fact","random"):
        for group in ("learning","development"):
            gates[f"{arm}_{group}"]=q[group]["facts"]-metrics[arm][group]["facts"]>=4
    return gates


def run(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    from engine.repair_patch import model_id

    m.setup()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-b4-bridge",status="INCONCLUSIVE",layer=LAYER,model=m.MODEL,
                revision=m.REVISION,dtype="float32",device=args.device,torch=str(torch.__version__),
                transformers=transformers.__version__,weights_edited=False,online_only=True,
                oracle_routing=False,cache_specific_claim=False,behavior_certified=False)
    def checkpoint(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(out/"report.json",report)
        print("C2W_B4_PHASE",phase,flush=True)
    try:
        checkpoint("audit")
        root=Path(args.a12_run)
        fixture,old,entries=a.audit_a12(root)
        learn=[r for r in fixture if r["template"] in m.LEARNING]
        dev=[r for r in fixture if r["template"] in a.DIAGNOSTIC]
        a34,signals=b.audit_a34(Path(args.a34_run),learn)
        prior,prior_eval=b3.audit_b2(Path(args.b2_run))
        prior3,eval3=audit_b3(Path(args.b3_run))
        report["verified_captures"]=100
        bare={}
        for row in learn:
            cap=a.load_archive(root,entries[(row["id"],"bare")])
            bare[row["id"]]=cap[f"layer.{LAYER}.residual"]
        path=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=m.MODEL_SHA:
            raise ValueError("checkpoint fingerprint mismatch")
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        if m.sha(m.fixture(tok))!=a.FIXTURE_SHA:
            raise ValueError("fixture mismatch")
        preserve,excluded=b.preservation(tok)
        background=[m.encode(tok,"\n"+s) for s in b.BACKGROUND]
        rows=dict(learning=b.target_rows(learn),development=b.target_rows(dev),preserve=preserve)
        if (rows!=prior["rows"] or rows!=prior3["rows"] or background!=prior["background_ids"]
                or background!=prior3["background_ids"]):
            raise ValueError("previous cohort mismatch")
        indices={r["id"]:b2.entity_index(tok,r) for r in learn+dev}
        if indices!=prior["entity_indices_diagnostic_only"] or indices!=prior3["entity_indices_diagnostic_only"]:
            raise ValueError("previous entity positions mismatch")
        manifest=dict(rows=rows,background_ids=background,excluded=excluded,layer=LAYER,
                      entity_indices_fit_only=indices,arms=list(ARMS),b3_digests=B3_DIGESTS,
                      code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        m.write(out/"manifest.json",manifest)
        report["manifest_sha256"]=m.sha(manifest)
        checkpoint("load_recipient")
        model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval().to(args.device)
        original=m.state_hash(model)
        if (model.config.num_hidden_layers!=24 or model.config.model_type!="qwen2"
                or next(model.parameters()).dtype!=torch.float32
                or original!=old["state_sha256_before"] or original!=a34["state_sha256_before"]):
            raise ValueError("fresh state mismatch")
        checkpoint("baseline")
        base={g:b.score_rows(model,r,tok) for g,r in rows.items()}
        if base!=prior_eval["base"] or base!=eval3["base"] or base!={g:b.score_rows(model,r,tok) for g,r in rows.items()}:
            raise RuntimeError("previous baseline mismatch")
        report["base"]={g:b.summarize(rows[g],v,v) for g,v in base.items()}
        if report["base"]["preserve"]["hits"]!=35:
            raise ValueError("unexpected preservation baseline")
        for row in learn:
            _,_,h=b2.capture(model,row["inputs"]["bare"],LAYER)
            if not torch.equal(h,bare[row["id"]]):
                raise RuntimeError("bare state mismatch")
        order=[x[0] for x in m.FACTS]
        teacher={e:torch.stack([signals[r["id"]]["teacher_residual"] for r in learn if r["entity"]==e]).mean(0)
                 for e in order}
        rng=np.random.default_rng(m.SEED+LAYER)
        random={}
        for e in order:
            v=rng.normal(size=teacher[e].shape)
            random[e]=torch.from_numpy(v*(float(teacher[e].norm())/np.linalg.norm(v))).float()
        desired={}
        for arm in ARMS[:-1]:
            desired[arm]={}
            for row in learn:
                e=row["entity"]
                signal=random[e] if arm=="random" else teacher[b3.peer_entity(e) if arm=="wrong_fact" else e]
                desired[arm][row["id"]]=bare[row["id"]]+signal
        checkpoint("fit_encoder")
        encoder,fit=fit_encoder(model,learn,indices,background,order)
        E={LAYER:encoder}
        report["encoder_fit"]=fit
        report["geometry"]={}
        for name,patch in (("base",{}),("encoded",E)):
            keys={}
            with b3.native_hooks(model,patch):
                for row in learn+dev:
                    _,x,_=b2.capture(model,row["inputs"]["bare"],LAYER)
                    keys[(row["id"],LAYER)]=x
            report["geometry"][name]=b2.geometry(learn,dev,keys,indices,LAYER,"final")
        checkpoint("geometry_complete")
        print("C2W_B4_GEOMETRY",{k:v["entity_matches"] for k,v in report["geometry"].items()},flush=True)
        evaluations=dict(base=base,arms={})
        report["metrics"],report["decoder_fit"]={},{}
        candidate=None
        for arm in ARMS:
            checkpoint("fit_"+arm)
            active={} if arm=="decoder_only" else E
            dec={}
            if arm!="encoder_only":
                decoder,fit=fit_decoder(model,learn,background,desired[arm],active)
                dec={LAYER:decoder}
                report["decoder_fit"][arm]=fit
                if arm=="bridge":
                    candidate=decoder
            with b3.native_hooks(model,active),b2.installed(model,dec):
                scored={g:b.score_rows(model,r,tok) for g,r in rows.items()}
            evaluations["arms"][arm]=scored
            report["metrics"][arm]={g:b.summarize(rows[g],v,base[g]) for g,v in scored.items()}
            m.write(out/"evaluation.json",evaluations)
            checkpoint("complete_"+arm)
            print("C2W_B4_ARM",arm,{g:(v["hits"],v.get("facts"),v["retained"]) for g,v in report["metrics"][arm].items()},flush=True)
        gates=gate(report["metrics"])
        report["gates"]=gates
        restored={g:b.score_rows(model,r,tok) for g,r in rows.items()}
        evaluations["restored"]=restored
        m.write(out/"evaluation.json",evaluations)
        report["baseline_restored"]=restored==base
        report["source_unchanged"]=model_id(path)==m.MODEL_SHA
        report["state_unchanged"]=m.state_hash(model)==original
        if not all(report[k] for k in ("baseline_restored","source_unchanged","state_unchanged")):
            raise RuntimeError("restoration mismatch")
        if all(gates.values()):
            if candidate is None:
                raise RuntimeError("missing bridge factors")
            payload={"v_proj.F":encoder[0],"v_proj.R":encoder[1],
                     "down_proj.F":candidate[0],"down_proj.R":candidate[1]}
            report["candidate_factors"]=m.archive_capture(out/"captures"/"bridge-factors.safetensors",payload)
            report["status"]="B4_BRIDGE_SUPPORTED"
        else:
            report["status"]="B4_BRIDGE_NOT_SUPPORTED"
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        checkpoint("complete")
        print("C2W_B4_RESULT",report["status"],gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a12-run",required=True)
    parser.add_argument("--a34-run",required=True)
    parser.add_argument("--b2-run",required=True)
    parser.add_argument("--b3-run",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
