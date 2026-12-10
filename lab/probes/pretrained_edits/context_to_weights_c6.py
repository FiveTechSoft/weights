"""C6: an additional standard Qwen decoder layer; closed-form weights, no inference router."""
import argparse
import copy
from pathlib import Path
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b
from lab.probes.pretrained_edits import context_to_weights_b2 as b2
from lab.probes.pretrained_edits import context_to_weights_b5a as b5
from lab.probes.pretrained_edits import context_to_weights_c3 as c3
from lab.probes.pretrained_edits import context_to_weights_c5 as c5


@torch.inference_mode()
def capture(model,ids):
    seen=[]
    def hook(_module,args):
        seen.append(args[0][0].detach().cpu().contiguous().clone())
    h=model.model.norm.register_forward_pre_hook(hook)
    try:
        logits=m.direct(model,ids).cpu().clone()
    finally:
        h.remove()
    if len(seen)!=1 or len(seen[0])!=len(ids) or not torch.isfinite(seen[0]).all():
        raise ValueError("invalid pre-final residual")
    return seen[0],logits


def ridge(x,y,positive):
    x=np.asarray(x,dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    if y.ndim==1:
        y=y[:,None]
    p=np.asarray(positive,dtype=bool)
    if x.ndim!=2 or len(x)!=len(y) or len(p)!=len(x) or not p.any() or p.all():
        raise ValueError("invalid fit shapes/classes")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite fit")
    scale=float(np.sqrt(np.mean(np.sum(x*x,axis=1))))
    if scale<=0:
        raise ValueError("zero feature scale")
    weights=np.where(p,1./p.sum(),1./(~p).sum())
    root=np.sqrt(weights)
    z=x/scale*root[:,None]
    gram=z@z.T+.01*np.eye(len(z))
    condition=float(np.linalg.cond(gram))
    if not np.isfinite(condition) or condition>1e8:
        raise ValueError("fit condition")
    coeff=(z.T@np.linalg.solve(gram,y*root[:,None]))/scale
    pred=x@coeff
    if not np.isfinite(coeff).all():
        raise ValueError("nonfinite coefficient")
    return coeff.T,dict(condition=condition,scale=scale,
        positive=int(p.sum()),negative=int((~p).sum()),
        weighted_rmse=float(np.sqrt(np.sum(weights[:,None]*(pred-y)**2)/2)),
        positive_rmse=float(np.sqrt(np.mean((pred[p]-y[p])**2))),
        negative_rmse=float(np.sqrt(np.mean((pred[~p]-y[~p])**2))),
        coefficient_norm=float(np.linalg.norm(coeff)))


def factor_values(target):
    target=np.asarray(target,dtype=np.float64)
    if target.ndim!=2 or not np.isfinite(target).all() or len(target)!=10:
        raise ValueError("invalid target")
    _,s,v=np.linalg.svd(target,full_matrices=False)
    basis=v.T
    code=target@basis
    if not np.allclose(code@basis.T,target,rtol=1e-10,atol=1e-10):
        raise ValueError("value factor reconstruction")
    return code,basis,s


@torch.no_grad()
def clear_layer(layer):
    for p in layer.parameters():
        p.zero_()
    layer.input_layernorm.weight.fill_(1)
    layer.post_attention_layernorm.weight.fill_(1)


@torch.no_grad()
def install(layer,q,k,v,basis,dim):
    clear_layer(layer)
    attn=layer.self_attn
    coord=dim//2-1
    hidden=attn.q_proj.weight.shape[1]
    rank=basis.shape[1]
    if (q.shape!=(1,hidden) or k.shape!=(1,hidden) or v.shape!=(rank,hidden)
            or basis.shape[0]!=hidden or not 0<rank<=dim or dim%2):
        raise ValueError("native head geometry")
    for p in (attn.q_proj,attn.k_proj,attn.v_proj,attn.o_proj):
        if p.weight.dtype!=torch.float32:
            raise ValueError("native projection dtype")
    attn.q_proj.weight[coord].copy_(torch.from_numpy(q[0]))
    attn.k_proj.weight[coord].copy_(torch.from_numpy(k[0]))
    attn.v_proj.weight[:rank].copy_(torch.from_numpy(v))
    attn.o_proj.weight[:,:rank].copy_(torch.from_numpy(basis))
    if any(not torch.isfinite(p).all() for p in layer.parameters()):
        raise ValueError("nonfinite native layer")


def original_hashes(model):
    return {k:m.tensor_sha(v) for k,v in model.state_dict().items()}


def assert_original(model,hashes):
    current=model.state_dict()
    if any(k not in current or m.tensor_sha(current[k])!=v for k,v in hashes.items()):
        raise RuntimeError("original tensors changed")


def behavior_gates(metrics):
    g=c3.gate(metrics)
    for w,other in (("A","B"),("B","A")):
        q=metrics[w][w]
        rnd=metrics["random_"+w][w]
        for group in ("learning","development","fresh"):
            g[f"{w}_{group}_vs_random"]=q[group]["facts"]-rnd[group]["facts"]>=4
        g[f"{w}_fresh"]=q["fresh"]["facts"]>=6
        g[f"{w}_fresh_vs_neutral"]=q["fresh"]["facts"]-metrics["neutral"][w]["fresh"]["facts"]>=4
        g[f"{w}_fresh_vs_other"]=q["fresh"]["facts"]-metrics[other][w]["fresh"]["facts"]>=4
        g[f"{w}_other_relation"]=q["other_relation"]["retained"]>=19
    return g


def self_test():
    x=np.eye(4)
    p=np.array([True,True,False,False])
    y=np.array([1.,1.,-1.,-1.])
    coeff,stats=ridge(x,y,p)
    assert np.all((x@coeff.T).ravel()*y>0)
    assert stats["positive"]==2
    target=np.random.default_rng(42).normal(size=(10,16))
    code,basis,s=factor_values(target)
    np.testing.assert_allclose(code@basis.T,target,rtol=1e-10,atol=1e-10)
    assert len(s)==10
    print("C2W_C6_SELF_TEST PASS")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from engine.repair_patch import model_id

    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-c6-native-attention-layer",status="INCONCLUSIVE",
                source_sha256=m.MODEL_SHA,fixture_sha256=a.FIXTURE_SHA,
                architecture_expansion=True,original_weights_edited=False,
                external_router=False,external_cache=False,gradient_steps=0,
                heldout_scored=False,checkpoint_saved=False,cold_reload_verified=False)
    def save(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(output/"report.json",report)
        print("C2W_C6_PHASE",phase,flush=True)
    try:
        save("source")
        root=Path(snapshot_download(m.MODEL,revision=m.REVISION,
                      allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=m.MODEL_SHA:
            raise ValueError("source hash")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
        fixture=m.fixture(tok)
        if m.sha(fixture)!=a.FIXTURE_SHA:
            raise ValueError("fixture hash")
        rows,excluded=c3.cohorts(tok,fixture)
        rows+=c5.extra_rows(tok)
        if len(rows)!=129 or len({tuple(r["bare"]) for r in rows})!=129:
            raise ValueError("cohort identity")
        colors=set(fixture[0]["labels"].values())
        order=[e for e,_,_ in m.FACTS]
        learn=[r for r in fixture if r["template"] in m.LEARNING]
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if (model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24
                or next(model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu"):
            raise ValueError("recipient configuration")
        hashes=original_hashes(model)
        base_count=sum(p.numel() for p in model.parameters())
        save("capture_fit")
        hidden={}
        baseline={}
        for r in rows:
            h,logits=capture(model,r["bare"])
            baseline[r["id"]]=logits
            if r["family"]=="learning":
                hidden[r["id"]]=h
        targets={}
        for w in ("A","B","neutral"):
            signals={e:[] for e in order}
            for r in learn:
                h,_=capture(model,r["inputs"][w])
                signals[r["entity"]].append((h[-1]-hidden[r["id"]][-1]).double().numpy())
            targets[w]=np.stack([np.mean(signals[e],axis=0) for e in order])
        for wi,w in enumerate(("A","B")):
            rng=np.random.default_rng(m.SEED+wi)
            rnd=rng.normal(size=targets[w].shape)
            rnd*=np.linalg.norm(targets[w],axis=1,keepdims=True)/np.linalg.norm(rnd,axis=1,keepdims=True)
            targets["random_"+w]=rnd
        calibration=[t.format(entity=e) for e in order for t in b5.CALIBRATION]+list(b.BACKGROUND)
        ids=[m.encode(tok,"\n"+q) for q in calibration]
        if len(set(map(tuple,ids)))!=len(ids) or set(map(tuple,ids)) & {tuple(r["bare"]) for r in rows}:
            raise ValueError("calibration overlap")
        background=[capture(model,i)[0] for i in ids]
        assert_original(model,hashes)
        save("expand")
        cfg=copy.deepcopy(model.config)
        cfg.num_hidden_layers=25
        if getattr(cfg,"layer_types",None) is not None:
            cfg.layer_types=list(cfg.layer_types)+[cfg.layer_types[-1]]
            if len(cfg.layer_types)!=25:
                raise ValueError("layer type layout")
        cfg._attn_implementation="eager"
        expanded=AutoModelForCausalLM.from_config(cfg,dtype=torch.float32).eval()
        diff=expanded.load_state_dict(model.state_dict(),strict=False)
        layer=expanded.model.layers[24]
        if (len(expanded.model.layers)!=25 or diff.unexpected_keys or not diff.missing_keys
                or any(not k.startswith("model.layers.24.") for k in diff.missing_keys)):
            raise ValueError("unexpected expanded state layout")
        clear_layer(layer)
        assert_original(expanded,hashes)
        del model
        dim=getattr(cfg,"head_dim",None) or cfg.hidden_size//cfg.num_attention_heads
        if (dim!=64 or layer.self_attn.q_proj.weight.shape[0]!=cfg.num_attention_heads*dim
                or layer.self_attn.k_proj.weight.shape[0]!=cfg.num_key_value_heads*dim):
            raise ValueError("unexpected native head dimensions")
        report.update(original_parameters=base_count,expanded_parameters=sum(p.numel() for p in expanded.parameters()),
                      added_parameters=sum(p.numel() for p in layer.parameters()),head_dim=dim)
        save("zero_parity")
        for r in rows:
            if not torch.equal(m.direct(expanded,r["bare"]).cpu(),baseline[r["id"]]):
                raise RuntimeError("zero-layer baseline parity failed: "+r["id"])
        report["zero_parity"]=True
        # Construct only from original learning and calibration features.
        tensors=[]
        subjects=[]
        q_targets=[]
        k_targets=[]
        for r in learn:
            h=hidden[r["id"]]
            index=b2.entity_index(tok,r)
            for i,x in enumerate(h):
                tensors.append(x)
                subjects.append(order.index(r["entity"]) if i==index else -1)
                q_targets.append(np.sqrt(dim) if i==len(h)-1 else -np.sqrt(dim))
                k_targets.append(8. if i==index else 0. if i==0 else -8.)
        for h in background:
            for i,x in enumerate(h):
                tensors.append(x)
                subjects.append(-1)
                q_targets.append(-np.sqrt(dim))
                k_targets.append(0. if i==0 else -8.)
        with torch.inference_mode():
            x=layer.input_layernorm(torch.stack(tensors)).double().numpy()
        subjects=np.asarray(subjects)
        pos=subjects>=0
        q,kstats=ridge(x,q_targets,np.asarray(q_targets)>0)
        k,kfit=ridge(x,k_targets,pos)
        report["fit"]={"q":kstats,"k":kfit}
        base={r["id"]:c3.scores(baseline[r["id"]],r,tok) for r in rows}
        scores={}
        metrics={}
        candidate={}
        for arm,target in targets.items():
            save("fit_"+arm)
            code,basis,s=factor_values(target)
            desired=np.zeros((len(x),len(s)))
            desired[pos]=code[subjects[pos]]
            v,vfit=ridge(x,desired,pos)
            report["fit"][arm]=dict(v=vfit,singular_values=s.tolist())
            install(layer,q,k,v,basis,dim)
            assert_original(expanded,hashes)
            scored={}
            for r in rows:
                scored[r["id"]]=c3.scores(m.direct(expanded,r["bare"]),r,tok)
            scores[arm]=scored
            metrics[arm]={w:c5.behavior(rows,scored,base,colors,w) for w in ("A","B")}
            if arm in ("A","B"):
                candidate[arm]={n:t.detach().cpu().contiguous().clone() for n,t in layer.state_dict().items()}
            print("C2W_C6_METRICS",arm,metrics[arm],flush=True)
            m.write(output/"evaluation.json",dict(base=base,arms=scores))
        gates=behavior_gates(metrics)
        clear_layer(layer)
        assert_original(expanded,hashes)
        for r in rows:
            if not torch.equal(m.direct(expanded,r["bare"]).cpu(),baseline[r["id"]]):
                raise RuntimeError("rollback parity failed")
        if model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("source changed")
        if all(gates.values()):
            # Preserve the added layer only. Full checkpoint/cold reload is a separate gate.
            from safetensors.torch import save_file
            for w,state in candidate.items():
                save_file(state,str(output/f"candidate-layer-{w}.safetensors"))
            report["candidate_layers_saved"]=True
        report.update(status="C6_NATIVE_LAYER_SUPPORTED" if all(gates.values()) else "C6_NATIVE_LAYER_NOT_SUPPORTED",
                      metrics=metrics,gates=gates,source_unchanged=True,original_tensors_unchanged=True,
                      zero_layer_restored=True,new_layer_weights_written=True)
        save("complete")
        print("C2W_C6_RESULT",report["status"],gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.output:
        run(args.output)
    else:
        parser.error("provide --self-test or --output")


if __name__=="__main__":
    main()
