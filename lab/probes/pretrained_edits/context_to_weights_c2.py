"""C2W C2: causal, oracle-only replay of C1 attention corrections."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import hashlib
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_c1 as c1

LAYER=20
WORLDS=("A","B")
PARTS=("total","prefix","suffix")
CONTROLS=("neutral","wrong","random")


def components(world,bare):
    total,e,s=(np.asarray(x,dtype=np.float64)-np.asarray(y,dtype=np.float64)
               for x,y in zip(world[:3],bare[:3]))
    if not all(np.isfinite(v).all() for v in (total,e,s)):
        raise ValueError("nonfinite correction")
    if not np.allclose(total,e+s,atol=1e-10,rtol=1e-10):
        raise ValueError("decomposition mismatch")
    return dict(total=total,prefix=e,suffix=s)


def matched(v,reference):
    v=np.asarray(v,dtype=np.float64)
    ref=np.asarray(reference,dtype=np.float64)
    if v.shape!=ref.shape or not all(np.isfinite(x).all() for x in (v,ref)):
        raise ValueError("invalid matched vector")
    norm=float(np.linalg.norm(v))
    target=float(np.linalg.norm(ref))
    if target==0:
        return np.zeros_like(v)
    if norm==0:
        raise ValueError("zero control norm")
    return v*(target/norm)


@contextmanager
def inject(module,delta):
    """Oracle adds a vector only at the final token of the o_proj input."""
    captured={}
    def hook(_module,args):
        if captured or len(args)!=1 or not torch.is_tensor(args[0]):
            raise RuntimeError("unexpected projection call")
        x=args[0]
        if x.ndim!=3 or x.shape[0]!=1 or x.shape[-1]!=len(delta):
            raise ValueError("projection shape mismatch")
        correction=torch.as_tensor(delta,dtype=x.dtype,device=x.device)
        if not torch.isfinite(correction).all():
            raise ValueError("nonfinite correction")
        new=x.clone()
        new[0,-1]+=correction
        if not torch.equal(new[:,:-1],x[:,:-1]):
            raise RuntimeError("nonfinal tokens modified")
        captured["before"]=x[0,-1].detach().cpu().double().numpy().copy()
        captured["after"]=new[0,-1].detach().cpu().double().numpy().copy()
        return (new,)
    handle=module.register_forward_pre_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


@torch.inference_mode()
def score(model,ids,delta,expected_bare,expected_teacher=None):
    proj=model.model.layers[LAYER].self_attn.o_proj
    with inject(proj,delta) as seen:
        logits=m.direct(model,ids)
    if not seen or not np.allclose(seen["before"],expected_bare,atol=1e-4,rtol=1e-5):
        raise RuntimeError("recipient changed before intervention")
    if expected_teacher is not None and not np.allclose(
            seen["after"],expected_teacher,atol=1e-4,rtol=1e-5):
        raise RuntimeError("exact total correction failed to reconstruct teacher input")
    return logits


def summarize(rows,order):
    if len(rows)!=2*len(order):
        raise ValueError("invalid cohort")
    if any(sum(r["entity"]==e for r in rows)!=2 for e in order):
        raise ValueError("invalid entity count")
    return dict(hits=sum(r["correct"] for r in rows),total=len(rows),
                facts=sum(all(r["correct"] for r in rows if r["entity"]==e) for e in order),
                median_margin_delta=float(np.median([r["margin_delta"] for r in rows])))


def verdict(metrics):
    detail={}
    for part in PARTS:
        gates={}
        for w in WORLDS:
            q=metrics[w]
            for mode,minfacts in (("exact",8),("cross",6)):
                v=q[f"{mode}_{part}"]
                gates[f"{w}_{mode}"]=bool(v["facts"]>=minfacts and v["median_margin_delta"]>0
                    and all(v["facts"]-q[c]["facts"]>=4 for c in CONTROLS))
        detail[part]=gates
    selected=next((p for p in PARTS if all(detail[p].values())),None)
    return selected,detail


def self_test():
    x=np.arange(6,dtype=np.float64)
    e=x*.25
    d=components((x,e,x-e), (x*.5,e*.5,(x-e)*.5))
    np.testing.assert_allclose(d["total"],d["prefix"]+d["suffix"])
    np.testing.assert_allclose(np.linalg.norm(matched(x,x*3)),np.linalg.norm(x*3))
    proj=torch.nn.Linear(6,4,bias=False)
    sample=torch.arange(18,dtype=torch.float32).reshape(1,3,6)
    original=proj(sample).detach()
    with inject(proj,np.zeros(6)) as seen:
        assert torch.equal(proj(sample),original)
    np.testing.assert_array_equal(seen["before"],seen["after"])
    with inject(proj,np.ones(6)) as seen:
        changed=proj(sample).detach()
        assert torch.equal(changed[:,:-1],original[:,:-1])
    np.testing.assert_array_equal(seen["after"]-seen["before"],np.ones(6))
    assert torch.equal(proj(sample),original)
    # Exception must remove hook.
    try:
        with inject(proj,np.ones(6)):
            raise RuntimeError("test")
    except RuntimeError:
        pass
    assert torch.equal(proj(sample),original)
    bad={"facts":0,"median_margin_delta":0}
    good={"facts":10,"median_margin_delta":1}
    q={**{f"{mode}_{part}":bad for mode in ("exact","cross") for part in PARTS},
       **{c:bad for c in CONTROLS}}
    assert verdict({w:q for w in WORLDS})[0] is None
    q=dict(q,exact_prefix=good,cross_prefix=good)
    assert verdict({w:q for w in WORLDS})[0]=="prefix"
    print("C2W_C2_SELF_TEST PASS")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    from engine.repair_patch import model_id

    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-c2-oracle-replay",status="INCONCLUSIVE",layer=LAYER,
                source_sha256=m.MODEL_SHA,fixture_sha256=a.FIXTURE_SHA,
                torch=str(torch.__version__),transformers=transformers.__version__,
                device="cpu",dtype="float32",oracle_routing=True,weights_edited=False,
                gradient_steps=0,heldout_scored=False,behavior_certified=False,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(output/"report.json",report)
        print("C2W_C2_PHASE",phase,flush=True)
    try:
        save("source")
        root=Path(snapshot_download(m.MODEL,revision=m.REVISION,
                      allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=m.MODEL_SHA:
            raise ValueError("source hash")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,
                    use_fast=True,trust_remote_code=False)
        fixture=m.fixture(tok)
        if m.sha(fixture)!=a.FIXTURE_SHA:
            raise ValueError("fixture hash")
        rows=[r for r in fixture if r["template"] in m.LEARNING]
        order=[e for e,_,_ in m.FACTS]
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                    trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24 or next(
                model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu":
            raise ValueError("recipient architecture")
        original=m.state_hash(model)
        save("capture")
        caps={}
        baseline={}
        recon=[]
        for r in rows:
            rid=r["id"]
            caps[rid]={}
            for arm in ("bare","A","B","neutral"):
                captured=c1.capture(model,r,arm,m)
                if len(captured)!=24:
                    raise RuntimeError("layer count")
                recon.extend(dict(id=rid,arm=arm,layer=i,max_abs=v[3]["max_abs"])
                             for i,v in enumerate(captured))
                caps[rid][arm]=captured[LAYER]
            baseline[rid]=m.direct(model,r["inputs"]["bare"]).cpu().clone()
            print("C2W_C2_CAPTURE",rid,flush=True)
        if len(recon)!=1920:
            raise ValueError("incomplete reconstruction")
        report["reconstruction_count"]=len(recon)
        report["max_reconstruction_error"]=max(r["max_abs"] for r in recon)
        report["capture_sha256"]=m.sha({k:{a:[v.tolist() for v in c[:3]]
                              for a,c in x.items()} for k,x in caps.items()})
        corrections={k:{w:components(c[w],c["bare"]) for w in (*WORLDS,"neutral")}
                     for k,c in caps.items()}
        save("oracle")
        evaluations={}
        metrics={}
        for wi,w in enumerate(WORLDS):
            arms=("base","sham",*CONTROLS,
                  *(f"{mode}_{part}" for mode in ("exact","cross") for part in PARTS))
            scored={arm:[] for arm in arms}
            for i,r in enumerate(rows):
                rid=r["id"]
                peer=next(x for x in rows if x["entity"]==r["entity"] and x["template"]!=r["template"])
                index=order.index(r["entity"])
                expected=r[f"expected_{w}"]
                wrong_entity=next(e for e in (order[(index+j)%len(order)] for j in range(1,len(order)))
                                  if next(x for x in rows if x["entity"]==e)[f"expected_{w}"]!=expected)
                wrong=next(x for x in rows if x["entity"]==wrong_entity and x["template"]==r["template"])
                correct=corrections[rid][w]
                rng=np.random.default_rng(m.SEED+100*wi+i)
                controls={"neutral":corrections[rid]["neutral"]["total"],
                          "wrong":matched(corrections[wrong["id"]][w]["total"],correct["total"]),
                          "random":matched(rng.normal(size=correct["total"].shape),correct["total"]),
                          "sham":np.zeros_like(correct["total"])}
                vectors={**controls,**{f"exact_{p}":correct[p] for p in PARTS},
                         **{f"cross_{p}":corrections[peer["id"]][w][p] for p in PARTS}}
                label=r["labels"][expected]
                base=baseline[rid]
                base_result=m.metrics(base,label,tok)
                for arm in arms:
                    if arm=="base":
                        result=base_result
                        norm=0.
                    else:
                        v=vectors[arm]
                        logits=score(model,r["inputs"]["bare"],v,caps[rid]["bare"][0],
                                     caps[rid][w][0] if arm=="exact_total" else None)
                        if arm=="sham" and not torch.equal(logits.cpu(),base):
                            raise RuntimeError("sham differs from baseline")
                        result=m.metrics(logits,label,tok)
                        norm=float(np.linalg.norm(v))
                    scored[arm].append(dict(id=rid,entity=r["entity"],template=r["template"],
                           target=expected,label=label,wrong_entity=wrong_entity,
                           vector_norm=norm,margin_delta=result["margin"]-base_result["margin"],**result))
            metrics[w]={arm:summarize(values,order) for arm,values in scored.items()}
            evaluations[w]=scored
            print("C2W_C2_METRICS",w,metrics[w],flush=True)
        for r in rows:
            if not torch.equal(m.direct(model,r["inputs"]["bare"]).cpu(),baseline[r["id"]]):
                raise RuntimeError("baseline not restored")
        if m.state_hash(model)!=original or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("model/source modified")
        selected,gates=verdict(metrics)
        evidence=dict(reconstruction=recon,worlds=evaluations)
        m.write(output/"evaluation.json",evidence)
        report.update(metrics=metrics,gates=gates,selected_component=selected,
                      evaluation_sha256=m.sha(evidence),state_sha256=original,
                      source_unchanged=True,state_unchanged=True,baseline_restored=True,
                      status="C2_ORACLE_SUPPORTED" if selected else "C2_ORACLE_NOT_SUPPORTED")
        save("complete")
        print("C2W_C2_RESULT",report["status"],selected,gates,flush=True)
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
