"""C2W B3: causal relocation of native V to entity token, then conditional virtual V writer.

Oracle phase explicitly uses known entity offsets and archived targets. Native phase,
if reached, uses only v_proj inputs at ALL positions. No parameter writes or H holdout.
"""
import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_b1 as b
from lab.probes.pretrained_edits import context_to_weights_b2 as b2

LAYERS=tuple(range(16,24))
RULES=("absolute","delta")
NATIVE=("A","neutral","wrong","random")
B2_DIGESTS={
    "report.json":"302bf746c5f605882a505deba186b71778a489f8a4cd82fe5dac1a35f32c7180",
    "manifest.json":"b7b7316b16657591482b56a396c5e687c54ff02213bea838593f06b22feb2d6b",
    "evaluation.json":"f9c558f62ddc694d7c12e4d4a58c26ed5f1c81241ef82302bb0b92a0a2fa3880",
}


def audit_b2(root):
    files={n:a.read(root/n) for n in B2_DIGESTS}
    if any(m.sha(v)!=B2_DIGESTS[n] for n,v in files.items()):
        raise ValueError("B2 evidence digest mismatch")
    r=files["report.json"]
    if r["status"]!="B2_NOT_SUPPORTED" or not all(r[k] for k in ("source_unchanged","state_unchanged","baseline_restored")):
        raise ValueError("B2 result mismatch")
    if files["evaluation.json"]["base"]!=files["evaluation.json"]["restored"]:
        raise ValueError("B2 restored baseline mismatch")
    return files["manifest.json"],files["evaluation.json"]


def color_index(row):
    p=row["prefix_ids"]
    lengths={len(p[w]) for w in ("A","B","neutral")}
    if len(lengths)!=1:
        raise ValueError("unmatched prefix lengths")
    diff=[i for i,v in enumerate(zip(p["A"],p["B"],p["neutral"])) if len(set(v))>1]
    if len(diff)!=1:
        raise ValueError("expected exactly one varying prefix token")
    j=diff[0]
    if (p["A"][j]!=row["labels"][row["expected_A"]]
            or p["B"][j]!=row["labels"][row["expected_B"]]
            or len({p[w][j] for w in ("A","B","neutral")})!=3):
        raise ValueError("attribute token identity mismatch")
    return j


def flatten_value(t,j):
    if t.ndim!=4 or t.shape[0]!=1 or not 0<=j<t.shape[2] or not torch.isfinite(t).all():
        raise ValueError("invalid native value layout")
    # Cache [batch, kv heads, sequence, head dimension]; v_proj [batch, sequence, heads*head_dim].
    return t[0,:,j,:].contiguous().reshape(-1).clone()


def read_values(root,entries,learn):
    values={}
    for entity,_,_ in m.FACTS:
        rows=[r for r in learn if r["entity"]==entity]
        if len(rows)!=2:
            raise ValueError("learning identities mismatch")
        j=color_index(rows[0])
        if j!=color_index(rows[1]) or rows[0]["prefix_ids"]!=rows[1]["prefix_ids"]:
            raise ValueError("learning prefix differs")
        for arm in ("A","B","neutral"):
            cap=a.load_archive(root,entries[(rows[0]["id"],arm)])
            peer=a.load_archive(root,entries[(rows[1]["id"],arm)])
            for layer in LAYERS:
                key=f"layer.{layer}.V"
                if not torch.equal(cap[key],peer[key]):
                    raise ValueError("duplicate prefix values differ")
                v=flatten_value(cap[key],j)
                if v.shape!=(128,) or v.dtype!=torch.float32:
                    raise ValueError("unexpected recipient V dimensions")
                values[(entity,arm,layer)]=v
    return values


def peer_entity(entity):
    order=[x[0] for x in m.FACTS]
    idx=order.index(entity)
    if m.FACTS[idx][1]==m.FACTS[(idx+1)%10][1]:
        raise ValueError("wrong-entity color collision")
    return order[(idx+1)%10]


def signal(values,entity,arm,layer,rule):
    src=peer_entity(entity) if arm=="wrong" else entity
    key="A" if arm=="wrong" else arm
    target=values[(src,key,layer)]
    if rule=="absolute":
        return target
    if rule=="delta":
        return target-values[(src,"neutral",layer)]
    raise ValueError("unknown relocation rule")


@contextmanager
def oracle_hooks(model,index,targets,rule):
    """Diagnostic: select entity position from outside; NOT a native candidate."""
    if rule not in RULES:
        raise ValueError("unknown rule")
    handles=[]
    def hook(v):
        def apply(_module,_args,output):
            if output.ndim!=3 or output.shape[0]!=1 or not 0<=index<output.shape[1] or output.shape[-1]!=v.numel():
                raise ValueError("invalid oracle position/value")
            result=output.clone()
            if rule=="absolute":
                result[0,index]=v
            else:
                result[0,index]+=v
            return result
        return apply
    try:
        for layer,v in targets.items():
            handles.append(model.model.layers[layer].self_attn.v_proj.register_forward_hook(
                hook(v.to(device=m.device(model),dtype=torch.float32))))
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def native_hooks(model,patches):
    """Native equivalent of W_V + R^T F; applies to every token without routing."""
    handles=[]
    def hook(F,R):
        def apply(_module,args,output):
            return output+((args[0]@F.T)@R).to(output.dtype)
        return apply
    try:
        for layer,(F,R) in sorted(patches.items()):
            handles.append(model.model.layers[layer].self_attn.v_proj.register_forward_hook(hook(F,R)))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.inference_mode()
def capture_v(model,ids,layer):
    captured=[]
    def hook(_module,args,out):
        captured.append((args[0][0].detach().cpu().contiguous().clone(),
                         out[0].detach().cpu().contiguous().clone()))
    h=model.model.layers[layer].self_attn.v_proj.register_forward_hook(hook)
    try:
        logits=m.direct(model,ids)
    finally:
        h.remove()
    if len(captured)!=1 or any(len(x)!=len(ids) for x in captured[0]):
        raise RuntimeError("invalid V capture")
    return logits,*captured[0]


def rows_world(rows,w):
    return [dict(id=r["id"],entity=r["entity"],template=r["template"],ids=r["inputs"]["bare"],
                 label=r["labels"][r["expected_"+w]]) for r in rows]


def score_oracle(model,source,indices,values,rule,arm,tok):
    world="B" if arm=="B" else "A"
    rows=rows_world(source,world)
    scored=[]
    for row in rows:
        targets={l:signal(values,row["entity"],arm,l,rule) for l in LAYERS}
        with oracle_hooks(model,indices[row["id"]],targets,rule):
            logits=m.direct(model,row["ids"])
        scored.append(dict(id=row["id"],**m.metrics(logits,row["label"],tok),logits_sha256=m.tensor_sha(logits)))
    return scored


def oracle_gate(stats,learning):
    a=stats["A"]
    return dict(recall=a["facts"]>=(8 if learning else 6),
                neutral=a["facts"]-stats["neutral"]["facts"]>=4,
                wrong=a["facts"]-stats["wrong"]["facts"]>=4,
                margin=a["median_margin_delta"]>0,
                reverse=stats["B"]["facts"]>=6)


def select_rule(stats):
    eligible=[rule for rule in RULES if all(oracle_gate(stats[rule],True).values())]
    return max(eligible,key=lambda v:(stats[v]["A"]["facts"],stats[v]["A"]["hits"])) if eligible else None


def fit_native(model,learn,indices,background,values,rule,arm,reference_norms=None):
    patches,stats,norms={}, {}, {}
    for layer in LAYERS:
        K,B,R=[],[],[]
        rng=np.random.default_rng(m.SEED+layer)
        with native_hooks(model,patches):
            for row in learn:
                _,x,v=capture_v(model,row["inputs"]["bare"],layer)
                j=indices[row["id"]]
                if not 0<=j<len(x):
                    raise ValueError("invalid fit position")
                K.append(x[j].numpy())
                B.append(torch.cat([x[:j],x[j+1:]],dim=0).numpy())
                if arm=="random":
                    if reference_norms is None:
                        raise ValueError("random control missing reference")
                    d=rng.normal(size=v[j].shape)
                    target=d*(reference_norms[str(layer)][row["id"]]/np.linalg.norm(d))
                else:
                    d=signal(values,row["entity"],arm,layer,rule)
                    target=(d-v[j] if rule=="absolute" else d).numpy()
                R.append(target)
            for ids in background:
                _,x,_=capture_v(model,ids,layer)
                B.append(x.numpy())
        K=np.stack(K).astype(np.float64)
        B=np.concatenate(B,axis=0).astype(np.float64)
        R=np.stack(R).astype(np.float64)
        F,solve=b.dual_map(K,B)
        fit=b.fit_stats(F,R,K,B) if np.linalg.norm(R)>0 else dict(
            relative_fit_error=None,background_rms=0.,target_rms=0.,delta_frobenius=0.)
        norms[str(layer)]={r["id"]:float(np.linalg.norm(v)) for r,v in zip(learn,R)}
        patches[layer]=(torch.as_tensor(F,device=m.device(model),dtype=torch.float32),
                        torch.as_tensor(R,device=m.device(model),dtype=torch.float32))
        stats[str(layer)]=dict(solve=solve,fit=fit)
    return patches,stats,norms


def run(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import transformers
    from engine.repair_patch import model_id

    m.setup()
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    report=dict(protocol="c2w-b3",status="INCONCLUSIVE",layers=list(LAYERS),model=m.MODEL,
                revision=m.REVISION,dtype="float32",device=args.device,torch=str(torch.__version__),
                transformers=transformers.__version__,weights_edited=False,online_only=True,
                oracle_is_diagnostic=True,native_oracle_routing=False,behavior_certified=False)
    def checkpoint(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(out/"report.json",report)
        print("C2W_B3_PHASE",phase,flush=True)
    try:
        checkpoint("audit")
        root=Path(args.a12_run)
        fixture,old,entries=a.audit_a12(root)
        learn=[r for r in fixture if r["template"] in m.LEARNING]
        dev=[r for r in fixture if r["template"] in a.DIAGNOSTIC]
        prior,prior_eval=audit_b2(Path(args.b2_run))
        values=read_values(root,entries,learn)
        report["verified_a12_captures"]=80
        path=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=m.MODEL_SHA:
            raise ValueError("checkpoint fingerprint mismatch")
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        if m.sha(m.fixture(tok))!=a.FIXTURE_SHA:
            raise ValueError("fixture mismatch")
        preserve,excluded=b.preservation(tok)
        background=[m.encode(tok,"\n"+s) for s in b.BACKGROUND]
        rows=dict(learning=rows_world(learn,"A"),development=rows_world(dev,"A"),preserve=preserve)
        if rows!=prior["rows"] or background!=prior["background_ids"]:
            raise ValueError("B2 cohort mismatch")
        indices={r["id"]:b2.entity_index(tok,r) for r in learn+dev}
        if indices!=prior["entity_indices_diagnostic_only"]:
            raise ValueError("entity index mismatch")
        manifest=dict(rows=rows,reverse_rows=dict(learning=rows_world(learn,"B"),development=rows_world(dev,"B")),
                      entity_indices_diagnostic_only=indices,color_indices={r["id"]:color_index(r) for r in learn},
                      background_ids=background,excluded=excluded,layers=list(LAYERS),rules=list(RULES),
                      b2_digests=B2_DIGESTS,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        m.write(out/"manifest.json",manifest)
        report["manifest_sha256"]=m.sha(manifest)
        checkpoint("load_recipient")
        model=AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,attn_implementation="eager").eval().to(args.device)
        original=m.state_hash(model)
        if (model.config.num_hidden_layers!=24 or model.config.model_type!="qwen2"
                or next(model.parameters()).dtype!=torch.float32 or original!=old["state_sha256_before"]):
            raise ValueError("fresh state mismatch")
        checkpoint("baseline")
        base={g:b.score_rows(model,r,tok) for g,r in rows.items()}
        if base!=prior_eval["base"] or base!={g:b.score_rows(model,r,tok) for g,r in rows.items()}:
            raise RuntimeError("B2 baseline mismatch")
        report["base"]={g:b.summarize(rows[g],v,v) for g,v in base.items()}
        if report["base"]["preserve"]["hits"]<20:
            raise ValueError("insufficient preservation baseline")
        evaluation=dict(base=base,oracle={},native={})
        report["oracle"]={}
        def oracle_group(group,source,rules):
            reverse=manifest["reverse_rows"][group]
            base_b=b.score_rows(model,reverse,tok)
            evaluation["oracle"][group]=dict(base_B=base_b,rules={})
            all_stats={}
            for rule in rules:
                scores={arm:score_oracle(model,source,indices,values,rule,arm,tok)
                        for arm in ("A","B","neutral","wrong")}
                evaluation["oracle"][group]["rules"][rule]=scores
                all_stats[rule]={arm:b.summarize(reverse if arm=="B" else rows[group],v,
                                                 base_b if arm=="B" else base[group]) for arm,v in scores.items()}
                m.write(out/"evaluation.json",evaluation)
            report["oracle"][group]=all_stats
            return all_stats
        checkpoint("oracle_learning")
        stats=oracle_group("learning",learn,RULES)
        selected=select_rule(stats)
        report["oracle_learning_gates"]={r:oracle_gate(s,True) for r,s in stats.items()}
        report["selected_rule"]=selected
        checkpoint("oracle_selection_complete")
        print("C2W_B3_ORACLE_LEARNING",{r:{k:(v["hits"],v["facts"]) for k,v in s.items()}
                                        for r,s in stats.items()},"selected",selected,flush=True)
        passed=False
        if selected is not None:
            checkpoint("oracle_development")
            stats=oracle_group("development",dev,(selected,))
            gates=oracle_gate(stats[selected],False)
            report["oracle_development_gates"]=gates
            passed=all(gates.values())
            print("C2W_B3_ORACLE_DEVELOPMENT",{k:(v["hits"],v["facts"]) for k,v in stats[selected].items()},gates,flush=True)
        report["oracle_supported"]=passed
        checkpoint("oracle_complete")
        if passed:
            report["native_fit"],report["native_metrics"],report["native_target_norms"]={},{},{}
            norms=None
            for arm in NATIVE:
                checkpoint("native_"+arm)
                patches,fit,arm_norms=fit_native(model,learn,indices,background,values,selected,arm,norms)
                if arm=="A":
                    norms=arm_norms
                with native_hooks(model,patches):
                    scored={g:b.score_rows(model,r,tok) for g,r in rows.items()}
                del patches
                evaluation["native"][arm]=scored
                report["native_fit"][arm]=fit
                report["native_target_norms"][arm]=arm_norms
                report["native_metrics"][arm]={g:b.summarize(rows[g],v,base[g]) for g,v in scored.items()}
                m.write(out/"evaluation.json",evaluation)
                checkpoint("native_complete_"+arm)
            q=report["native_metrics"]["A"]
            gates=dict(learning=q["learning"]["facts"]>=8,development=q["development"]["facts"]>=6,
                       margin=q["development"]["median_margin_delta"]>0,
                       preservation=q["preserve"]["baseline_hits"]>=20 and
                           q["preserve"]["retained"]==q["preserve"]["baseline_hits"])
            for arm in NATIVE[1:]:
                for group in ("learning","development"):
                    gates[f"{arm}_{group}"]=q[group]["facts"]-report["native_metrics"][arm][group]["facts"]>=4
            report["native_gates"]=gates
            report["status"]="B3_NATIVE_SUPPORTED" if all(gates.values()) else "B3_NATIVE_NOT_SUPPORTED"
        else:
            report["status"]="B3_ORACLE_NOT_SUPPORTED"
        restored={g:b.score_rows(model,r,tok) for g,r in rows.items()}
        evaluation["restored"]=restored
        m.write(out/"evaluation.json",evaluation)
        report["baseline_restored"]=restored==base
        report["source_unchanged"]=model_id(path)==m.MODEL_SHA
        report["state_unchanged"]=m.state_hash(model)==original
        if not all(report[k] for k in ("baseline_restored","source_unchanged","state_unchanged")):
            raise RuntimeError("restoration mismatch")
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_allocated_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        checkpoint("complete")
        print("C2W_B3_RESULT",report["status"],"rule",selected,report.get("native_gates"),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a12-run",required=True)
    parser.add_argument("--b2-run",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
