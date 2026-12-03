"""Replay the actual failed C40 DSL artifact, without refitting or recompiling."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from engine.compact_memory import SOURCE_SHA, VOCAB, HIDDEN
from engine.compiled_memory import CompiledMemory, sha_file
from engine.repair_patch import model_id
from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_c7_compact as small
from lab.probes.pretrained_edits.verify_compile_memory_40 import metric

REF="7c5d8ba76373b7a94d64307c0b8c62f6d7f0be3ccf390cef05e016448dea7cbf"
FAILED="48dc1642d62dfa6eab6abcc69960bf8aa031e42124135e5a96a38cc4fdcc7d75"
OLD="305114e6b5889f5ba00adbfae4ac4446f10d12679835aa0f852583a4e582eff8"
STATE="a46ae518d43f88287dfa5861472b27a809001226624d1b64dc4b98b847799ac2"
SPEC="3f9cebf173abb009b63b0ea1efeb3c607c885706caa34caadb161599743fb098"
PINS={
    "report.json":"abcf6c659ec2c52339893f5eb361b953daabf6386668d350d853fcdfa880c5d3",
    "evaluation.json":"235d81379b98d15d6f72a06dc26104bf31962131087a29b9688d9bcdf6b149f8",
    "queries.json":"757c35e24debf2fb65ca4e88137e57e628dca90262bf10eea14c881ce7537f93",
    "color_tokens.json":"59545275141e85e313c2effe56b9ebfed44990afa0a7d8e48765c54b575660a4",
}


def need(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def verify_input(path,digest):
    need(sha_file(path)==digest,"input hash mismatch: "+str(path))


def validate_report(report,digest):
    expected=dict(status="CANDIDATE_COMPILED",base_sha256=SOURCE_SHA,base_state_sha256=STATE,
        prior_sha256=OLD,spec_sha256=SPEC,memory_sha256=digest,old_facts=30,new_facts=10,
        total_facts=40,gradient_steps=0,base_weights_edited=False,relation_refit=False,
        old_tensors_preserved=True,source_unchanged=True,behavior_certified=False)
    need(all(report[k]==v for k,v in expected.items()),"candidate report binding")


def memory(tensors):
    return CompiledMemory(tensors,vocab_size=VOCAB,hidden_size=HIDDEN,
        expected_source_sha256=SOURCE_SHA,actual_source_sha256=SOURCE_SHA)


def wrong(tensors):
    p={k:v.clone() for k,v in tensors.items()}
    p["hidden_A"][30:]=tensors["hidden_A"][[30+(i+1)%10 for i in range(10)]]
    return p


def record(logits,active,colors):
    if active is not None:
        need(float(active.sum()) in (0.,1.),"ambiguous address")
    vals={}
    logits=logits[0]
    for t in colors:
        copy=logits.clone()
        copy[t]=-torch.inf
        vals[str(t)]=float(logits[t]-copy.max())
    return dict(top=int(logits.argmax()),active=int(active.argmax()) if active is not None and active.any() else None,
                sha256=m.tensor_sha(logits),margins=vals)


def gates_for(rows,records,arm,wrong_arm):
    old_exact=sum(r["old"]["sha256"]==r[arm]["sha256"]==r[wrong_arm]["sha256"]
                  and r["old"]["active"]==r[arm]["active"]==r[wrong_arm]["active"]
                  for q,r in zip(rows,records,strict=True) if q["family"]=="old")
    negatives=sum(all(r[a]["active"] is None and r[a]["sha256"]==r["base"]["sha256"]
                      for a in ("old",arm,wrong_arm))
                  for q,r in zip(rows,records,strict=True) if q["family"] in ("unknown","other_relation"))
    metrics={a:{f:metric(rows,records,f,a) for f in ("learning","fresh")} for a in ("base",arm,wrong_arm)}
    gates=dict(old_exact=old_exact==289,negatives_exact=negatives==30)
    for f,threshold in (("learning",8),("fresh",6)):
        n=metrics[arm][f]["strict_facts"]
        gates[f+"_minimum"]=n>=threshold
        gates[f+"_over_base"]=n-metrics["base"][f]["strict_facts"]>=4
        gates[f+"_over_wrong"]=n-metrics[wrong_arm][f]["strict_facts"]>=4
    gates["fresh_margin"]=metrics[arm]["fresh"]["median_margin_delta"]>0
    return dict(gates=gates,metrics=metrics,old_exact=old_exact,negatives_exact=negatives)


@torch.inference_mode()
def run(ref,failed,out):
    m.setup()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",historical_strict_failure=True,new_compilation=False)
    try:
        paths={ref/k:v for k,v in PINS.items()}
        paths.update({ref/"candidate"/"compact_A.safetensors":REF,
            ref/"old.safetensors":OLD,ref/"candidate"/"report.json":"a443202dd31f7e919956b2c18c5b0bff1b964360491749a2407b22d01dc26133",
            failed/"candidate"/"compact_A.safetensors":FAILED,
            failed/"candidate"/"report.json":"32ed459c7ee939c17f5e2aaffb5372fa7183aa4fee2f675051fb1353842ce616",
            failed/"verification.json":"00b273a6d2ef82eef9756499d86ba648f122125de5b9d3d8fd9dab772c59201b"})
        for p,d in paths.items():
            verify_input(p,d)
        original=read(ref/"report.json")
        need(original["status"]=="COMPILE_MEMORY_40_SUPPORTED" and len(original["gates"])==9
             and all(v is True for v in original["gates"].values()),"original gates")
        historical=read(failed/"verification.json")
        need(historical["status"]=="WSPLANG_COMPILE_MEMORY_NOT_SUPPORTED" and historical["exact_tensors"] is False
             and historical["actual_sha256"]==FAILED and historical["reference_sha256"]==REF,"failed archive")
        for directory,d in ((ref,REF),(failed,FAILED)):
            validate_report(read(directory/"candidate"/"report.json"),d)
        old=load_file(str(ref/"old.safetensors"))
        a=load_file(str(ref/"candidate"/"compact_A.safetensors"))
        b=load_file(str(failed/"candidate"/"compact_A.safetensors"))
        need(set(a)==set(b)==set(old)=={"bias","conv","hidden_A","relation"},"tensor keys")
        need(all(torch.equal(a[k],b[k]) for k in ("bias","conv","relation")),"candidate address/relation mismatch")
        for p in (a,b):
            need(torch.equal(p["hidden_A"][:30],old["hidden_A"]) and torch.equal(p["relation"],old["relation"])
                 and torch.equal(p["bias"][:30],old["bias"])
                 and torch.equal(p["conv"][:30,:,-old["conv"].shape[-1]:],old["conv"]),"old tensor mismatch")
        diff=b["hidden_A"][30:].double()-a["hidden_A"][30:].double()
        geometry=dict(changed_coefficients=int((diff!=0).sum()),max_abs=float(diff.abs().max()),
                       relative_l2=float(diff.norm()/a["hidden_A"][30:].double().norm()))
        rows=read(ref/"evaluation.json")["rows"]
        queries=read(ref/"queries.json")
        colors=read(ref/"color_tokens.json")
        need(len(rows)==len(queries)==len(set(map(tuple,queries)))==359 and [r["bare"] for r in rows]==queries
             and len(colors)==len(set(colors))==5,"frozen cohort")
        need([sum(r["family"]==f for r in rows) for f in ("old","learning","fresh","other_relation","unknown")]
             ==[289,20,20,20,10],"cohort denominators")
        root,_,model=small.load_base()
        state=m.state_hash(model)
        need(state==STATE and model_id(root)==SOURCE_SHA,"actual recipient")
        memories={k:memory(v) for k,v in dict(old=old,reference=a,failed=b,
                                               wrong_reference=wrong(a),wrong_failed=wrong(b)).items()}
        records=[]
        comparisons=[]
        for i,ids in enumerate(queries):
            x,rel,base,_=small.features(model,ids)
            scores={k:mem.apply(x,rel,base,model.lm_head.weight) for k,mem in memories.items()}
            row={k:record(*v,colors) for k,v in scores.items()}
            row["base"]=record(base,None,colors)
            ra,rb=scores["reference"][0],scores["failed"][0]
            max_abs=float((ra.double()-rb.double()).abs().max())
            close=bool(torch.allclose(ra,rb,atol=m.ATOL,rtol=m.RTOL))
            comparisons.append(dict(index=i,max_abs=max_abs,within_original_tolerance=close,
                same_greedy=row["reference"]["top"]==row["failed"]["top"],
                same_activity=row["reference"]["active"]==row["failed"]["active"]))
            records.append(row)
        need(m.state_hash(model)==state and model_id(root)==SOURCE_SHA,"recipient changed")
        for p,d in paths.items():
            verify_input(p,d)
        original_gates=gates_for(rows,records,"reference","wrong_reference")
        failed_gates=gates_for(rows,records,"failed","wrong_failed")
        greedy=sum(c["same_greedy"] for c in comparisons)
        activity=sum(c["same_activity"] for c in comparisons)
        tolerance=sum(c["within_original_tolerance"] for c in comparisons)
        behavior=all(original_gates["gates"].values()) and all(failed_gates["gates"].values()) and greedy==activity==359
        report.update(status="C40_FROZEN_BEHAVIOR_PARITY_SUPPORTED" if behavior else "C40_FROZEN_BEHAVIOR_PARITY_NOT_SUPPORTED",
                      geometry=geometry,reference=original_gates,failed=failed_gates,rows=359,
                      same_greedy=greedy,same_activity=activity,within_original_tolerance=tolerance,
                      full_logit_tolerance_supported=tolerance==359,atol=m.ATOL,rtol=m.RTOL,
                      max_abs=max(c["max_abs"] for c in comparisons),source_unchanged=True,
                      cross_host_bitwise_reproduction=False,promotion=False)
        m.write(out/"comparisons.json",comparisons)
        m.write(out/"records.json",records)
        m.write(out/"report.json",report)
        print("C40_PORTABILITY_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        m.write(out/"report.json",report)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ref","failed","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.ref.resolve(),a.failed.resolve(),a.out.resolve())
