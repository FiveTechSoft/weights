"""Prospective same-host DSL integration plus cold behavioral reproduction.

Historical cross-host exact mismatch remains a diagnostic, not erased.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import load_file

from engine import compact_memory_compile as compiler
from engine.compiled_memory import sha_file
from engine.repair_patch import model_id
from lab.probes.pretrained_edits import audit_compile_memory_portability as audit
from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_c7_compact as small
from lab.probes.pretrained_edits import verify_compile_memory_dsl as strict


def pins(ref):
    paths={ref/k:v for k,v in audit.PINS.items()}
    paths.update({ref/"candidate"/"compact_A.safetensors":audit.REF,
                  ref/"old.safetensors":audit.OLD,
                  ref/"candidate"/"report.json":"a443202dd31f7e919956b2c18c5b0bff1b964360491749a2407b22d01dc26133"})
    for p,d in paths.items():
        audit.verify_input(p,d)
    return paths


def same_tensors(a,b):
    return set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)


@torch.inference_mode()
def cold(ref,out):
    m.setup()
    paths=pins(ref)
    binding=audit.read(out/"binding.json")
    candidate=out/"candidate"/"compact_A.safetensors"
    paths[candidate]=binding["candidate_sha256"]
    paths[out/"candidate"/"report.json"]=binding["candidate_report_sha256"]
    for p,d in paths.items():
        audit.verify_input(p,d)
    audit.validate_report(audit.read(out/"candidate"/"report.json"),binding["candidate_sha256"])
    old=load_file(str(ref/"old.safetensors"))
    reference=load_file(str(ref/"candidate"/"compact_A.safetensors"))
    actual=load_file(str(candidate))
    for p in (reference,actual):
        audit.need(set(p)==set(old)=={"bias","conv","hidden_A","relation"},"tensor keys")
        audit.need(torch.equal(p["hidden_A"][:30],old["hidden_A"])
                   and torch.equal(p["relation"],old["relation"])
                   and torch.equal(p["bias"][:30],old["bias"])
                   and torch.equal(p["conv"][:30,:,-old["conv"].shape[-1]:],old["conv"]),"old tensor mismatch")
    audit.need(all(torch.equal(reference[k],actual[k]) for k in ("bias","conv","relation")),"address/relation mismatch")
    rows=audit.read(ref/"evaluation.json")["rows"]
    queries=audit.read(ref/"queries.json")
    colors=audit.read(ref/"color_tokens.json")
    audit.need(len(rows)==len(queries)==len(set(map(tuple,queries)))==359
               and [r["bare"] for r in rows]==queries and len(set(colors))==len(colors)==5,"cohort")
    audit.need([sum(r["family"]==f for r in rows) for f in ("old","learning","fresh","other_relation","unknown")]
               ==[289,20,20,20,10],"cohort denominators")
    root,_,model=small.load_base()
    state=m.state_hash(model)
    audit.need(state==audit.STATE and model_id(root)==audit.SOURCE_SHA,"recipient identity")
    memories={k:audit.memory(v) for k,v in dict(old=old,reference=reference,candidate=actual,
                   wrong_reference=audit.wrong(reference),wrong_candidate=audit.wrong(actual)).items()}
    records=[]
    comparisons=[]
    for i,ids in enumerate(queries):
        x,rel,base,_=small.features(model,ids)
        scores={k:mem.apply(x,rel,base,model.lm_head.weight) for k,mem in memories.items()}
        row={k:audit.record(*v,colors) for k,v in scores.items()}
        row["base"]=audit.record(base,None,colors)
        a,b=scores["reference"][0],scores["candidate"][0]
        comparisons.append(dict(index=i,max_abs=float((a.double()-b.double()).abs().max()),
            within_original_tolerance=bool(torch.allclose(a,b,atol=m.ATOL,rtol=m.RTOL)),
            same_greedy=row["reference"]["top"]==row["candidate"]["top"],
            same_activity=row["reference"]["active"]==row["candidate"]["active"]))
        records.append(row)
    audit.need(m.state_hash(model)==state and model_id(root)==audit.SOURCE_SHA,"recipient changed")
    for p,d in paths.items():
        audit.verify_input(p,d)
    ref_gates=audit.gates_for(rows,records,"reference","wrong_reference")
    new_gates=audit.gates_for(rows,records,"candidate","wrong_candidate")
    greedy=sum(c["same_greedy"] for c in comparisons)
    activity=sum(c["same_activity"] for c in comparisons)
    tolerance=sum(c["within_original_tolerance"] for c in comparisons)
    supported=(len(ref_gates["gates"])==len(new_gates["gates"])==9
               and all(ref_gates["gates"].values()) and all(new_gates["gates"].values())
               and greedy==activity==tolerance==359)
    report=dict(supported=supported,reference=ref_gates,candidate=new_gates,rows=359,
        same_greedy=greedy,same_activity=activity,within_original_tolerance=tolerance,
        max_abs=max(c["max_abs"] for c in comparisons),atol=m.ATOL,rtol=m.RTOL,
        candidate_sha256=binding["candidate_sha256"],base_state_sha256=state,source_unchanged=True)
    m.write(out/"cold_report.json",report)
    m.write(out/"comparisons.json",comparisons)
    m.write(out/"records.json",records)


def run(prior,ref,out):
    from huggingface_hub import snapshot_download
    m.setup()
    pins(ref)
    old=audit.read(ref/"report.json")
    audit.need(old["status"]=="COMPILE_MEMORY_40_SUPPORTED" and len(old["gates"])==9
               and all(v is True for v in old["gates"].values()),"original gates")
    historical=strict.run(prior,ref,out,strict=False)
    root=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
    candidate=out/"candidate"/"compact_A.safetensors"
    inputs=out/"inputs"
    p,spec=inputs/"prior.safetensors",inputs/"spec.json"
    audit.verify_input(p,audit.OLD)
    audit.verify_input(spec,audit.SPEC)
    actual=sha_file(candidate)
    audit.validate_report(audit.read(out/"candidate"/"report.json"),actual)
    direct=compiler.compile_memory(root,p,spec,out/"direct")
    direct_file=out/"direct"/"compact_A.safetensors"
    direct_sha=sha_file(direct_file)
    audit.validate_report(direct,direct_sha)
    exact=same_tensors(load_file(str(candidate)),load_file(str(direct_file)))
    m.write(out/"binding.json",dict(candidate_sha256=actual,
                candidate_report_sha256=sha_file(out/"candidate"/"report.json")))
    subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.verify_compile_memory_integration",
                    "--ref",str(ref),"--out",str(out),"--cold"],check=True)
    behavior=audit.read(out/"cold_report.json")
    audit.need(behavior["candidate_sha256"]==actual and behavior["base_state_sha256"]==audit.STATE,"cold provenance")
    audit.verify_input(p,audit.OLD)
    audit.verify_input(spec,audit.SPEC)
    audit.verify_input(candidate,actual)
    audit.verify_input(direct_file,direct_sha)
    supported=exact and behavior["supported"] is True and historical["dry_run_no_write"] is True
    report=dict(status="WSPLANG_COMPILE_MEMORY_INTEGRATION_SUPPORTED" if supported else "WSPLANG_COMPILE_MEMORY_INTEGRATION_NOT_SUPPORTED",
        same_host_exact_tensors=exact,same_host_exact_file=actual==direct_sha,
        historical_exact_tensors=historical["exact_tensors"],historical_exact_file=historical["exact_file"],
        historical_strict_status=historical["status"],candidate_sha256=actual,direct_sha256=direct_sha,
        torch_version=str(torch.__version__),cpu_capability=torch.backends.cpu.get_cpu_capability(),
        threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),dry_run_no_write=True,
        behavior=behavior,promotion=False)
    m.write(out/"integration.json",report)
    print("C40_INTEGRATION_RESULT",json.dumps(report,sort_keys=True),flush=True)
    if not supported:
        raise RuntimeError("prospective integration gates failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path)
    p.add_argument("--ref",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cold",action="store_true")
    a=p.parse_args()
    if a.cold:
        cold(a.ref.resolve(),a.out.resolve())
    elif a.prior:
        run(a.prior.resolve(),a.ref.resolve(),a.out.resolve())
    else:
        p.error("--prior required for compilation")
