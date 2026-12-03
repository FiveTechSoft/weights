"""End-to-end declarative compilation versus the frozen, verified C40 checkpoint."""
import argparse
import json
from pathlib import Path
import shutil

import torch
from safetensors.torch import load_file

from engine import wsplang as w
from engine.compiled_memory import sha_file
from lab.probes.pretrained_edits import context_to_weights as m

EXPECTED="7c5d8ba76373b7a94d64307c0b8c62f6d7f0be3ccf390cef05e016448dea7cbf"
FIXTURE=Path(__file__).with_name("compile_memory_40_fixture.json")


def run(prior,verified,out,*,strict=True):
    from huggingface_hub import snapshot_download
    m.setup()
    out.mkdir(parents=True,exist_ok=False)
    old=json.loads((prior/"report.json").read_text())
    reference=json.loads((verified/"report.json").read_text())
    expected=verified/"candidate"/"compact_A.safetensors"
    if (old["historical_strict_status"]!="COMPACT30_SUPPORTED"
            or reference["status"]!="COMPILE_MEMORY_40_SUPPORTED"
            or len(reference["gates"])!=9 or not all(reference["gates"].values())
            or reference["compiler"]["memory_sha256"]!=EXPECTED or sha_file(expected)!=EXPECTED
            or sha_file(prior/"compact_A.safetensors")!=old["single_sha256"]):
        raise ValueError("unverified source")
    root=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
    inputs=out/"inputs"
    inputs.mkdir()
    p=inputs/"prior.safetensors"
    spec=inputs/"spec.json"
    shutil.copyfile(prior/"compact_A.safetensors",p)
    shutil.copyfile(FIXTURE,spec)
    candidate=out/"candidate"
    args=dict(model=root,prior=p,spec=spec,out=candidate)
    code="experiment compact_memory:\nbudgets:\n    allow_write=true\nsteps:\n    step compile_memory "+" ".join(f"{k}={v}" for k,v in args.items())+"\n"
    (out/"compile.wspl").write_text(code)
    prog=w.parse_args_lines(code)
    steps,errors=w.validate(prog)
    if errors:
        raise ValueError(errors)
    errors,warnings=w.check_feasibility(prog,steps)
    if errors:
        raise ValueError(errors)
    plan=w.plan_run(prog,steps)
    dry=w.execute_plan_v4(plan,prog,dry_run=True)
    if len(dry)!=1 or dry[0]["status"]!="simulated" or candidate.exists():
        raise RuntimeError("dry run wrote or failed")
    results=w.execute_plan_v4(plan,prog)
    if len(results)!=1 or results[0]["status"]!="ok" or results[0]["execution_state"]!="executed":
        raise RuntimeError(str(results))
    actual=json.loads((candidate/"report.json").read_text())
    a=load_file(str(candidate/"compact_A.safetensors"),device="cpu")
    b=load_file(str(expected),device="cpu")
    exact=set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in b)
    supported=(exact and actual["status"]=="CANDIDATE_COMPILED" and actual["total_facts"]==40
               and actual["base_state_sha256"]==reference["base_state_sha256"]
               and actual["source_unchanged"] is True and actual["old_tensors_preserved"] is True
               and actual["gradient_steps"]==0 and sha_file(p)==old["single_sha256"]
               and sha_file(spec)==reference["compiler"]["spec_sha256"]
               and actual["behavior_certified"] is False)
    report=dict(status="WSPLANG_COMPILE_MEMORY_SUPPORTED" if supported else "WSPLANG_COMPILE_MEMORY_NOT_SUPPORTED",
                exact_tensors=exact,exact_file=sha_file(candidate/"compact_A.safetensors")==EXPECTED,
                reference_sha256=EXPECTED,actual_sha256=actual["memory_sha256"],facts=40,
                dry_run_no_write=True,base_unchanged=actual["source_unchanged"],warnings=warnings,
                scope="exact tensor reproduction of prior verified candidate; no fresh inference evaluation")
    m.write(out/"verification.json",report)
    print("WSPLANG_COMPILE_MEMORY_RESULT",json.dumps(report,sort_keys=True),flush=True)
    if not supported and strict:
        raise RuntimeError("declarative compiler reproduction failed")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","verified","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.prior.resolve(),a.verified.resolve(),a.out.resolve())
