"""Automate compile -> bound evaluate -> independent behavior -> pinned audit.

Uses existing operations. No native weight edits or deployment authorization.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from engine import pardes_audit as pa
from engine import wsplang as w
from engine.compiled_memory import sha_file
from lab.probes.pretrained_edits import audit_compile_memory_portability as audit
from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import verify_compile_memory_dsl as compile_dsl
from lab.probes.pretrained_edits import verify_compile_memory_integration as integration

POLICY=Path(__file__).with_name("compact_cycle_policy.json")


def program(name,steps):
    return "experiment "+name+":\nsteps:\n"+"".join("    step "+s+"\n" for s in steps)


def execute(out,name,code,expected):
    (out/(name+".wspl")).write_text(code)
    result=w.run_program_text(code,mode="run")
    m.write(out/(name+"-execution.json"),result)
    audit.need(result["validated"] and result["exit_code"]==0 and
               [s["status"] for s in result["steps"]]==expected,"execution failed: "+name)
    return result


def compare_records(observed,cold):
    audit.need(len(observed)==len(cold)==359,"record count")
    return sum(r["row"]==i and r["active"]==c["candidate"]["active"]
               and r["base_token"]==c["base"]["top"] and r["memory_token"]==c["candidate"]["top"]
               and r["base_logits_sha256"]==c["base"]["sha256"]
               and r["memory_logits_sha256"]==c["candidate"]["sha256"]
               for i,(r,c) in enumerate(zip(observed,cold,strict=True)))


def run(prior,ref,out):
    from huggingface_hub import snapshot_download
    m.setup()
    # Read the committed policy before any execution; evidence hashes are not yet known.
    policy,_,_=pa.read_contract(POLICY)
    policy_sha=pa.policy_digest(policy)
    policy_file_sha=sha_file(POLICY)
    integration.pins(ref)
    historical=compile_dsl.run(prior,ref,out,strict=False)
    m.write(out/"frozen_policy.json",dict(policy_sha256=policy_sha,template_sha256=policy_file_sha,
                                        policy=policy))
    root=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
    candidate=out/"candidate"/"compact_A.safetensors"
    digest=sha_file(candidate)
    report_path=out/"candidate"/"report.json"
    compiler=audit.read(report_path)
    audit.validate_report(compiler,digest)
    evidence=out/"evidence"
    evidence.mkdir()
    inputs=out/"inputs"
    queries=inputs/"queries.json"
    shutil.copyfile(ref/"queries.json",queries)
    audit.verify_input(queries,audit.PINS["queries.json"])
    spec=inputs/"evaluation_spec.json"
    bindings=dict(base_sha256=audit.SOURCE_SHA,memory_sha256=digest,queries_sha256=sha_file(queries))
    m.write(spec,bindings)
    evaluation=evidence/"evaluation.json"
    # Output is outside candidate, model and input directories.
    code=program("bound_evaluation",[
        f"evaluate_memory model={root} memory={candidate} queries={queries} spec={spec} out={evaluation}",
        f"require {evaluation}:rows == 359",
        f"require {evaluation}:state_unchanged == true",
        f"require {evaluation}:inactive_exact == 159"])
    execute(out,"evaluate",code,["ok"]*4)
    observed=audit.read(evaluation)
    m.write(out/"binding.json",dict(candidate_sha256=digest,candidate_report_sha256=sha_file(report_path)))
    subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.verify_compile_memory_integration",
                    "--ref",str(ref),"--out",str(out),"--cold"],check=True)
    behavior=audit.read(out/"cold_report.json")
    records=audit.read(out/"records.json")
    bound=(observed["bindings"]==bindings and observed["base_state_sha256"]==compiler["base_state_sha256"]==
           behavior["base_state_sha256"]==audit.STATE and behavior["candidate_sha256"]==digest
           and observed["state_unchanged"] is True and observed["source_unchanged"] is True
           and behavior["source_unchanged"] is True and sha_file(candidate)==digest
           and sha_file(POLICY)==policy_file_sha)
    exact=compare_records(observed["records"],records)
    shutil.copyfile(report_path,evidence/"compiler.json")
    shutil.copyfile(out/"cold_report.json",evidence/"behavior.json")
    m.write(evidence/"consistency.json",dict(bound=bound,exact_records=exact,rows=359,
        candidate_sha256=digest,policy_sha256=policy_sha,behavior_certified=False))
    for value in policy["reports"].values():
        value["sha256"]=sha_file(evidence/value["file"])
    audit.need(pa.policy_digest(policy)==policy_sha,"policy changed")
    contract=evidence/"contract.json"
    m.write(contract,policy)
    audit_report=out/"audit.json"
    code=program("verify_four_levels",[
        f"pardes_audit file={contract} out={audit_report} policy_sha256={policy_sha}",
        f"require {audit_report}:status == PASS",
        f"require {audit_report}:patch_authorized == false"])
    execute(out,"audit",code,["ok"]*3)
    result=audit.read(audit_report)
    audit.need(result["status"]=="PASS" and result["policy_pin_verified"] is True
               and result["patch_authorized"] is False,"audit result")
    # Negative test: keep the actual evidence intact; change the evidence digest in a copy
    # (policy hash deliberately excludes report hashes), then demand a fail-closed guard.
    bad=json.loads(json.dumps(policy))
    bad["reports"]["evaluation"]["sha256"]="0"*64
    bad_contract=evidence/"negative_contract.json"
    m.write(bad_contract,bad)
    bad_out=out/"negative_audit.json"
    sentinel=out/"must_not_run.json"
    negative=program("reject_bad_evidence",[
        f"pardes_audit file={bad_contract} out={bad_out} policy_sha256={policy_sha}",
        f"evaluate_memory model={root} memory={candidate} queries={queries} spec={spec} out={sentinel}"])
    (out/"negative.wspl").write_text(negative)
    rejection=w.run_program_text(negative,mode="run")
    m.write(out/"negative-execution.json",rejection)
    audit.need(rejection["exit_code"]==1 and [s["status"] for s in rejection["steps"]]==
               ["guard_failed","skipped_by_guard"] and not sentinel.exists()
               and audit.read(bad_out)["status"]=="INCONCLUSIVE","negative guard did not stop")
    summary=dict(status="COMPACT_MEMORY_CYCLE_SUPPORTED",policy_sha256=policy_sha,
        historical_exact=historical["exact_tensors"],candidate_sha256=digest,exact_records=exact,
        rows=359,behavior=behavior,audit=result["status"],levels={k:v["status"] for k,v in result["levels"].items()},
        negative_guard_stopped=True,base_weights_edited=False,promotion=False,
        scope="fixed C40 integration, automatically bound staged WSPLang programs")
    m.write(out/"cycle.json",summary)
    print("COMPACT_MEMORY_CYCLE_RESULT",json.dumps(summary,sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","ref","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    run(a.prior.resolve(),a.ref.resolve(),a.out.resolve())
