"""End-to-end evaluate_memory versus the verified single-world compact checkpoint."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from safetensors.torch import load_file

from engine import wsplang as w
from engine.compiled_memory import sha_file
from engine.compiled_memory_eval import tensor_sha
from lab.probes.pretrained_edits import context_to_weights as m


def run(prior,output):
    from huggingface_hub import snapshot_download
    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    evidence=json.loads((prior/"report.json").read_text())
    if (evidence["status"]!="COMPACT30_PORTABLE_SUPPORTED"
            or evidence["historical_strict_status"]!="COMPACT30_SUPPORTED"
            or not all(evidence["portable_audit"]["conditions"].values())):
        raise ValueError("unverified compact30 source")
    for filename,key in (("compact.safetensors","checkpoint_sha256"),("compact_A.safetensors","single_sha256")):
        if sha_file(prior/filename)!=evidence[key]:
            raise ValueError("checkpoint hash mismatch")
    rows=json.loads((prior/"unlabeled.json").read_text())
    if len(rows)!=289 or len({tuple(x) for x in rows})!=289:
        raise ValueError("query cohort mismatch")
    root=Path(snapshot_download(m.MODEL,revision=m.REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
    inputs=output/"inputs"
    inputs.mkdir()
    memory=inputs/"compact_A.safetensors"
    queries=inputs/"queries.json"
    spec=inputs/"spec.json"
    shutil.copyfile(prior/"compact_A.safetensors",memory)
    shutil.copyfile(prior/"unlabeled.json",queries)
    m.write(spec,dict(base_sha256=m.MODEL_SHA,memory_sha256=sha_file(memory),queries_sha256=sha_file(queries)))
    report=output/"memory_report.json"
    args=dict(model=root,memory=memory,queries=queries,spec=spec,out=report)
    code="experiment compact_memory:\nsteps:\n    step evaluate_memory "+" ".join(f"{k}={v}" for k,v in args.items())+"\n"
    (output/"memory.wspl").write_text(code)
    prog=w.parse_args_lines(code)
    steps,errors=w.validate(prog)
    if errors:
        raise ValueError(errors)
    errors,warnings=w.check_feasibility(prog,steps)
    if errors:
        raise ValueError(errors)
    plan=w.plan_run(prog,steps)
    dry=w.execute_plan_v4(plan,prog,dry_run=True)
    if len(dry)!=1 or dry[0]["status"]!="simulated" or report.exists():
        raise RuntimeError("dry run wrote or failed")
    results=w.execute_plan_v4(plan,prog)
    if len(results)!=1 or results[0]["status"]!="ok" or results[0]["execution_state"]!="executed":
        raise RuntimeError(str(results))
    actual=json.loads(report.read_text())
    reference=output/"reference"
    reference.mkdir()
    shutil.copyfile(prior/"compact.safetensors",reference/"compact.safetensors")
    shutil.copyfile(queries,reference/"unlabeled.json")
    subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.context_to_weights_c7_compact",
                    "--cold",str(reference)],check=True)
    proof=json.loads((reference/"cold.json").read_text())
    if proof["checkpoint_sha256"]!=evidence["checkpoint_sha256"] or proof["rows"]!=289:
        raise RuntimeError("reference checkpoint or denominator mismatch")
    raw=load_file(str(reference/"cold_logits.tmp.safetensors"),device="cpu")
    equal={key:0 for key in ("base","A","active")}
    for i,r in enumerate(actual["records"]):
        if r["row"]!=i:
            raise RuntimeError("report row order")
        for key,field in (("base","base_logits_sha256"),("A","memory_logits_sha256"),("active","active_sha256")):
            equal[key]+=int(tensor_sha(raw[key][i])==r[field])
    passed=(actual["rows"]==len(actual["records"])==289 and all(n==289 for n in equal.values())
            and actual["inactive_rows"]==actual["inactive_exact"]==129
            and actual["active_rows"]==160 and actual["source_unchanged"] and actual["state_unchanged"]
            and actual["base_state_sha256"]==proof["state_sha256"])
    (reference/"cold_logits.tmp.safetensors").unlink()
    verdict=dict(status="WSPLANG_MEMORY_SUPPORTED" if passed else "WSPLANG_MEMORY_NOT_SUPPORTED",
                 exact_rows=equal,rows=289,inactive_preserved=actual["inactive_exact"],
                 base_unchanged=actual["state_unchanged"],dry_run_no_write=True,
                 memory_sha256=sha_file(memory),feasibility_warnings=warnings)
    m.write(output/"verification.json",verdict)
    print("WSPLANG_MEMORY_RESULT",json.dumps(verdict,sort_keys=True),flush=True)
    if not passed:
        raise RuntimeError("memory operation equivalence not supported")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.prior.resolve(),a.out.resolve())
