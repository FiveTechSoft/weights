"""Verify immutable donor GGUF and compare its raw scores to frozen recipient."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

from lab.probes.tinyllama_wsp.run_t1 import cohort

MODEL_SHA="4bca6f18c73f72270c7a20c2ea2bea581de8246e318714277120369d34048c81"
PRIOR={
    "manifest.json":"56cdce7719b768371a0d04a79eb8e2c6f99ac9cc492e3a62b274b84e2b768d91",
    "records.json":"96233406798ea92b0a2c26e5e4a0b5c21df0bf12b2412878ea5e839fdfc2c1a0",
    "captures.npz":"b64ce49e659c2a9bd6f3212f262ab0306a33ef8f8a8f0ebd22c061805ec0e326",
    "report.json":"63379f2f1faeb4333b9f457defa213eb2fccca819182cc1a818f0c48472014db",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def metrics(rows,records):
    result={}
    for family in ("fit","test","expr","verbal"):
        group=[r for r in rows if r["family"]==family or (r["family"]=="test" and r["form"]==family)]
        hits=sum(records[r["id"]]["prediction"]==r["label"] for r in group)
        full=sum(records[r["id"]]["full_correct"] for r in group)
        result[family]=dict(hits=hits,total=len(group),accuracy=hits/len(group),full_hits=full)
    return result


def run(a):
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t2a-v1",status="INCONCLUSIVE",donor="MiMo-V2.6-Distill-Qwen-9B",
                quantization="Q4_K_M",backend="llama.cpp v0.8.0 CPU",gradient_steps=0,weights_written=False,
                hidden_capture=False,bridge_fit=False,sealed_confirmation=False,source_sha256=MODEL_SHA)
    try:
        if any(sha(a.prior/n)!=h for n,h in PRIOR.items()):
            raise ValueError("T1 artifact digest mismatch")
        if sha(a.model)!=MODEL_SHA:
            raise ValueError("GGUF digest mismatch")
        rows=read(a.prior/"manifest.json")
        if rows!=cohort():
            raise ValueError("regenerated cohort mismatch")
        ref=read(a.prior/"report.json")
        base=read(a.prior/"records.json")["base"]
        if metrics(rows,base)!=ref["metrics"]["base"]:
            raise ValueError("recipient metrics mismatch")
        report["backend_commit"]=subprocess.check_output(
            ["git","-C",str(a.llama_src),"rev-parse","HEAD"],text=True).strip()
        report["scorer_sha256"]=sha(a.scorer)
        write(out/"manifest.json",rows)
        prompts=out/"prompts.hex"
        prompts.write_text("".join(r["prompt"].encode().hex()+"\n" for r in rows))
        with (out/"runtime.log").open("w") as log:
            subprocess.run([str(a.scorer.resolve()),str(a.model.resolve()),str(prompts),str(out/"raw.tsv")],
                           check=True,stdout=log,stderr=log)
        if "MIMO_REPEAT_PARITY 2/2" not in (out/"runtime.log").read_text():
            raise ValueError("missing repeat parity")
        raw=(out/"raw.tsv").read_text().splitlines()
        if len(raw)!=len(rows):
            raise ValueError("score denominator")
        records={}
        for i,(r,line) in enumerate(zip(rows,raw,strict=True)):
            fields=line.split("\t")
            if len(fields)!=11 or int(fields[0])!=i:
                raise ValueError("score schema/order")
            n,top,*ids=map(int,fields[1:7])
            z=list(map(float,fields[7:]))
            if not 0<n<=512 or len(set(ids))!=4 or min(ids+[top])<0 or not all(map(math.isfinite,z)):
                raise ValueError("invalid score")
            pred=max(range(4),key=z.__getitem__)
            label=r["label"]
            records[r["id"]]=dict(prediction=pred,full_prediction=top,full_correct=top==ids[label],
                                  token_count=n,choice_ids=ids,choice_logits=z,
                                  margin=z[label]-max(v for j,v in enumerate(z) if j!=label))
        result=dict(base=metrics(rows,base),donor=metrics(rows,records))
        da,ba=(result[k]["test"]["accuracy"] for k in ("donor","base"))
        admitted=da>=.70 and da-ba>=.20
        if sha(a.model)!=MODEL_SHA or any(sha(a.prior/n)!=h for n,h in PRIOR.items()):
            raise RuntimeError("source changed")
        write(out/"records.json",dict(base=base,donor=records))
        report.update(status="T2_MIMO_ADMITTED" if admitted else "T2_MIMO_NOT_ADMITTED",
                      admission=admitted,metrics=result,repeat_parity=2,source_unchanged=True)
        write(out/"report.json",report)
        print("TINYLLAMA_T2_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        write(out/"report.json",report)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","prior","scorer","llama-src","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
