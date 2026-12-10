"""Verify the actual compact30 A-only file in an independent cold process."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from engine.compiled_memory import CompiledMemory, sha_file
from engine.repair_patch import model_id
from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_c7_compact as small


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def cold(directory):
    from safetensors.torch import save_file
    m.setup()
    binding=read(directory/"binding.json")
    root,_,model=small.load_base()
    state=m.state_hash(model)
    if state!=binding["base_state_sha256"]:
        raise ValueError("base state mismatch")
    memory=CompiledMemory.load(directory/"compact_A.safetensors",
        expected_sha256=binding["single_sha256"],vocab_size=model.config.vocab_size,
        hidden_size=model.config.hidden_size,expected_source_sha256=m.MODEL_SHA,
        actual_source_sha256=model_id(root))
    result={"base":[],"A":[],"active":[]}
    rows=read(directory/"unlabeled.json")
    for ids in rows:
        x,rel,base,_=small.features(model,ids)
        score,active=memory.apply(x,rel,base,model.lm_head.weight)
        for k,v in (("base",base),("A",score),("active",active)):
            result[k].append(v[0].clone())
    if m.state_hash(model)!=state or model_id(root)!=m.MODEL_SHA:
        raise RuntimeError("cold source changed")
    save_file({k:torch.stack(v) for k,v in result.items()},str(directory/"single_logits.tmp.safetensors"))
    m.write(directory/"single_cold.json",dict(rows=len(rows),state_sha256=state,
        checkpoint_sha256=sha_file(directory/"compact_A.safetensors"),
        source_unchanged=True,state_unchanged=True))
    print("C2W_SINGLE_COLD",len(rows),flush=True)


def run(prior,output):
    from safetensors.torch import load_file
    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",architecture_extension=True,base_weights_edited=False,
                gradient_steps=0)
    try:
        p=read(prior/"report.json")
        if (p["status"]!="COMPACT30_PORTABLE_SUPPORTED"
                or p["historical_strict_status"]!="COMPACT30_SUPPORTED"
                or not all(p["portable_audit"]["conditions"].values())
                or len(p["portable_audit"]["gates"])!=54
                or not all(p["portable_audit"]["gates"].values())):
            raise ValueError("unsupported prior artifact")
        for file,key in (("compact.safetensors","checkpoint_sha256"),("compact_A.safetensors","single_sha256")):
            if sha_file(prior/file)!=p[key]:
                raise ValueError("prior checkpoint digest mismatch")
        all_tensors=load_file(str(prior/"compact.safetensors"),device="cpu")
        single=load_file(str(prior/"compact_A.safetensors"),device="cpu")
        expected={k:v for k,v in all_tensors.items() if not k.startswith("hidden_") or k=="hidden_A"}
        if set(single)!=set(expected) or any(not torch.equal(v,single[k]) for k,v in expected.items()):
            raise ValueError("single subset mismatch")
        queries=read(prior/"unlabeled.json")
        if len(queries)!=289 or len({tuple(x) for x in queries})!=289:
            raise ValueError("query cohort mismatch")
        ref=output/"reference"
        own=output/"single"
        ref.mkdir()
        own.mkdir()
        for d in (ref,own):
            shutil.copyfile(prior/"unlabeled.json",d/"unlabeled.json")
        shutil.copyfile(prior/"compact.safetensors",ref/"compact.safetensors")
        shutil.copyfile(prior/"compact_A.safetensors",own/"compact_A.safetensors")
        subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.context_to_weights_c7_compact",
                        "--cold",str(ref)],check=True)
        proof=read(ref/"cold.json")
        if proof["checkpoint_sha256"]!=p["checkpoint_sha256"] or proof["rows"]!=289:
            raise RuntimeError("reference provenance mismatch")
        m.write(own/"binding.json",dict(single_sha256=p["single_sha256"],
            base_state_sha256=proof["state_sha256"]))
        subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.verify_compiled_memory_runtime",
                        "--cold",str(own)],check=True)
        verified=read(own/"single_cold.json")
        if (verified["state_sha256"]!=proof["state_sha256"] or verified["rows"]!=289
                or verified["checkpoint_sha256"]!=p["single_sha256"]
                or not verified["source_unchanged"] or not verified["state_unchanged"]):
            raise RuntimeError("single provenance mismatch")
        a=load_file(str(ref/"cold_logits.tmp.safetensors"),device="cpu")
        b=load_file(str(own/"single_logits.tmp.safetensors"),device="cpu")
        checks={k:sum(torch.equal(x,y) for x,y in zip(a[k],b[k],strict=True)) for k in ("base","A","active")}
        inactive=~b["active"].any(-1)
        preserved=sum(torch.equal(x,y) for x,y in zip(b["base"][inactive],b["A"][inactive],strict=True))
        report.update(status="SINGLE_RUNTIME_SUPPORTED" if all(n==289 for n in checks.values()) and preserved==int(inactive.sum()) else "SINGLE_RUNTIME_NOT_SUPPORTED",
                      rows=289,exact_rows=checks,inactive_rows=int(inactive.sum()),inactive_preserved=preserved,
                      max_abs=float((a["A"]-b["A"]).abs().max()),single_file_bytes=(own/"compact_A.safetensors").stat().st_size,
                      single_sha256=p["single_sha256"],base_state_sha256=proof["state_sha256"],
                      source_unchanged=True,state_unchanged=True)
        (ref/"cold_logits.tmp.safetensors").unlink()
        (own/"single_logits.tmp.safetensors").unlink()
        m.write(output/"report.json",report)
        print("C2W_SINGLE_RUNTIME_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        m.write(output/"report.json",report)
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--cold",type=Path)
    args=parser.parse_args()
    if args.cold:
        cold(args.cold)
    elif args.prior and args.out:
        run(args.prior,args.out)
    else:
        parser.error("provide --cold or --prior and --out")
