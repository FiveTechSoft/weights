"""C4: matched recipient acquisition capacity, no writes or cache intervention."""
import argparse
import hashlib
from pathlib import Path
import time

import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_c3 as c3

MODELS={
    "0.5B":(m.MODEL,m.REVISION,m.MODEL_SHA),
    "1.5B":("Qwen/Qwen2.5-1.5B","cf341214a7c12d36db6c7fbbf8b113c7ed61502f",None),
}


def run(size,output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    from engine.repair_patch import model_id

    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    name,revision,expected=MODELS[size]
    report=dict(protocol="c2w-c4-recipient-comparison",status="INCONCLUSIVE",size=size,
                model=name,revision=revision,device="cpu",dtype="float32",
                torch=str(torch.__version__),transformers=transformers.__version__,
                fixture_sha256=a.FIXTURE_SHA,weights_edited=False,
                gradient_steps=0,heldout_scored=False,external_context=True,
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        m.write(output/"report.json",report)
        print("C2W_C4_PHASE",size,phase,flush=True)
    try:
        save("source")
        root=Path(snapshot_download(name,revision=revision,
                    allow_patterns=["*.safetensors","*.json","*.txt"]))
        if root.name!=revision:
            raise ValueError("unexpected resolved snapshot")
        fingerprint=model_id(root)
        if expected is not None and fingerprint!=expected:
            raise ValueError("original model fingerprint mismatch")
        report["source_sha256"]=fingerprint
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,
                 use_fast=True,trust_remote_code=False)
        fixture=m.fixture(tok)
        if m.sha(fixture)!=a.FIXTURE_SHA:
            raise ValueError("tokenizer fixture differs")
        rows,excluded=c3.cohorts(tok,fixture)
        prefixes={w:c3.common_prefix(tok,w) for w in c3.WORLDS}
        length=len(prefixes["A"][1])
        keep=prefixes["A"][2]
        if any(len(ids)!=length or slots!=keep for _,ids,slots in prefixes.values()):
            raise ValueError("unaligned common memory")
        for r in rows:
            for text,ids,_ in prefixes.values():
                if m.encode(tok,text+r["question"])!=ids+r["suffix"]:
                    raise ValueError("prefix boundary mismatch")
            if m.encode(tok,"\n"+r["question"])!=r["bare"]:
                raise ValueError("bare boundary mismatch")
        colors=set(fixture[0]["labels"].values())
        manifest=dict(rows=rows,excluded=excluded,
                      prefixes={w:dict(text=t,ids=i,keep=k) for w,(t,i,k) in prefixes.items()},
                      colors=sorted(colors))
        m.write(output/"manifest.json",manifest)
        report["manifest_sha256"]=m.sha(manifest)
        report["prefix_length"]=length
        save("load")
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if (model.config.model_type!="qwen2" or next(model.parameters()).dtype!=torch.float32
                or m.device(model).type!="cpu"):
            raise ValueError("recipient configuration")
        original=m.state_hash(model)
        report.update(layers=model.config.num_hidden_layers,
                      parameters=sum(p.numel() for p in model.parameters()),
                      state_sha256=original)
        save("bare")
        base_logits={r["id"]:m.direct(model,r["bare"]).clone() for r in rows}
        base={r["id"]:c3.scores(base_logits[r["id"]],r,tok) for r in rows}
        full={}
        for w,(_,ids,_) in prefixes.items():
            save(w)
            full[w]={r["id"]:c3.scores(m.direct(model,ids+r["suffix"]),r,tok) for r in rows}
            m.write(output/"evaluation.json",dict(base=base,full=full))
        metrics={arm:{w:c3.summarize(rows,s,base,colors,w) for w in ("A","B")} for arm,s in full.items()}
        gates=c3.gate(metrics)
        save("restore")
        for r in rows:
            if not torch.equal(m.direct(model,r["bare"]),base_logits[r["id"]]):
                raise RuntimeError("baseline changed")
        if m.state_hash(model)!=original or model_id(root)!=fingerprint:
            raise RuntimeError("model/source modified")
        evaluation=dict(base=base,full=full)
        m.write(output/"evaluation.json",evaluation)
        report.update(status="C4_ACQUISITION_SUPPORTED" if all(gates.values()) else "C4_ACQUISITION_NOT_SUPPORTED",
                      metrics=metrics,gates=gates,source_unchanged=True,state_unchanged=True,
                      baseline_restored=True,evaluation_sha256=m.sha(evaluation),
                      scored_forwards=4*len(rows),restoration_forwards=len(rows))
        save("complete")
        print("C2W_C4_METRICS",size,metrics,gates,flush=True)
        print("C2W_C4_RESULT",size,report["status"],flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",choices=tuple(MODELS),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.size,args.output)


if __name__=="__main__":
    main()
