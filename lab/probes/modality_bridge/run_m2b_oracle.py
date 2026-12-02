"""Admission of a frozen stronger recipient, no audio fitting or weight edits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from engine.repair_patch import model_id
from lab.probes.modality_bridge import run_m2a as a
from lab.probes.pretrained_edits import context_to_weights as m

MODEL="Qwen/Qwen2.5-1.5B"
REVISION="cf341214a7c12d36db6c7fbbf8b113c7ed61502f"
SOURCE="421b18dc431c26eed44824ba01a1982a6e82b0922c5d2bd528afe8ecfd067897"
STATE="321781416d521cc391643c3ea26c43218d7b0f58c53eda361f8b25055509d5d6"


def geometry(model,tok):
    _,targets,slots,_,_=a.layout(tok)
    states=np.stack([a.forward(model,targets[c],slots=slots,capture=True)[1] for c in a.COMBOS])
    result={}
    labels=np.array(a.COMBOS)
    for j in range(2):
        x=states[:,j]
        pred=np.stack([x[labels[:,j]==kind].mean(0) for kind in labels[:,j]])
        den=np.linalg.norm(x-x.mean(0))
        result[str(j)]=dict(conditional_mean_relative_error=float(np.linalg.norm(x-pred)/den) if den else None,
                            centered_norm=float(den),
                            fixed_tone_other_changes=[float(np.linalg.norm(x[np.flatnonzero(labels[:,j]==k)[0]]-
                                                                             x[np.flatnonzero(labels[:,j]==k)[1]]))
                                                       for k in range(2)],
                            state_norms=np.linalg.norm(x,axis=1).tolist(),
                            state_hashes=[m.tensor_sha(torch.from_numpy(row.copy())) for row in x])
    return result


def run(out):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    m.setup()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",model=MODEL,revision=REVISION,source_sha256=SOURCE,
                gradient_steps=0,weights_written=False,audio_fit=False,layer=a.LAYER,unique_cases=8)
    try:
        root=Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if root.name!=REVISION or model_id(root)!=SOURCE:
            raise ValueError("pinned recipient identity mismatch")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,use_fast=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
            trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if (model.config.model_type!="qwen2" or model.config.num_hidden_layers!=28 or
                next(model.parameters()).dtype!=torch.float32 or m.device(model).type!="cpu"):
            raise ValueError("recipient configuration")
        state=m.state_hash(model)
        if state!=STATE:
            raise ValueError("historical recipient state mismatch")
        _,_,_,_,choices=a.layout(tok)
        before=[m.tensor_sha(a.forward(model,a.ids(tok,t))) for t in a.TEXT]
        manifest=[dict(combo=list(c)) for c in a.COMBOS]
        observations=a.oracle(model,tok,manifest)
        rows=[]
        hits={arm:[0,0] for arm in ("text_oracle","slot_oracle")}
        for i,row in enumerate(observations):
            combo=a.COMBOS[i//2]
            j=i%2
            label=choices[combo[j]]
            for arm in hits:
                hits[arm][j]+=int(row[arm]["top"]==label)
            rows.append(dict(combo=list(combo),question=j,target=label,observations=row))
        geom=geometry(model,tok)
        after=[m.tensor_sha(a.forward(model,a.ids(tok,t))) for t in a.TEXT]
        if m.state_hash(model)!=state or model_id(root)!=SOURCE:
            raise RuntimeError("source changed")
        text_exact=sum(x==y for x,y in zip(before,after,strict=True))
        gates=dict(text_total=sum(hits["text_oracle"])>=7,
                   slot_total=sum(hits["slot_oracle"])>=6,
                   text_each=min(hits["text_oracle"])>=3,
                   slot_each=min(hits["slot_oracle"])>=3,
                   text_preservation=text_exact==20)
        report.update(status="M2B_RECIPIENT_QUALIFIED" if all(gates.values()) else "M2B_RECIPIENT_NOT_QUALIFIED",
            gates=gates,hits_by_question=hits,text_exact=text_exact,geometry=geom,
            base_state_sha256=state,source_unchanged=True)
        m.write(out/"evaluation.json",dict(rows=rows,text_before=before,text_after=after))
        m.write(out/"report.json",report)
        print("M2B_ORACLE_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        m.write(out/"report.json",report)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out.resolve())
