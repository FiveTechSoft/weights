"""Engineering replay of the actual compact30 A-only checkpoint; no new fit."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from engine import compact_memory as cm
from engine.repair_patch import model_id

ALL_SHA = "599b8d1fa42a127375bfe35a8b6ae18c244dc7f25212f132d1181b25f269ec44"
SINGLE_SHA = "305114e6b5889f5ba00adbfae4ac4446f10d12679835aa0f852583a4e582eff8"


def state_hash(model):
    h = hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        v = value.detach().cpu().contiguous()
        h.update(json.dumps([name,list(v.shape),str(v.dtype)]).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def run(evidence,output):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    report=json.loads((evidence/"report.json").read_text())
    if (report["status"]!="COMPACT30_PORTABLE_SUPPORTED"
            or report["checkpoint_sha256"]!=ALL_SHA or report["single_sha256"]!=SINGLE_SHA
            or not all(report["portable_audit"]["gates"].values())):
        raise ValueError("unexpected source evidence")
    raw=(evidence/"compact.safetensors").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ALL_SHA:
        raise ValueError("all-arm reference fingerprint")
    reference=load(raw)
    single=load((evidence/"compact_A.safetensors").read_bytes())
    expected={k:v for k,v in reference.items() if not k.startswith("hidden_") or k=="hidden_A"}
    if set(single)!=set(expected) or any(not torch.equal(v,expected[k]) for k,v in single.items()):
        raise ValueError("single-world tensor parity failure")
    queries=json.loads((evidence/"unlabeled.json").read_text())
    if len(queries)!=289 or len({tuple(v) for v in queries})!=289:
        raise ValueError("unexpected query count")
    root=Path(snapshot_download(cm.MODEL,revision=cm.REVISION,
              allow_patterns=["*.safetensors","*.json","*.txt"]))
    recipient=cm.CompactRecipient.load(root,evidence/"compact_A.safetensors",SINGLE_SHA)
    model=recipient.model
    original=state_hash(model)
    before=hashlib.sha256((evidence/"compact_A.safetensors").read_bytes()).hexdigest()
    results=[]
    for i,ids in enumerate(queries):
        x=torch.tensor([ids],dtype=torch.long)
        out=model(input_ids=x,attention_mask=torch.ones_like(x),
                 position_ids=torch.arange(x.shape[1]).unsqueeze(0),
                 use_cache=False,output_hidden_states=True,return_dict=True)
        rel=F.normalize(out.hidden_states[21][:,-1].float(),dim=-1)
        base=out.logits[:,-1].float()
        bits=(((x.unsqueeze(-1)>>torch.arange(18))&1)*2-1).float().transpose(1,2)
        hit=F.relu(F.conv1d(F.pad(bits,(reference["conv"].shape[-1]-1,0)),
                           reference["conv"],reference["bias"])).amax(-1)
        active=hit*(hit.sum(-1,keepdim=True)==1)*(rel@reference["relation"]>0).unsqueeze(-1)
        expected=base+F.linear(active@reference["hidden_A"],model.lm_head.weight)
        actual,selected=recipient.next_logits(ids)
        if not torch.equal(active,selected) or not torch.equal(expected,actual):
            raise RuntimeError(f"single-world runtime replay mismatch at row {i}")
        if not selected.any() and not torch.equal(actual,base):
            raise RuntimeError("inactive output changed")
        results.append(dict(row=i,active=bool(selected.any()),exact=True,
                            prediction=int(actual.argmax())))
    if state_hash(model)!=original or hashlib.sha256((evidence/"compact_A.safetensors").read_bytes()).hexdigest()!=before or model_id(root)!=cm.SOURCE_SHA:
        raise RuntimeError("model, memory or source changed")
    result=dict(status="COMPACT_RUNTIME_SUPPORTED",rows=len(results),
                exact=sum(r["exact"] for r in results),active=sum(r["active"] for r in results),
                inactive=sum(not r["active"] for r in results),memory_sha256=SINGLE_SHA,
                recipient_sha256=cm.SOURCE_SHA,model_state_sha256=original,
                source_unchanged=True,weights_written=False,scope="single-world next-token replay",
                records=results)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("C2W_COMPACT_RUNTIME_RESULT",{k:v for k,v in result.items() if k!="records"},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.evidence,a.output)
