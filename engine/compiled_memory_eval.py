"""Execute a source-bound single-world compiled memory on explicit bare token IDs.

Reports observations, never a capability certificate, checkpoint or weight edit.
Only local Qwen2 safetensors, eager FP32 CPU, the verified layer-20 convention.
"""
import hashlib
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from engine.compiled_memory import CompiledMemory, sha_file
from engine.repair_patch import model_id


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()


def state_sha(model):
    values={name:tensor_sha(t) for name,t in model.state_dict().items()}
    return hashlib.sha256(json.dumps(values,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest()


def inputs(model,memory,queries,spec):
    paths={k:Path(v).resolve(strict=True) for k,v in
           dict(model=model,memory=memory,queries=queries,spec=spec).items()}
    if not paths["model"].is_dir() or any(not paths[k].is_file() for k in ("memory","queries","spec")):
        raise ValueError("local model directory and three input files required")
    if paths["memory"].suffix!=".safetensors" or any(paths[k].suffix!=".json" for k in ("queries","spec")):
        raise ValueError("expected safetensors memory and JSON queries/spec")
    digests=json.loads(paths["spec"].read_text(encoding="utf-8"))
    keys={"base_sha256","memory_sha256","queries_sha256"}
    if not isinstance(digests,dict) or set(digests)!=keys or any(
            not isinstance(v,str) or not re.fullmatch(r"[a-f0-9]{64}",v) for v in digests.values()):
        raise ValueError("spec must contain the three SHA256 bindings")
    for k in ("memory","queries"):
        if sha_file(paths[k])!=digests[k+"_sha256"]:
            raise ValueError(k+" digest mismatch")
    rows=json.loads(paths["queries"].read_text(encoding="utf-8"))
    if (not isinstance(rows,list) or not 1<=len(rows)<=4096 or
            any(not isinstance(row,list) or not 1<=len(row)<=8192 or
                any(type(t) is not int or t<0 for t in row) for row in rows)):
        raise ValueError("queries require 1..4096 nonempty integer token sequences, length <=8192")
    if sha_file(paths["queries"])!=digests["queries_sha256"]:
        raise ValueError("queries changed during load")
    return paths,digests,rows


@torch.inference_mode()
def evaluate(model,memory,queries,spec):
    from transformers import AutoConfig, AutoModelForCausalLM
    paths,bindings,rows=inputs(model,memory,queries,spec)
    root=paths["model"]
    actual=model_id(root)
    if actual!=bindings["base_sha256"]:
        raise ValueError("actual base fingerprint mismatch")
    config=AutoConfig.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
    if config.model_type!="qwen2" or config.num_hidden_layers!=24:
        raise ValueError("only the verified 24-layer Qwen2 convention is supported")
    if any(max(row)>=config.vocab_size or len(row)>config.max_position_embeddings for row in rows):
        raise ValueError("query outside model vocabulary or context")
    mem=CompiledMemory.load(paths["memory"],expected_sha256=bindings["memory_sha256"],
        vocab_size=config.vocab_size,hidden_size=config.hidden_size,
        expected_source_sha256=bindings["base_sha256"],actual_source_sha256=actual)
    net=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
        trust_remote_code=False,use_safetensors=True,dtype=torch.float32,attn_implementation="eager").eval()
    if any(t.device.type!="cpu" or t.dtype!=torch.float32 for t in net.parameters()):
        raise ValueError("expected CPU FP32 model")
    before=state_sha(net)
    records=[]
    for i,ids in enumerate(rows):
        x=torch.tensor([ids],dtype=torch.long)
        result=net(input_ids=x,attention_mask=torch.ones_like(x),position_ids=torch.arange(len(ids)).unsqueeze(0),
                   use_cache=False,output_hidden_states=True,return_dict=True)
        rel=F.normalize(result.hidden_states[21][:,-1].float(),dim=-1)
        base=result.logits[:,-1].float()
        score,active=mem.apply(x,rel,base,net.lm_head.weight)
        if float(active.sum()) not in (0.,1.):
            raise RuntimeError("ambiguous address")
        chosen=int(active.argmax()) if active.any() else None
        equal=torch.equal(base,score)
        if chosen is None and not equal:
            raise RuntimeError("inactive output changed")
        records.append(dict(row=i,active=chosen,base_token=int(base.argmax()),memory_token=int(score.argmax()),
                            base_logits_sha256=tensor_sha(base[0]),memory_logits_sha256=tensor_sha(score[0]),
                            active_sha256=tensor_sha(active[0]),exact_base=equal))
    if (state_sha(net)!=before or model_id(root)!=actual or
            sha_file(paths["memory"])!=bindings["memory_sha256"] or
            sha_file(paths["queries"])!=bindings["queries_sha256"]):
        raise RuntimeError("source changed during evaluation")
    return dict(protocol="compiled-memory-eval-v1",bindings=bindings,rows=len(rows),
                active_rows=sum(r["active"] is not None for r in records),
                inactive_rows=sum(r["active"] is None for r in records),
                inactive_exact=sum(r["active"] is None and r["exact_base"] for r in records),
                records=records,base_state_sha256=before,source_unchanged=True,state_unchanged=True,
                architecture_extension=True,base_weights_edited=False,behavior_certified=False,
                gradient_steps=0)
