"""Gradient-free append compiler for the verified Qwen color-memory extension.

No original model write, relation refit, semantic address search or native patch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
from safetensors.torch import load_file, save_file

from engine.compact_memory import CompactRecipient, SOURCE_SHA, VOCAB, HIDDEN
from engine.compiled_memory import CompiledMemory, sha_file
from engine.repair_patch import model_id

COLORS=("red","blue","green","black","white")
FIT=("The registered color of {entity} is","The color assigned to {entity} is")


def state_sha(model):
    hashes={k:hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()
            for k,v in model.state_dict().items()}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def read_spec(path):
    raw=Path(path).read_bytes()
    spec=json.loads(raw)
    if not isinstance(spec,dict) or set(spec)!={"version","base_sha256","memory_sha256","facts"}:
        raise ValueError("invalid compiler spec")
    if type(spec["version"]) is not int or spec["version"]!=1 or spec["base_sha256"]!=SOURCE_SHA:
        raise ValueError("unsupported compiler version or source")
    if not isinstance(spec["memory_sha256"],str) or not re.fullmatch(r"[a-f0-9]{64}",spec["memory_sha256"]):
        raise ValueError("memory digest required")
    facts=spec["facts"]
    if not isinstance(facts,list) or not 1<=len(facts)<=100:
        raise ValueError("expected 1..100 new facts")
    names=[]
    for f in facts:
        if (not isinstance(f,dict) or set(f)!={"entity","color"} or not isinstance(f["entity"],str)
                or not re.fullmatch(r"[A-Z][a-z]{5,23}",f["entity"]) or f["color"] not in COLORS):
            raise ValueError("expected fictional ASCII entity and supported color")
        names.append(f["entity"])
    if len(set(names))!=len(names):
        raise ValueError("duplicate entity")
    return spec,hashlib.sha256(raw).hexdigest()


def patterns_of(p):
    c=p["conv"]
    n=c.shape[1]
    result=[]
    for row in c:
        length=int((row!=0).any(dim=0).sum())
        block=row[:,-length:]
        result.append(((block.T.long()+1)//2 @ (1<<torch.arange(n,dtype=torch.long))).tolist())
    return result


def contains(seq,pattern):
    return any(seq[i:i+len(pattern)]==pattern for i in range(len(seq)-len(pattern)+1))


def append_tensors(old,patterns,values,*,vocab=VOCAB,hidden=HIDDEN):
    kwargs=dict(vocab_size=vocab,hidden_size=hidden,expected_source_sha256=SOURCE_SHA,actual_source_sha256=SOURCE_SHA)
    CompiledMemory(old,**kwargs)
    prior=patterns_of(old)
    all_patterns=prior+[list(p) for p in patterns]
    if not patterns or any(not p or any(type(t) is not int or not 0<=t<vocab for t in p) for p in all_patterns):
        raise ValueError("invalid address patterns")
    if any(contains(p,q) for i,p in enumerate(all_patterns) for j,q in enumerate(all_patterns) if i!=j):
        raise ValueError("duplicate or substring address collision")
    if values.shape!=(len(patterns),hidden) or values.dtype!=torch.float32 or values.device.type!="cpu" or not torch.isfinite(values).all():
        raise ValueError("invalid appended hidden values")
    n=(vocab-1).bit_length()
    width=max(old["conv"].shape[-1],max(map(len,patterns)))
    conv=torch.zeros(len(all_patterns),n,width,dtype=torch.float32)
    bias=torch.empty(len(all_patterns),dtype=torch.float32)
    for i,p in enumerate(all_patterns):
        ids=torch.tensor(p,dtype=torch.long)
        bits=(((ids[:,None]>>torch.arange(n))&1)*2-1).float()
        conv[i,:,-len(p):]=bits.T
        bias[i]=1-n*len(p)
    k=len(prior)
    if not torch.equal(conv[:k,:,-old["conv"].shape[-1]:],old["conv"]) or not torch.equal(bias[:k],old["bias"]):
        raise RuntimeError("original addresses changed")
    result=dict(conv=conv,bias=bias,relation=old["relation"].clone(),
                hidden_A=torch.cat((old["hidden_A"],values),dim=0).contiguous())
    CompiledMemory(result,**kwargs)
    if not torch.equal(result["hidden_A"][:k],old["hidden_A"]) or not torch.equal(result["relation"],old["relation"]):
        raise RuntimeError("original memory changed")
    return result


def entity_pattern(tokenizer,entity):
    text="The registered color of "+entity
    enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    indices=[i for i,(l,r) in enumerate(enc["offset_mapping"]) if l<len(text) and r>len(text)-len(entity)]
    if not indices or indices!=list(range(indices[0],indices[-1]+1)):
        raise ValueError("entity token span")
    return [enc["input_ids"][i] for i in indices]


@torch.inference_mode()
def final_hidden(model,ids):
    x=torch.tensor([ids],dtype=torch.long)
    result=model(input_ids=x,attention_mask=torch.ones_like(x),position_ids=torch.arange(x.shape[1]).unsqueeze(0),
                 use_cache=False,output_hidden_states=True,return_dict=True)
    h=result.hidden_states[-1][0,-1].float()
    if not torch.isfinite(h).all() or not torch.allclose(model.lm_head(h),result.logits[0,-1],atol=1e-4,rtol=1e-5):
        raise RuntimeError("invalid final hidden projection")
    return h.clone()


def compile_memory(root,prior,spec_path,output):
    root,prior,spec_path,output=(Path(p).resolve() for p in (root,prior,spec_path,output))
    if output.exists() or any(output==p or p in output.parents for p in (root,prior.parent,spec_path.parent)):
        raise ValueError("require a new output directory outside inputs")
    spec,spec_sha=read_spec(spec_path)
    digest=spec["memory_sha256"]
    recipient=CompactRecipient.load(root,prior,digest)
    old=load_file(str(prior),device="cpu")
    if sha_file(prior)!=digest:
        raise ValueError("old memory changed during load")
    tok,model=recipient.tokenizer,recipient.model
    before=state_sha(model)
    patterns=[entity_pattern(tok,f["entity"]) for f in spec["facts"]]
    all_patterns=patterns_of(old)+patterns
    # Preflight all addresses and all training prompts before any teacher inference.
    append_tensors(old,patterns,torch.zeros(len(patterns),HIDDEN))
    traces=[]
    for i,f in enumerate(spec["facts"]):
        pairs=[]
        for t in FIT:
            q=t.format(entity=f["entity"])
            bare=tok.encode("\n"+q,add_special_tokens=False)
            full=tok.encode("\n"+q+" "+f["color"],add_special_tokens=False)
            teacher=tok.encode("\nThe registered color of "+f["entity"]+" is "+f["color"]+".\n"+q,add_special_tokens=False)
            if len(full)!=len(bare)+1 or full[:-1]!=bare:
                raise ValueError("answer token boundary")
            if [j for j,p in enumerate(all_patterns) if contains(bare,p)]!=[len(old["bias"])+i]:
                raise ValueError("training address mismatch")
            pairs.append((bare,teacher))
        traces.append(pairs)
    values=torch.stack([torch.stack([final_hidden(model,t)-final_hidden(model,b) for b,t in pairs]).mean(0)
                        for pairs in traces])
    candidate=append_tensors(old,patterns,values)
    if (state_sha(model)!=before or model_id(root)!=SOURCE_SHA or sha_file(prior)!=digest
            or sha_file(spec_path)!=spec_sha):
        raise RuntimeError("compiler input changed")
    output.mkdir(parents=True,exist_ok=False)
    file=output/"compact_A.safetensors"
    save_file(candidate,str(file))
    reload=load_file(str(file),device="cpu")
    if set(reload)!=set(candidate) or any(not torch.equal(v,reload[k]) for k,v in candidate.items()):
        raise RuntimeError("candidate roundtrip mismatch")
    report=dict(status="CANDIDATE_COMPILED",base_sha256=SOURCE_SHA,base_state_sha256=before,
        prior_sha256=digest,spec_sha256=spec_sha,memory_sha256=sha_file(file),
        old_facts=len(old["bias"]),new_facts=len(patterns),total_facts=len(candidate["bias"]),
        file_bytes=file.stat().st_size,gradient_steps=0,relation_refit=False,base_weights_edited=False,
        architecture_extension=True,old_tensors_preserved=True,source_unchanged=True,behavior_certified=False)
    (output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","prior","spec","out"):
        p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(compile_memory(a.model,a.prior,a.spec,a.out),sort_keys=True))
