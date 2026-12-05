"""Q1b: real first-router trace using only required Qwen4 checkpoint ranges."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from huggingface_hub import hf_hub_download, hf_hub_url, snapshot_download
import requests
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

from lab.probes.qwen4_wsp.native_slice import (
    MODEL, REVISION, INDEX_SHA, RANGE_LIMIT, exact_range, read_header, dump,
)

CFG_SHA = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
RUNTIME_REVISION = "08641c5b43aff7e606734299c606e3a62171bc5f"
LIMIT = 384*1024*1024
PREFIX = "model.language_model."
DTYPES = {"BF16":(torch.bfloat16,2), "F32":(torch.float32,4), "F16":(torch.float16,2)}
PROMPTS = {
    "arithmetic":[
        "Calculate the sum of 18 and 27.", "Subtract 14 from 63.",
        "What is 9 multiplied by 12?", "Divide 144 by 12.",
        "Find the sum of 37 and 45.", "Subtract 29 from 81.",
        "What is 7 multiplied by 16?", "Divide 156 by 13.",
    ],
    "code":[
        "Write a Python function that reverses a list.", "Explain a SQL inner join.",
        "Write a JavaScript loop over an array.", "Show a Python dictionary lookup.",
        "Write a Python function that sorts a list.", "Explain a SQL left join.",
        "Show a JavaScript conditional expression.", "Write a Python set intersection.",
    ],
    "prose":[
        "Describe the sound of rain on a window.", "Explain why leaves change color.",
        "Describe a quiet garden in the morning.", "Summarize how a library works.",
        "Describe the sound of waves on a beach.", "Explain why the sky appears blue.",
        "Describe a busy market in the afternoon.", "Summarize how a museum works.",
    ],
}


class RangeReader:
    def __init__(self, session, weight_map):
        self.session = session
        self.weight_map = weight_map
        self.headers = {}
        self.records = []
        self.bytes = 0

    def info(self,name):
        shard = self.weight_map[name]
        if Path(shard).name!=shard or not shard.endswith(".safetensors"):
            raise ValueError("invalid shard name")
        url = hf_hub_url(MODEL,shard,revision=REVISION)
        if shard not in self.headers:
            self.headers[shard] = read_header(self.session,url)
        records,start,total,digest = self.headers[shard]
        info = records[name]
        shape = info["shape"]
        if not shape or any(type(d) is not int or d<=0 for d in shape) or info["dtype"] not in DTYPES:
            raise ValueError(f"unsupported tensor {name}")
        dtype,width = DTYPES[info["dtype"]]
        lo,hi = info["data_offsets"]
        if (type(lo) is not int or type(hi) is not int or lo<0
                or hi-lo!=math.prod(shape)*width or start+hi>total):
            raise ValueError(f"invalid data offsets {name}")
        return shard,url,start+lo,total,digest,shape,dtype,width

    def fetch(self,name,row=None):
        shard,url,start,total,header_sha,shape,dtype,width = self.info(name)
        full_shape = shape
        if row is not None:
            if len(shape)!=2 or not 0<=row<shape[0]:
                raise ValueError("invalid embedding row")
            start += row*shape[1]*width
            shape = shape[1:]
        nbytes = math.prod(shape)*width
        if self.bytes+nbytes>LIMIT:
            raise ValueError("aggregate tensor payload budget exceeded")
        raw = bytearray()
        for offset in range(0,nbytes,RANGE_LIMIT):
            chunk,n = exact_range(self.session,url,start+offset,min(RANGE_LIMIT,nbytes-offset))
            if n!=total:
                raise ValueError("shard length changed")
            raw.extend(chunk)
        self.bytes += nbytes
        w = torch.frombuffer(raw,dtype=dtype).clone().reshape(shape)
        if not torch.isfinite(w).all():
            raise ValueError(f"nonfinite tensor {name}")
        self.records.append(dict(tensor=name,row=row,shard=shard,offset=start,bytes=nbytes,
                                 shape=shape,full_shape=full_shape,dtype=str(dtype),
                                 sha256=hashlib.sha256(raw).hexdigest(),header_sha256=header_sha))
        return w


class StopAtRouter(Exception):
    pass


@torch.no_grad()
def trace(layer,embeddings):
    captured = []
    def hook(_module,args,output):
        if len(args)!=1 or not isinstance(output,tuple) or len(output)!=3:
            raise ValueError("unexpected native router interface")
        captured.append((args[0].detach().cpu().clone(),
                         *(v.detach().cpu().clone() for v in output)))
        raise StopAtRouter()
    handle = layer.mlp.gate.register_forward_hook(hook)
    try:
        # Exact upstream first-layer input expansion for text-only unpadded
        # prefill. Layer 0 is verified linear attention, so rotary embeddings
        # are not consumed; conv_mask=None represents an all-valid sequence.
        hc = layer.attn_hyper_connection.hc_count
        try:
            layer(embeddings.repeat(1,1,hc),position_embeddings=None,
                  attention_mask=None,conv_mask=None,cache=None,ple_input_ids=None)
        except StopAtRouter:
            pass
    finally:
        handle.remove()
    if len(captured)!=1:
        raise ValueError("native first router not reached exactly once")
    h,logits,weights,ids = captured[0]
    h = h.reshape(-1,layer.mlp.gate.hidden_dim)
    gate = layer.mlp.gate
    expected_logits = F.linear(h,gate.weight)
    probs = expected_logits.softmax(dim=-1,dtype=torch.float32)
    values,indices = probs.topk(gate.top_k,dim=-1)
    if gate.norm_topk_prob:
        values = values/values.sum(dim=-1,keepdim=True)
    values = values.to(expected_logits.dtype)
    if (logits.shape!=(embeddings.shape[1],gate.num_experts)
            or ids.shape!=(embeddings.shape[1],gate.top_k) or weights.shape!=ids.shape
            or not all(torch.isfinite(v).all() for v in (h,logits,weights))
            or (weights<0).any() or (ids<0).any() or (ids>=gate.num_experts).any()):
        raise ValueError("invalid native routing capture")
    ordered = ids.sort(dim=-1).values
    if (ordered[:,1:]==ordered[:,:-1]).any():
        raise ValueError("duplicate native route")
    parity = torch.equal(expected_logits,logits) and torch.equal(values,weights) and torch.equal(indices,ids)
    return dict(hidden=h,logits=logits,weights=weights,ids=ids),bool(parity)


def aggregate(rows,split,category):
    selected = [r for r in rows if r["split"]==split and r["category"]==category]
    mass = torch.zeros(256,dtype=torch.float64)
    hits = torch.zeros(256,dtype=torch.long)
    for row in selected:
        ids = torch.tensor(row["ids"][-1],dtype=torch.long)
        mass.index_add_(0,ids,torch.tensor(row["weights"][-1],dtype=torch.float64))
        hits.index_add_(0,ids,torch.ones_like(ids))
    return mass/len(selected),hits


def read_json(name,digest,out):
    raw = Path(hf_hub_download(MODEL,name,revision=REVISION)).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError(f"Q0 {name} digest mismatch")
    (out/name).write_bytes(raw)
    return json.loads(raw)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--content-audit-prior",type=Path,default=None)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    cfg = read_json("config.json",CFG_SHA,out)["text_config"]
    index = read_json("model.safetensors.index.json",INDEX_SHA,out)["weight_map"]
    if (cfg["num_hidden_layers"],cfg["num_experts"],cfg["num_experts_per_tok"],
        cfg["hidden_size"],cfg["moe_intermediate_size"])!=(40,256,8,2048,512):
        raise ValueError("geometry mismatch")
    config = Qwen4MoeTextConfig(**cfg)
    if config.layer_types[0]!="linear_attention" or 1 in config.ple_layer_ids:
        raise ValueError("first layer needs unsupported PLE or attention path")
    # Meta construction avoids allocation of the 1.5 GiB expert bank.
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(config,0)
    layer.eval()
    state = layer.state_dict()
    skip = {k for k in state if k.startswith("mlp.experts.")}
    if skip!={"mlp.experts.gate_up_proj","mlp.experts.down_proj"}:
        raise ValueError("unexpected expert state layout")
    # Official standard tokenizer fallback for plain text (no custom code).
    # If it was added after the original checkpoint revision, bind the newer
    # metadata revision only after verifying unchanged config and weight index.
    from huggingface_hub import HfApi
    import re
    api = HfApi()
    tokenizer_revision = REVISION
    required = {"tokenizer-compat/tokenizer.json","tokenizer-compat/tokenizer_config.json"}
    files = set(api.list_repo_files(MODEL,revision=tokenizer_revision))
    if not required.issubset(files):
        tokenizer_revision = api.model_info(MODEL,revision="main").sha
        if not isinstance(tokenizer_revision,str) or not re.fullmatch(r"[a-f0-9]{40}",tokenizer_revision):
            raise ValueError("unresolved tokenizer revision")
        files = set(api.list_repo_files(MODEL,revision=tokenizer_revision))
        for filename,digest in (("config.json",CFG_SHA),("model.safetensors.index.json",INDEX_SHA)):
            raw = Path(hf_hub_download(MODEL,filename,revision=tokenizer_revision)).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=digest:
                raise ValueError("tokenizer revision changes checkpoint metadata")
    if not required.issubset(files):
        raise ValueError("official standard tokenizer files unavailable")
    tok_path = snapshot_download(MODEL,revision=tokenizer_revision,allow_patterns=[
        "tokenizer-compat/tokenizer.json","tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/special_tokens_map.json","tokenizer-compat/vocab.json",
        "tokenizer-compat/merges.txt"])
    compat = Path(tok_path)/"tokenizer-compat"
    tokenizer_identity = dict(revision=tokenizer_revision,kind="official tokenizer-compat",
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(compat.iterdir()) if p.is_file()},
        reference_encoder_parity_verified=False)
    dump(out/"tokenizer.json",tokenizer_identity)
    tok = AutoTokenizer.from_pretrained(str(compat),local_files_only=True,trust_remote_code=False)
    rows,cache = [],{}
    parity,repeat = [],[]
    with requests.Session() as session:
        reader = RangeReader(session,index)
        loaded = {}
        for key in sorted(set(state)-skip):
            w = reader.fetch(PREFIX+"layers.0."+key)
            if w.shape!=state[key].shape:
                raise ValueError(f"native parameter shape mismatch: {key}")
            loaded[key] = w
        missing,unexpected = layer.load_state_dict(loaded,strict=False,assign=True)
        if set(missing)!=skip or unexpected or any(
                t.is_meta for k,t in layer.state_dict().items() if k not in skip):
            raise ValueError("incomplete nonexpert state")
        print("Q4_PREFIX_LOADED",reader.bytes,len(loaded),flush=True)
        variants = [("answer"," Answer:")]
        if args.content_audit_prior is not None:
            variants += [("response"," Response:"),("none","")]
        for category,prompts in PROMPTS.items():
            for i,prompt in enumerate(prompts):
                for variant,suffix in variants:
                    text = prompt+suffix
                    tokens = tok(text,add_special_tokens=False).input_ids
                    if not 1<=len(tokens)<=64:
                        raise ValueError("invalid prompt length")
                    for token in set(tokens):
                        if token not in cache:
                            cache[token] = reader.fetch(PREFIX+"embed_tokens.weight",row=token)
                    embeddings = torch.stack([cache[t] for t in tokens]).unsqueeze(0)
                    data,ok = trace(layer,embeddings)
                    parity.append(ok)
                    if i==0 and variant=="answer":
                        again,ok2 = trace(layer,embeddings)
                        repeat.append(ok2 and all(torch.equal(data[k],again[k]) for k in data))
                    row = dict(category=category,split="discovery" if i<4 else "validation",
                               prompt=text,tokens=tokens,ids=data["ids"].tolist(),
                               weights=data["weights"].float().tolist(),router_replay_exact=ok)
                    if args.content_audit_prior is not None:
                        row.update(prompt_id=f"{category}-{i}",variant=variant)
                    rows.append(row)
                    dump(out/"routes.json",rows)
                    print("Q4_ROUTE",category,i,variant,len(tokens),ok,flush=True)
        dump(out/"source.json",dict(model=MODEL,revision=REVISION,config_sha256=CFG_SHA,
                                    index_sha256=INDEX_SHA,runtime_revision=RUNTIME_REVISION,
                                    tokenizer=tokenizer_identity,tensor_payload_bytes=reader.bytes,tensors=reader.records))
        byte_count = reader.bytes
    if args.content_audit_prior is not None:
        from lab.probes.qwen4_wsp.route_content import summarize
        prior = args.content_audit_prior.resolve()
        reference_source = json.loads((prior/"source.json").read_text())
        if (reference_source["revision"]!=REVISION
                or reference_source["runtime_revision"]!=RUNTIME_REVISION
                or reference_source["index_sha256"]!=INDEX_SHA
                or reference_source["tokenizer"]!=tokenizer_identity):
            raise ValueError("Q1b source or tokenizer identity mismatch")
        reference = json.loads((prior/"routes.json").read_text())
        report = summarize(rows,reference,byte_count,LIMIT)
        report.update(model=MODEL,revision=REVISION,runtime_revision=RUNTIME_REVISION,
                      tokenizer=tokenizer_identity,full_model_executed=False,
                      behavior_certified=False,causal_specialization_verified=False)
        dump(out/"summary.json",report)
        print(json.dumps(report,indent=2),flush=True)
        return 0 if report["verdict"]=="DIAGNOSTIC_COMPLETE" else 1
    ranking = {}
    for category in PROMPTS:
        discovery,hits = aggregate(rows,"discovery",category)
        validation,val_hits = aggregate(rows,"validation",category)
        top = sorted(range(256),key=lambda e:(-float(discovery[e]),e))[:8]
        rank = {e:i+1 for i,e in enumerate(sorted(range(256),key=lambda e:(-float(validation[e]),e)))}
        ranking[category] = [dict(expert=e,discovery_mass=float(discovery[e]),
                                  discovery_hits=int(hits[e]),validation_mass=float(validation[e]),
                                  validation_hits=int(val_hits[e]),validation_rank=rank[e]) for e in top]
    gates = dict(all_prompts=len(rows)==24,router_replay=all(parity) and len(parity)==24,
                 exact_repeat=len(repeat)==3 and all(repeat),
                 bounded_transfer=byte_count<=LIMIT)
    summary = dict(verdict="FIRST_ROUTER_CAPTURED" if all(gates.values()) else "NOT_SUPPORTED",
                   model=MODEL,revision=REVISION,runtime_revision=RUNTIME_REVISION,
                   tokenizer=tokenizer_identity,layer=0,prompts=len(rows),tokens=sum(len(r["tokens"]) for r in rows),
                   tensor_payload_bytes=byte_count,loaded_nonexpert_tensors=len(loaded),
                   embedding_rows=len(cache),ranking=ranking,gates=gates,
                   full_model_executed=False,behavior_certified=False,
                   causal_specialization_verified=False)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if all(gates.values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
