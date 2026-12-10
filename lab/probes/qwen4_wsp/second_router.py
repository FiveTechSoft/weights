"""Q1e: execute layer zero and capture the second native router."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_url
import requests
from safetensors.torch import save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer, Qwen4MoeTextExperts,
)

from lab.probes.qwen4_wsp.first_router import (
    CFG_SHA, INDEX_SHA, MODEL, REVISION, RUNTIME_REVISION, PREFIX,
    DTYPES, RangeReader, read_json, dump,
)
from lab.probes.qwen4_wsp.native_ple_rows import CaptureLookup, TABLE
from lab.probes.qwen4_wsp.native_slice import read_slice

CAP = 2*1024**3
CASES = ("arithmetic-0","code-0","prose-0")
SKIP = {"mlp.experts.gate_up_proj","mlp.experts.down_proj"}
PLE_WEIGHT = "ple.ple_embedding.ngram_embedding.weight"


class ExpertSlices(nn.Module):
    def __init__(self, config, reader):
        super().__init__()
        self.config = config
        self.reader = reader
        self.cache = {}
        self.records = []
        self.bytes = 0
        self.parity = []

    def fetch(self, expert):
        if expert not in self.cache:
            weights = []
            for proj,shape in (("gate_up_proj",[256,1024,2048]),("down_proj",[256,2048,512])):
                name = PREFIX+"layers.0.mlp.experts."+proj
                shard,url,_,_,_,_,_,_ = self.reader.info(name)
                size = 2*shape[1]*shape[2]
                if self.bytes+self.reader.bytes+size>CAP:
                    raise ValueError("fixed total byte budget exceeded")
                w,record = read_slice(self.reader.session,url,self.reader.headers[shard],name,expert,shape)
                self.bytes += record["bytes"]
                self.records.append(dict(shard=shard,**record))
                weights.append(w)
            self.cache[expert] = tuple(weights)
        return self.cache[expert]

    def forward(self, h, ids, coefficients):
        if (ids.ndim!=2 or ids.shape!=coefficients.shape or ids.shape[0]!=len(h)
                or ids.shape[1]!=8 or ids.dtype!=torch.long
                or (ids<0).any() or (ids>=256).any()
                or not torch.isfinite(coefficients).all()
                or (coefficients<0).any()):
            raise ValueError("invalid native routes")
        if (ids.sort(dim=-1).values.diff(dim=-1)==0).any():
            raise ValueError("duplicate expert route")
        selected = sorted(set(ids.flatten().tolist()))
        matrices = [self.fetch(e) for e in selected]
        cfg = copy.copy(self.config)
        cfg.num_experts = len(selected)
        with torch.device("meta"):
            native = Qwen4MoeTextExperts(cfg)
        native.eval()
        native.load_state_dict({"gate_up_proj":torch.stack([w[0] for w in matrices]),
                                "down_proj":torch.stack([w[1] for w in matrices])},assign=True)
        remap = torch.full((256,),-1,dtype=torch.long)
        remap[selected] = torch.arange(len(selected))
        value = native(h,remap[ids],coefficients)
        # Independent grouped implementation, preserving native accumulation order.
        expected = torch.zeros_like(h)
        for e,(gu,down) in zip(selected,matrices):
            slot,token = torch.where(ids.T==e)
            gate,up = F.linear(h[token],gu).chunk(2,dim=-1)
            y = F.linear(F.silu(gate)*up,down)
            expected.index_add_(0,token,(y*coefficients[token,slot,None]).to(h.dtype))
        exact = torch.equal(value,expected)
        self.parity.append(exact)
        if not exact or not torch.isfinite(value).all():
            raise ValueError("native compact expert parity failed")
        return value


class StopRouter(Exception):
    pass


def capture_router(layer, state, tokens, *, stop):
    captured = []
    def hook(_module,args,result):
        h = args[0].reshape(-1,layer.mlp.gate.hidden_dim)
        logits,weights,ids = result
        gate = layer.mlp.gate
        expected = F.linear(h,gate.weight)
        p = expected.softmax(dim=-1,dtype=torch.float32)
        w,i = p.topk(gate.top_k,dim=-1)
        if gate.norm_topk_prob:
            w = w/w.sum(dim=-1,keepdim=True)
        if not (torch.equal(logits,expected) and torch.equal(weights,w.to(logits.dtype))
                and torch.equal(ids,i) and all(torch.isfinite(x).all() for x in (h,logits,weights))):
            raise ValueError("native router replay mismatch")
        captured.append(dict(hidden=h.clone(),logits=logits.clone(),ids=ids.clone(),weights=weights.clone()))
        if stop:
            raise StopRouter()
    handle = layer.mlp.gate.register_forward_hook(hook)
    out = None
    try:
        try:
            out = layer(state,position_embeddings=None,attention_mask=None,
                        conv_mask=None,cache=None,ple_input_ids=tokens)
        except StopRouter:
            if not stop:
                raise
    finally:
        handle.remove()
    if len(captured)!=1 or (stop and out is not None) or (not stop and out is None):
        raise ValueError("router not reached as expected")
    return out,captured[0]


def load_layer(config, reader, index):
    with torch.device("meta"):
        layer = Qwen4MoeTextDecoderLayer(config,index)
    skip = SKIP | ({PLE_WEIGHT} if index==1 else set())
    state = layer.state_dict()
    if not skip.issubset(state):
        raise ValueError("unexpected layer state layout")
    loaded = {}
    for key in sorted(set(state)-skip):
        w = reader.fetch(PREFIX+f"layers.{index}."+key)
        if w.shape!=state[key].shape:
            raise ValueError("native parameter shape mismatch")
        loaded[key] = w
    missing,unexpected = layer.load_state_dict(loaded,strict=False,assign=True)
    if set(missing)!=skip or unexpected or any(t.is_meta for k,t in layer.state_dict().items() if k not in skip):
        raise ValueError("incomplete layer state")
    return layer.eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    cfg = read_json("config.json",CFG_SHA,out)["text_config"]
    index = read_json("model.safetensors.index.json",INDEX_SHA,out)["weight_map"]
    config = Qwen4MoeTextConfig(**cfg)
    if (config.layer_types[:2]!=["linear_attention","linear_attention"]
            or config.ple_layer_ids!=[2] or config.hidden_act!="silu"):
        raise ValueError("unsupported prefix configuration")
    summary = json.loads((args.prior/"summary.json").read_text())
    if (summary["verdict"]!="PLE_ROWS_VERIFIED" or not all(summary["gates"].values())
            or summary["revision"]!=REVISION or summary["runtime_revision"]!=RUNTIME_REVISION):
        raise ValueError("unexpected Q1d evidence")
    for filename,digest in (("config.json",CFG_SHA),("model.safetensors.index.json",INDEX_SHA)):
        if hashlib.sha256((args.prior/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError("prior checkpoint metadata mismatch")
    cases = {r["id"]:r for r in json.loads((args.prior/"cases.json").read_text())}
    addresses = json.loads((args.prior/"addresses.json").read_text())
    DTYPES["I64"] = (torch.int64,8)
    routes, tensors, ple_cache, embeds = [], {}, {}, {}
    with requests.Session() as session:
        reader = RangeReader(session,index)
        first = load_layer(config,reader,0)
        second = load_layer(config,reader,1)
        expert = ExpertSlices(config,reader)
        first.mlp.experts = expert
        native = second.ple.ple_embedding
        for key,expected in summary["checkpoint_hash_buffers"].items():
            if getattr(native,key).tolist()!=expected:
                raise ValueError("PLE hash buffer mismatch")
        def lookup(row):
            if row not in ple_cache:
                record = addresses[str(row)]
                source = record["source"]
                name = source["tensor"]
                if name!=TABLE+f".shard_{record['logical_shard']}.weight":
                    raise ValueError("PLE shard address mismatch")
                w = reader.fetch(name,row=record["local_row"])
                if reader.records[-1]["sha256"]!=source["sha256"] or w.shape!=(128,):
                    raise ValueError("Q1d row identity mismatch")
                ple_cache[row] = w
            return ple_cache[row]
        lookup_module = CaptureLookup(torch.bfloat16,128,lookup)
        native.ngram_embedding = lookup_module

        def run(case):
            tokens = torch.tensor([case["tokens"]],dtype=torch.long)
            for t in set(case["tokens"]):
                if t not in embeds:
                    embeds[t] = reader.fetch(PREFIX+"embed_tokens.weight",row=t)
            state = torch.stack([embeds[t] for t in case["tokens"]]).unsqueeze(0)
            h,route0 = capture_router(first,state.repeat(1,1,config.hc_count),tokens,stop=False)
            if not torch.isfinite(h).all():
                raise ValueError("nonfinite first layer output")
            _,route1 = capture_router(second,h,tokens,stop=True)
            if not torch.equal(lookup_module.ids,torch.tensor([case["rows"]],dtype=torch.long)):
                raise ValueError("Q1d address replay mismatch")
            if reader.bytes+expert.bytes>CAP:
                raise ValueError("total payload cap exceeded")
            return h,route0,route1

        for label in CASES:
            case = cases[label]
            h,r0,r1 = run(case)
            if label==CASES[0]:
                again,a0,a1 = run(case)
                if not (torch.equal(again,h) and all(torch.equal(r0[k],a0[k]) and torch.equal(r1[k],a1[k]) for k in r0)):
                    raise ValueError("same-run repeat mismatch")
            tensors[label+".layer0_output"] = h.contiguous()
            for layer,r in enumerate((r0,r1)):
                for key,value in r.items():
                    tensors[f"{label}.router{layer}.{key}"] = value.contiguous()
            routes.append(dict(id=label,tokens=case["tokens"],
                               layer0_ids=r0["ids"].tolist(),layer0_weights=r0["weights"].float().tolist(),
                               layer1_ids=r1["ids"].tolist(),layer1_weights=r1["weights"].float().tolist()))
            print("Q4_SECOND_ROUTER",label,len(case["tokens"]),len(expert.cache),flush=True)
        dump(out/"source.json",dict(model=MODEL,revision=REVISION,config_sha256=CFG_SHA,index_sha256=INDEX_SHA,
                                    runtime_revision=RUNTIME_REVISION,tensors=reader.records,expert_slices=expert.records))
        byte_count = reader.bytes+expert.bytes
        expert_count = len(expert.cache)
        exact_count = len(expert.parity)
    dump(out/"routes.json",routes)
    save_file(tensors,str(out/"activations.safetensors"))
    report = dict(verdict="SECOND_ROUTER_CAPTURED",model=MODEL,revision=REVISION,runtime_revision=RUNTIME_REVISION,
                  cases=len(routes),tokens=sum(len(r["tokens"]) for r in routes),real_first_layer_experts=expert_count,
                  actual_ple_rows=len(ple_cache),tensor_payload_bytes=byte_count,expert_parity_calls=exact_count,
                  gates=dict(all_cases=len(routes)==3,compact_native_exact=exact_count==4,
                             both_routers_exact=True,ple_address_and_rows_exact=True,
                             finite_outputs=True,repeat_exact=True,bounded_transfer=byte_count<=CAP),
                  full_model_executed=False,weights_modified=False,behavior_certified=False)
    if not all(report["gates"].values()):
        report["verdict"]="NOT_SUPPORTED"
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if all(report["gates"].values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
