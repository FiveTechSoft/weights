"""Actual Qwen4 prefix causal diagnostic: full layer 0, native layer 1 PLE and router.

Loads only non-expert tensors, selected layer-0 experts, and referenced rows.
Upstream decoder and PLE execute unchanged; sparse expert/embedding storage
replaces dense allocation. Stops before layer-1 experts. Synthetic edit target,
not next-token behavior, knowledge acquisition or a full-model benchmark.
"""
import argparse
import json
from pathlib import Path
import math
import torch
from torch import nn
import torch.nn.functional as F

from engine import weight_diff as wd
from lab.probes.qwen_arch_audit import Budget, MIB, read_json
from lab.probes.qwen_ple_addresses import REPO, REV, PREFIX
from lab.probes.qwen_ple_compile import digest
from lab.probes.qwen_ple_gguf_patch import range_fetch
from lab.probes.qwen_ple_overlay import ROWS, DIM, PATTERN

ROOT = "model.language_model."
EXPERTS = {"mlp.experts.gate_up_proj", "mlp.experts.down_proj"}
TABLE = "ple.ple_embedding.ngram_embedding.weight"
PROMPTS = ("The capital of Zavrenok is", "What is the capital of Zavrenok?",
           "The population of Zavrenok is")
RUNTIME = "08641c5b43aff7e606734299c606e3a62171bc5f"

class LazyExperts(nn.Module):
    """Same eager expert equations/ordering as pinned upstream, bounded reads."""
    def __init__(self, reader, activation):
        super().__init__()
        self.reader, self.activation = reader, activation
        self.cache = {}
        self.calls = 0

    def forward(self, hidden_states, top_k_index, top_k_weights):
        self.calls += 1
        if hidden_states.ndim != 2 or hidden_states.shape[-1] != 2048:
            raise ValueError("unexpected routed hidden states")
        if top_k_index.shape != top_k_weights.shape or top_k_index.shape[-1] != 8:
            raise ValueError("unexpected router output")
        out = torch.zeros_like(hidden_states)
        for expert in sorted(set(top_k_index.flatten().tolist())):
            if not 0 <= expert < 256:
                raise ValueError("expert index outside bank")
            if expert not in self.cache:
                prefix = ROOT + "layers.0.mlp.experts."
                gu = self.reader.get_rows(prefix+"gate_up_proj", expert, 1).squeeze(0)
                down = self.reader.get_rows(prefix+"down_proj", expert, 1).squeeze(0)
                if gu.shape!=(1024,2048) or down.shape!=(2048,512) or not torch.isfinite(gu).all() or not torch.isfinite(down).all():
                    raise ValueError("invalid expert slice")
                self.cache[expert] = (gu,down)
            gu,down = self.cache[expert]
            slot, token = torch.where(top_k_index.T == expert)
            # Match the upstream [expert, top-k slot, token] traversal.
            gate,up = F.linear(hidden_states[token],gu).chunk(2,dim=-1)
            y = F.linear(self.activation(gate)*up,down)
            out.index_add_(0,token,(y*top_k_weights[token,slot,None]).to(out.dtype))
        return out

class SparseRows(nn.Module):
    """Lookup actual addressed BF16 rows; reject any hash trace mismatch."""
    def __init__(self, reader, expected):
        super().__init__()
        self.register_buffer("weight",torch.empty(0,dtype=torch.bfloat16),persistent=False)
        self.reader,self.expected=reader,expected
        self.cache={}
        self.overrides={}
        self.calls=0

    def forward(self, ids):
        self.calls += 1
        if not torch.equal(ids.cpu(),self.expected):
            raise ValueError("native PLE hash differs from audited addresses")
        values=[]
        for addr in ids.flatten().tolist():
            if addr not in self.cache:
                shard,row=divmod(addr,ROWS)
                if not 0<=shard<128:
                    raise ValueError("invalid PLE address")
                name=PREFIX+f"ngram_embedding.shard_{shard}.weight"
                v=self.reader.get_rows(name,row,1).flatten()
                if v.shape!=(DIM,) or v.dtype!=torch.bfloat16 or not torch.isfinite(v).all():
                    raise ValueError("invalid PLE row")
                self.cache[addr]=v
            values.append(self.overrides.get(addr,self.cache[addr]))
        return torch.stack(values).reshape(*ids.shape,DIM)

class StopAtRouter(Exception):
    pass

def rel(a,b):
    return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-30))

def stats(a,b):
    d=a.float()-b.float()
    return {"relative_l2":rel(a,b),"max_abs":float(d.abs().max()),"changed_components":int((a!=b).sum())}

def load_layer(config, number, reader, cls):
    with torch.device("meta"):
        layer=cls(config,number)
    state=layer.state_dict()
    skipped=EXPERTS | ({TABLE} if number==1 else set())
    if not skipped.issubset(state):
        raise ValueError("native state layout changed")
    loaded={}
    for key in sorted(set(state)-skipped):
        name=ROOT+f"layers.{number}."+key
        v=reader.get(name)
        if v.shape!=state[key].shape or not torch.isfinite(v).all():
            raise ValueError("invalid native tensor "+name)
        loaded[key]=v
    missing,unexpected=layer.load_state_dict(loaded,strict=False,assign=True)
    if set(missing)!=skipped or unexpected or any(t.is_meta for k,t in layer.state_dict().items() if k not in skipped):
        raise ValueError("incomplete native state")
    return layer.eval()

@torch.no_grad()
def run(args,result):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

    patch=json.loads(args.patch.read_text())
    evidence=json.loads(args.addresses.read_text())
    if patch["revision"]!=REV or evidence["revision"]!=REV or patch["status"]!="compiled":
        raise ValueError("wrong patch or evidence revision")
    traces=evidence["traces"]
    edited={r["address"]:r for r in patch["patch"]}
    if not 0<len(edited)<=16 or len(edited)!=len(patch["patch"]):
        raise ValueError("invalid patch rows")
    config=Qwen4MoeTextConfig(**read_json(f"https://huggingface.co/{REPO}/resolve/{REV}/config.json")["text_config"])
    if config.layer_types[:2]!=["linear_attention","linear_attention"] or 1 in config.ple_layer_ids or 2 not in config.ple_layer_ids or (config.hidden_size,config.hc_count,config.num_experts,config.num_experts_per_tok)!=(2048,4,256,8):
        raise ValueError("unsupported native prefix geometry")
    index=read_json(f"https://huggingface.co/{REPO}/resolve/{REV}/model.safetensors.index.json")["weight_map"]
    keys=[k for k in index if k.startswith(ROOT+"layers.0.") or (k.startswith(ROOT+"layers.1.") and "ngram_embedding.shard_" not in k)]
    keys.append(ROOT+"embed_tokens.weight")
    for p in PROMPTS:
        for t in traces[p]:
            for addr in t["rows"]:
                keys.append(PREFIX+f"ngram_embedding.shard_{addr//ROWS}.weight")
    budget=Budget(1536*MIB)
    fetch=range_fetch(REPO,REV,budget)
    reader=wd.RangeSafetensors(sorted({index[k] for k in keys}),fetch)
    for name,shape in (("gate_up_proj",(256,1024,2048)),("down_proj",(256,2048,512))):
        if reader.shape(ROOT+"layers.0.mlp.experts."+name)!=shape:
            raise ValueError("unexpected packed expert shape")
    layer0=load_layer(config,0,reader,Qwen4MoeTextDecoderLayer)
    layer1=load_layer(config,1,reader,Qwen4MoeTextDecoderLayer)
    expert=LazyExperts(reader,layer0.mlp.experts.act_fn)
    layer0.mlp.experts=expert
    result.update(range_budget=budget.limit, runtime_revision=RUNTIME, revision=REV, prompts={})
    # Verify actual hash buffers before using native sparse storage.
    for attr,key in (("layer_multipliers","multipliers"),("ngram_heads_vocab_sizes","sizes"),("ngram_heads_offsets","offsets")):
        if getattr(layer1.ple.ple_embedding,attr).tolist()!=evidence[key]:
            raise ValueError("native PLE hash metadata mismatch")
    if layer1.ple.ple_embedding.eos_token_id!=evidence["eos"]:
        raise ValueError("native EOS mismatch")
    replacement={}
    placebo={}
    rng=torch.Generator().manual_seed(20261205)
    ds,ps,olds=[],[],[]
    for addr,r in sorted(edited.items()):
        shard,row=divmod(addr,ROWS)
        name=PREFIX+f"ngram_embedding.shard_{shard}.weight"
        if r["tensor"]!=name or r["row"]!=row or not PATTERN.fullmatch(name):
            raise ValueError("row coordinate mismatch")
        old=reader.get_rows(name,row,1).flatten()
        new=torch.tensor(r["replacement_bf16_as_float"],dtype=torch.float32)
        if old.dtype!=torch.bfloat16 or digest(old)!=r["source_sha256"] or new.shape!=(DIM,) or not torch.isfinite(new).all() or not torch.equal(new.to(torch.bfloat16).float(),new):
            raise ValueError("source or replacement mismatch")
        d=new-old.float()
        p=torch.randn(DIM,generator=rng)
        p-=d*(p@d)/(d@d)
        p*=d.norm()/p.norm()
        replacement[addr]=new.to(torch.bfloat16)
        placebo[addr]=(old.float()+p).to(torch.bfloat16)
        ds.append(d);ps.append(placebo[addr].float()-old.float());olds.append(old.float())
    d,p,old=torch.cat(ds),torch.cat(ps),torch.cat(olds)
    ratio=float(p.norm()/d.norm()); cosine=float(torch.dot(d,p)/(d.norm()*p.norm()))
    if not .8<=ratio<=1.2 or abs(cosine)>.2 or not 0<float(d.norm()/old.norm())<=.05:
        raise ValueError("patch or placebo norm gate failed")
    result["placebo"]={"norm_ratio":ratio,"cosine":cosine}
    cache={}
    directed_state=None
    for prompt in PROMPTS:
        trace=traces[prompt]
        ids=torch.tensor([[x["token"] for x in trace]],dtype=torch.long)
        expected=torch.tensor([[x["rows"] for x in trace]],dtype=torch.long)
        hit=bool(set(expected.flatten().tolist())&set(edited))
        for t in ids.flatten().tolist():
            if t not in cache:
                cache[t]=reader.get_rows(ROOT+"embed_tokens.weight",t,1).flatten()
        embeddings=torch.stack([cache[t] for t in ids.flatten().tolist()]).unsqueeze(0)
        prefix=layer0(embeddings.repeat(1,1,config.hc_count),position_embeddings=None,attention_mask=None,conv_mask=None,cache=None,ple_input_ids=None)
        if prefix.shape!=(1,ids.shape[1],8192) or not torch.isfinite(prefix).all():
            raise ValueError("invalid native prefix")
        lookup=SparseRows(reader,expected)
        layer1.ple.ple_embedding.ngram_embedding=lookup
        def arm(overrides):
            lookup.overrides=overrides
            captured={}
            def ple_hook(module,args,output):
                captured["ple"]=output.detach().clone()
            def gate_hook(module,args,output):
                captured["hidden"]=args[0].detach().clone()
                captured["logits"],captured["weights"],captured["ids"]=[x.detach().clone() for x in output]
                raise StopAtRouter()
            handles=[layer1.ple.register_forward_hook(ple_hook),layer1.mlp.gate.register_forward_hook(gate_hook)]
            try:
                try:
                    layer1(prefix.clone(),position_embeddings=None,attention_mask=None,conv_mask=None,cache=None,ple_input_ids=ids)
                except StopAtRouter:
                    pass
            finally:
                for h in handles: h.remove()
            if set(captured)!={"ple","hidden","logits","weights","ids"} or not all(torch.isfinite(x).all() for x in captured.values()):
                raise ValueError("invalid native causal capture")
            return captured
        base=arm({})
        random=arm(placebo)
        wsp=arm(replacement)
        restored=arm({})
        row={"hit":hit,"tokens":ids.numel(),"native_hash_calls":lookup.calls,
             "restored_exact":all(torch.equal(base[k],restored[k]) for k in base),
             "arms":{}}
        for label,x in (("placebo",random),("wsp",wsp)):
            row["arms"][label]={k:stats(x[k],base[k]) for k in ("ple","hidden","logits","weights")}
            row["arms"][label]["topk_changed_tokens"]=int((x["ids"]!=base["ids"]).any(dim=-1).sum())
        if args.directed:
            from lab.probes.qwen_ple_directed import fit,evaluate
            if prompt==PROMPTS[0]:
                if not hit or not row["restored_exact"] or row["arms"]["wsp"]["ple"]["relative_l2"]<1e-5 or row["arms"]["wsp"]["logits"]["relative_l2"]<1e-5:
                    raise ValueError("native target causal prerequisite failed")
                directed_state=fit(arm,base,old,sorted(edited))
                result["directed_fit"]={k:v for k,v in directed_state.items() if k not in ("edit","placebos")}
            if directed_state["status"]=="compiled":
                row["directed"]=evaluate(arm,base,directed_state)
                print("DIRECTED_ROUTING",prompt,json.dumps(row["directed"]),flush=True)
        result["prompts"][prompt]=row
        result["range_bytes_charged"]=budget.used
        result["experts_loaded"]=len(expert.cache)
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print("NATIVE_PLE_CAUSAL",prompt,json.dumps(row),flush=True)
    rows=result["prompts"]
    target=rows[PROMPTS[0]]
    gates={"target_hit":target["hit"],"negative_no_hit":not rows[PROMPTS[2]]["hit"],
           "exact_rollback":all(r["restored_exact"] for r in rows.values()),
           "negative_exact":all(x[k]["changed_components"]==0 for x in rows[PROMPTS[2]]["arms"].values() for k in ("ple","hidden","logits","weights")),
           "native_hash_checked":all(r["native_hash_calls"]==4 for r in rows.values()),
           "target_ple_change":target["arms"]["wsp"]["ple"]["relative_l2"]>=1e-5,
           "target_router_change":target["arms"]["wsp"]["logits"]["relative_l2"]>=1e-5}
    result.update(gates=gates,status="prefix_causal_supported" if all(gates.values()) else "not_supported")
    if not all(gates.values()):
        raise RuntimeError("native prefix causal gate failed")
    if args.directed:
        if directed_state["status"]!="compiled":
            result["directed_verdict"]="no_candidate"
            return
        a,b,c=(rows[p]["directed"] for p in PROMPTS)
        checks={"discovery_expert_enters_top8":not a["baseline_selected"] and a["edit_selected"],
                "discovery_margin_gain_ge_0_015625":a["gain"]>=0.015625,
                "discovery_beats_all_placebos":a["beats_all_placebos"],
                "paraphrase_positive_gain":b["gain"]>0,
                "paraphrase_beats_all_placebos":b["beats_all_placebos"],
                "negative_all_arms_exact":c["all_arms_exact"],
                "all_restored_exact":all(x["restored_exact"] for x in (a,b,c))}
        result["directed_gates"]=checks
        result["directed_verdict"]="directed_routing_supported" if all(checks.values()) else "not_supported"
        if all(checks.values()):
            result["directed_patch"]=[{"address":a,"tensor":edited[a]["tensor"],"row":edited[a]["row"],
                "replacement_bf16_as_float":x.float().tolist(),
                "source_sha256":edited[a]["source_sha256"]} for a,x in sorted(directed_state["edit"].items())]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch",type=Path,default=Path("qwen_ple_patch.json"))
    parser.add_argument("--addresses",type=Path,default=Path("qwen_ple_patch.addresses.json"))
    parser.add_argument("--out",type=Path,default=Path("qwen_ple_native_prefix.json"))
    parser.add_argument("--directed",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    result={"status":"incomplete","scope":"actual layer 0 and layer 1 through native router only; no full-model behavior or knowledge claim"}
    try:
        run(args,result)
    except Exception as e:
        result["error"]=repr(e)
        raise
    finally:
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print("NATIVE_PLE_SUMMARY",json.dumps({k:v for k,v in result.items() if k!="prompts"}),flush=True)

if __name__=="__main__":
    main()
