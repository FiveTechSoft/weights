"""Q1i: trace the same BF16 row perturbations through BF16 and FP32 native compute."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import requests
from safetensors.torch import load
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from engine.expert_slice import replay_slice
from engine.ple_intervention import make_patch
from engine.ple_alias import audit_aliases, protection_partition, require_eligible
from lab.probes.qwen4_wsp.first_router import (
    CFG_SHA, INDEX_SHA, MODEL, REVISION, RUNTIME_REVISION, DTYPES,
    RangeReader, read_json, dump,
)
from lab.probes.qwen4_wsp.native_ple_rows import CaptureLookup, TABLE
from lab.probes.qwen4_wsp.ple_alias_audit import PLE_SHA, ROUTES_SHA, read_verified
from lab.probes.qwen4_wsp.second_router import load_layer, capture_router, CASES

SECOND_SHA = "d8cddbbd7068fca067cd404fa51ef7f62f5392428a7b29b25b0aa51e572856b5"
CAP = 384*1024**2


def same(a,b):
    return set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ple",type=Path,required=True)
    parser.add_argument("--routes",type=Path,required=True)
    parser.add_argument("--second",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    cfg = read_json("config.json",CFG_SHA,out)["text_config"]
    index = read_json("model.safetensors.index.json",INDEX_SHA,out)["weight_map"]
    with (read_verified(args.ple,PLE_SHA) as p,
          read_verified(args.routes,ROUTES_SHA) as r,
          read_verified(args.second,SECOND_SHA) as s):
        for z in (p,r,s):
            for filename,digest in (("config.json",CFG_SHA),("model.safetensors.index.json",INDEX_SHA)):
                if hashlib.sha256(z.read(filename)).hexdigest()!=digest:
                    raise ValueError("source metadata mismatch")
        ps,rs,ss = [json.loads(z.read("summary.json")) for z in (p,r,s)]
        if (ps["verdict"]!="PLE_ROWS_VERIFIED" or rs["verdict"]!="INVALID_REFERENCE"
                or ss["verdict"]!="SECOND_ROUTER_CAPTURED" or not all(ps["gates"].values())
                or not all(ss["gates"].values())
                or any(z["revision"]!=REVISION or z["runtime_revision"]!=RUNTIME_REVISION for z in (ps,rs,ss))):
            raise ValueError("unexpected upstream evidence")
        source = json.loads(s.read("source.json"))
        if source["config_sha256"]!=CFG_SHA or source["index_sha256"]!=INDEX_SHA:
            raise ValueError("Q1e source metadata mismatch")
        reference = load(s.read("activations.safetensors"))
        native_cases = {c["id"]:c for c in json.loads(p.read("cases.json"))}
        addresses = json.loads(p.read("addresses.json"))
        qcases = {c["id"]:c for c in json.loads(s.read("routes.json"))}
        expanded = [dict(id=c["prompt_id"]+":"+c["variant"],tokens=c["tokens"])
                    for c in json.loads(r.read("routes.json"))]
    for label in CASES:
        if native_cases[label]["tokens"]!=qcases[label]["tokens"]:
            raise ValueError("archived prefix token mismatch")
    b = ps["checkpoint_hash_buffers"]
    opts = dict(vocab_size=cfg["vocab_size"],eos=cfg["eos_token_id"],
                multipliers=b["layer_multipliers"],head_sizes=b["ngram_heads_vocab_sizes"],
                head_offsets=b["ngram_heads_offsets"])
    audit_aliases(list(native_cases.values()),**opts)
    aliases = audit_aliases(expanded,**opts)
    names = {c["id"] for c in expanded}
    target_cases = {n for n in names if n.startswith(tuple(f"arithmetic-{i}:" for i in range(4)))}
    protected = names-target_cases
    if len(expanded)!=72 or len(target_cases)!=12 or len(protected)!=60:
        raise ValueError("cohort size mismatch")
    expanded_tokens = {c["id"]:c["tokens"] for c in expanded}
    for label in (*CASES,"arithmetic-1"):
        if native_cases[label]["tokens"]!=expanded_tokens[label+":answer"]:
            raise ValueError("expanded cohort token mismatch")
    part = protection_partition(aliases,target_cases,protected)
    if len(part["eligible"])!=392 or len(part["shared"])!=360:
        raise ValueError("Q1f guard mismatch")
    eligible = set(part["eligible"])
    selected = [(pos,head,row) for pos,ids in enumerate(native_cases["arithmetic-0"]["rows"])
                for head,row in enumerate(ids) if row in eligible]
    pos = max(x[0] for x in selected)
    _,head,row = min(x for x in selected if x[0]==pos)
    config = Qwen4MoeTextConfig(**cfg)
    if config.layer_types[:2]!=["linear_attention","linear_attention"] or config.ple_layer_ids!=[2]:
        raise ValueError("unsupported prefix")
    DTYPES["I64"] = (torch.int64,8)
    qrecords = {(v["tensor"],v["row"]):v for v in source["tensors"]}
    cache,overrides = {},{}
    with requests.Session() as session:
        reader = RangeReader(session,index)
        layer = load_layer(config,reader,1)
        for rec in reader.records:
            prior = qrecords[rec["tensor"],rec["row"]]
            if any(rec[k]!=prior[k] for k in ("sha256","header_sha256","offset","bytes","dtype","shape")):
                raise ValueError("Q1e nonexpert identity mismatch")
        native = layer.ple.ple_embedding
        if any(getattr(native,k).tolist()!=v for k,v in b.items()):
            raise ValueError("hash buffer mismatch")
        def original(row_id):
            if row_id not in cache:
                record = addresses[str(row_id)]
                prior = record["source"]
                name = TABLE+f".shard_{record['logical_shard']}.weight"
                if prior["tensor"]!=name or prior["row"]!=record["local_row"]:
                    raise ValueError("physical row binding mismatch")
                w = reader.fetch(name,row=record["local_row"])
                rec = reader.records[-1]
                if w.shape!=(128,) or w.dtype!=torch.bfloat16 or any(
                        rec[k]!=prior[k] for k in ("sha256","header_sha256","offset","bytes","dtype","shape")):
                    raise ValueError("Q1d row binding mismatch")
                cache[row_id] = w
            return cache[row_id]
        def lookup(row_id):
            return overrides[row_id] if row_id in overrides else original(row_id)
        mode = torch.bfloat16
        capture = CaptureLookup(mode,128,lambda row_id:lookup(row_id).to(mode))
        native.ngram_embedding = capture
        def run(label):
            case = native_cases[label]
            tokens = torch.tensor([case["tokens"]],dtype=torch.long)
            state = reference[label+".layer0_output"].to(mode)
            outputs = []
            def collect(_module,_args,value):
                outputs.append(value.detach().clone())
            handle = layer.ple.register_forward_hook(collect)
            try:
                _,result = capture_router(layer,state,tokens,stop=True)
            finally:
                handle.remove()
            if len(outputs)!=1 or not torch.isfinite(outputs[0]).all():
                raise ValueError("invalid native PLE capture")
            result["ple"] = outputs[0].reshape(len(case["tokens"]),-1)
            if not torch.equal(capture.ids,torch.tensor([case["rows"]],dtype=torch.long)):
                raise ValueError("native PLE address changed")
            return result
        if (pos,head,row)!=(12,8,86401543) or len(aliases[row])!=1:
            raise ValueError("frozen Q1h target changed")
        require_eligible(aliases,target_cases,protected,[row])
        w = original(row)
        norm = float(w.double().norm())
        if norm<=0:
            raise ValueError("zero source row")
        gen = torch.Generator().manual_seed(20261206)
        directions,_ = torch.linalg.qr(torch.randn(128,8,dtype=torch.float64,generator=gen))
        patches = []
        for i,d in enumerate(directions.T):
            for sign in (1,-1):
                patch,report = make_patch(w,sign*d,.01*norm)
                patches.append((i,sign,patch,report))
        original_pair = reference["arithmetic-0.router1.logits"][-1].double().topk(2).indices.tolist()
        if set(original_pair)!={161,190}:
            raise ValueError("unexpected historical expert pair")
        first,second = original_pair
        def margin(result):
            l = result["logits"][-1].double()
            return float(l[second]-l[first])
        def measure(result,base):
            stats = {}
            for k in ("ple","hidden","logits","ids","weights"):
                a,b = result[k],base[k]
                delta = (a.double()-b.double()).reshape(a.shape[0],-1)
                stats[k] = dict(changed=int((a!=b).sum()),
                                edited_token_l2=float(delta[pos].norm()),
                                final_token_l2=float(delta[-1].norm()),
                                per_token_l2=delta.norm(dim=1).tolist(),
                                max_abs=float(delta.abs().max()))
            return dict(margin_gain=margin(result)-margin(base),stages=stats)
        results = {}
        for name,dtype in (("bf16",torch.bfloat16),("fp32",torch.float32)):
            mode = dtype
            if dtype==torch.float32:
                layer.float()
                capture = CaptureLookup(mode,128,lambda row_id:lookup(row_id).to(mode))
                native.ngram_embedding = capture
            base = {label:run(label) for label in CASES}
            repeat = {label:same(run(label),base[label]) for label in CASES}
            if not all(repeat.values()):
                raise ValueError("same-process baseline drift")
            historical = {}
            for label in CASES:
                historical[label] = {k:dict(exact=torch.equal(base[label][k],reference[f"{label}.router1.{k}"].to(base[label][k].dtype)),
                                             relative_l2=float((base[label][k].double()-reference[f"{label}.router1.{k}"].double()).norm()
                                             /reference[f"{label}.router1.{k}"].double().norm().clamp_min(1e-30)))
                                     for k in ("hidden","logits","ids","weights")}
            trials = []
            for i,sign,patch,rep in patches:
                overrides[row] = replay_slice(w.reshape(1,-1),patch,rep).reshape(-1)
                try:
                    current = {label:run(label) for label in CASES}
                    measurement = measure(current["arithmetic-0"],base["arithmetic-0"])
                    controls = all(same(current[k],base[k]) for k in CASES[1:])
                finally:
                    restored = replay_slice(overrides.pop(row).reshape(1,-1),patch,rep,reverse=True)
                    if not torch.equal(restored.reshape(-1),w):
                        raise ValueError("row restoration failed")
                exact = all(same(run(k),base[k]) for k in CASES)
                if not exact or not controls:
                    raise ValueError("same-process preservation failed")
                trials.append(dict(direction=i,sign=sign,actual_delta_norm=rep["actual_norm"],
                                   candidate_sha256=rep["candidate_sha256"],restore_exact=exact,
                                   executed_controls_exact=controls,**measurement))
            results[name] = dict(baseline_margin=margin(base["arithmetic-0"]),baseline_repeat=repeat,
                                 historical=historical,trials=trials)
            print("Q4_PRECISION",name,len(trials),flush=True)
        for a,b in zip(results["bf16"]["trials"],results["fp32"]["trials"]):
            if a["candidate_sha256"]!=b["candidate_sha256"]:
                raise ValueError("precision arms used different stored rows")
        aggregates = {}
        for name,result in results.items():
            t = result["trials"]
            aggregates[name] = dict(nonzero_margin=sum(x["margin_gain"]!=0 for x in t),
                nonzero_ple=sum(x["stages"]["ple"]["changed"]>0 for x in t),
                nonzero_final_hidden=sum(x["stages"]["hidden"]["final_token_l2"]>0 for x in t),
                nonzero_final_logits=sum(x["stages"]["logits"]["final_token_l2"]>0 for x in t),
                max_abs_margin_gain=max(abs(x["margin_gain"]) for x in t))
        dump(out/"trials.json",results)
        dump(out/"source.json",dict(model=MODEL,revision=REVISION,config_sha256=CFG_SHA,index_sha256=INDEX_SHA,
                                    runtime_revision=RUNTIME_REVISION,tensors=reader.records,
                                    prior_zip_sha256={"ple":PLE_SHA,"routes":ROUTES_SHA,"second":SECOND_SHA}))
        report = dict(verdict="PRECISION_DIAGNOSTIC_COMPLETE",aggregates=aggregates,
                      target_row=row,target_position=pos,target_head=head,
                      expert_pair=original_pair,stored_delta_count=len(patches),tensor_payload_bytes=reader.bytes,
                      runtime=dict(torch=str(torch.__version__),platform=platform.platform(),
                                   torch_config=torch.__config__.show()),
                      gates=dict(identical_stored_patches=True,exact_same_run_repeat=True,
                                 exact_restore=True,executed_controls_exact=True,all_trials=len(patches)==16,
                                 bounded_payload=reader.bytes<=CAP),
                      archived_prefix_used=True,fp32_counterfactual_not_native=True,
                      checkpoint_modified=False,behavior_certified=False)
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if all(report["gates"].values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
