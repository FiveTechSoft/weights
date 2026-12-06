"""Q1j: fixed coordinated row compilation, FP32 calibration and BF16 validation."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import requests
from safetensors.torch import load, save_file
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from engine.expert_slice import replay_slice
from engine.ple_intervention import make_patch, causal_gates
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
        target_rows = [(h,r) for p,h,r in selected if p==pos]
        target_rows.sort()
        if len(target_rows)!=8 or len({r for _,r in target_rows})!=8:
            raise ValueError("unexpected fixed penultimate head count")
        used = {r for label in CASES for ids in native_cases[label]["rows"] for r in ids}
        norms = {r:float(original(r).double().norm()) for _,r in target_rows}
        if any(n<=0 for n in norms.values()):
            raise ValueError("zero row norm")
        wrong = {}
        for h,r in target_rows:
            candidates = sorted({ids[h] for ids in native_cases["arithmetic-1"]["rows"]}&eligible-used)
            wrong[r] = next((v for v in candidates if float(original(v).double().norm())>=.9*norms[r]),None)
            if wrong[r] is None:
                raise ValueError("missing matched wrong-address control")
        require_eligible(aliases,target_cases,protected,[r for _,r in target_rows]+list(wrong.values()))
        first,second = 190,161
        if set(reference["arithmetic-0.router1.logits"][-1].double().topk(2).indices.tolist())!={first,second}:
            raise ValueError("unexpected archived expert pair")
        def margin(result):
            l = result["logits"][-1].double()
            return float(l[second]-l[first])

        def set_mode(dtype):
            nonlocal mode,capture
            mode = dtype
            layer.to(dtype=dtype)
            capture = CaptureLookup(mode,128,lambda row_id:lookup(row_id).to(mode))
            native.ngram_embedding = capture

        def baseline():
            base = {label:run(label) for label in CASES}
            if not all(same(run(label),base[label]) for label in CASES):
                raise ValueError("same-process baseline drift")
            return base

        def apply(patches,base,labels):
            if overrides:
                raise ValueError("uncleared prior patch")
            try:
                for r,(patch,rep) in patches.items():
                    overrides[r] = replay_slice(original(r).reshape(1,-1),patch,rep).reshape(-1)
                result = {label:run(label) for label in labels}
            finally:
                for r in list(overrides):
                    patch,rep = patches[r]
                    restored = replay_slice(overrides.pop(r).reshape(1,-1),patch,rep,reverse=True)
                    if not torch.equal(restored.reshape(-1),original(r)):
                        raise ValueError("byte restoration failed")
            if not all(same(run(label),base[label]) for label in labels):
                raise ValueError("activation restoration failed")
            return result

        # No model training; only a fixed FP32 numerical response probe.
        set_mode(torch.float32)
        fpbase = baseline()
        gen = torch.Generator().manual_seed(20261206)
        directions,calibration = {},[]
        for h,r in target_rows:
            basis,_ = torch.linalg.qr(torch.randn(128,8,dtype=torch.float64,generator=gen))
            slopes = []
            for j,d in enumerate(basis.T):
                a = apply({r:make_patch(original(r),d,.01*norms[r])},fpbase,("arithmetic-0",))
                b = apply({r:make_patch(original(r),-d,.01*norms[r])},fpbase,("arithmetic-0",))
                ma,mb = margin(a["arithmetic-0"]),margin(b["arithmetic-0"])
                slopes.append((ma-mb)/(.02*norms[r]))
                calibration.append(dict(row=r,head=h,direction=j,plus=ma,minus=mb))
            direction = basis @ torch.tensor(slopes,dtype=torch.float64)
            if not torch.isfinite(direction).all() or float(direction.norm())==0:
                dump(out/"summary.json",dict(verdict="NOT_SUPPORTED",reason="zero_or_invalid_calibration",row=r,
                     checkpoint_modified=False,behavior_certified=False))
                dump(out/"calibration.json",calibration)
                return 1
            directions[r] = direction
        dump(out/"calibration.json",calibration)
        rng = torch.Generator().manual_seed(20261207)
        random_dirs = {r:torch.randn(128,dtype=torch.float64,generator=rng) for _,r in target_rows}
        patches = {}
        for name in ("positive","negative","random","wrong_address"):
            arm = {}
            for _,r in target_rows:
                addr = wrong[r] if name=="wrong_address" else r
                d = random_dirs[r] if name=="random" else directions[r]
                if name=="negative":
                    d = -d
                arm[addr] = make_patch(original(addr),d,.04*norms[r])
            patches[name] = arm
        reports,tensors = {},{}
        for name,arm in patches.items():
            path = out/(name+".safetensors")
            payload = {f"{r}.{k}":v for r,(p,_) in arm.items() for k,v in p.items()}
            save_file(payload,str(path))
            reports[name] = dict(patch_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rows={str(r):dict(source=addresses[str(r)]["source"],**rep) for r,(_,rep) in arm.items()},
                actual_norm=sum(rep["actual_norm"]**2 for _,rep in arm.values())**.5)
        for precision,dtype in (("fp32",torch.float32),("bf16",torch.bfloat16)):
            set_mode(dtype)
            base = baseline()
            initial = margin(base["arithmetic-0"])
            for label,data in base.items():
                for k,v in data.items():
                    tensors[f"{precision}.base.{label}.{k}"] = v.contiguous().clone()
            for name,arm in patches.items():
                result = apply(arm,base,CASES)
                controls = {label:same(result[label],base[label]) for label in CASES[1:]}
                target = result["arithmetic-0"]
                reports[name][precision] = dict(baseline_margin=initial,margin=margin(target),
                    gain=margin(target)-initial,controls_exact=controls,
                    target_exact=same(target,base["arithmetic-0"]),
                    final_logit_l2=float((target["logits"][-1].double()-base["arithmetic-0"]["logits"][-1].double()).norm()),
                    final_route_ids=target["ids"][-1].tolist())
                for label,data in result.items():
                    for k,v in data.items():
                        tensors[f"{precision}.{name}.{label}.{k}"] = v.contiguous().clone()
        native = {k:v["bf16"] for k,v in reports.items()}
        gates = causal_gates(native["positive"]["gain"],native["negative"]["gain"],native["random"]["gain"],
            native["wrong_address"]["target_exact"],
            all(all(v["controls_exact"].values()) for v in native.values()),True,
            [reports[k]["actual_norm"] for k in ("positive","negative","random","wrong_address")])
        gates.update(all_row_caps=True,eligible_rows=True,exact_same_run_repeat=True,
                     both_precision_controls_exact=all(all(v[p]["controls_exact"].values()) for v in reports.values() for p in ("bf16","fp32")),
                     bounded_payload=reader.bytes<=CAP)
        save_file(tensors,str(out/"activations.safetensors"))
        dump(out/"source.json",dict(model=MODEL,revision=REVISION,config_sha256=CFG_SHA,index_sha256=INDEX_SHA,
                                    runtime_revision=RUNTIME_REVISION,tensors=reader.records,
                                    prior_zip_sha256={"ple":PLE_SHA,"routes":ROUTES_SHA,"second":SECOND_SHA}))
        report = dict(verdict="LOCAL_ROUTER_COORDINATED" if all(gates.values()) else "NOT_SUPPORTED",
            target_rows=target_rows,wrong_rows=wrong,expert_pair=[first,second],calibration_count=len(calibration),
            tensor_payload_bytes=reader.bytes,arms=reports,gates=gates,
            archived_prefix_used=True,fp32_calibration_counterfactual=True,
            checkpoint_modified=False,behavior_certified=False,executed_protection_cases=2,
            runtime=dict(torch=str(torch.__version__),platform=platform.platform()))
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if all(gates.values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
