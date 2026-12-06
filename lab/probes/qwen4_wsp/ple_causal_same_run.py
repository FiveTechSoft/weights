"""Q1h: independently generated same-process native baseline and causal row diagnostic."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import requests
from safetensors.torch import load, save_file
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from engine.expert_slice import replay_slice, slice_sha256
from engine.ple_intervention import make_patch, causal_gates
from engine.ple_alias import audit_aliases, protection_partition, require_eligible
from lab.probes.qwen4_wsp.first_router import (
    CFG_SHA, INDEX_SHA, MODEL, REVISION, RUNTIME_REVISION, PREFIX, DTYPES,
    RangeReader, read_json, dump,
)
from lab.probes.qwen4_wsp.native_ple_rows import CaptureLookup, TABLE
from lab.probes.qwen4_wsp.ple_alias_audit import PLE_SHA, ROUTES_SHA, read_verified
from lab.probes.qwen4_wsp.second_router import load_layer, capture_router, CASES, ExpertSlices

SECOND_SHA = "d8cddbbd7068fca067cd404fa51ef7f62f5392428a7b29b25b0aa51e572856b5"
CAP = 2*1024**3


def same(a,b):
    return set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)


def difference(current, archived):
    result = {}
    if set(current)!=set(archived):
        raise ValueError("inconsistent diagnostic keys")
    for k,a in current.items():
        b = archived[k]
        if a.shape!=b.shape or a.dtype!=b.dtype:
            raise ValueError("historical tensor layout mismatch")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("nonfinite historical comparison")
        delta = a.double()-b.double()
        result[k] = dict(exact=torch.equal(a,b),elements=a.numel(),
                         changed=int((a!=b).sum()),max_abs=float(delta.abs().max()),
                         relative_l2=float(delta.norm()/b.double().norm().clamp_min(1e-30)))
    return result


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
    used = {row for label in CASES for ids in native_cases[label]["rows"] for row in ids}
    wrong_candidates = sorted({ids[head] for ids in native_cases["arithmetic-1"]["rows"]}&eligible-used)
    config = Qwen4MoeTextConfig(**cfg)
    if config.layer_types[:2]!=["linear_attention","linear_attention"] or config.ple_layer_ids!=[2]:
        raise ValueError("unsupported prefix")
    DTYPES["I64"] = (torch.int64,8)
    qrecords = {(v["tensor"],v["row"]):v for v in source["tensors"]}
    cache,overrides = {},{}
    with requests.Session() as session:
        reader = RangeReader(session,index)
        first_layer = load_layer(config,reader,0)
        layer = load_layer(config,reader,1)
        expert = ExpertSlices(config,reader)
        first_layer.mlp.experts = expert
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
        capture = CaptureLookup(torch.bfloat16,128,lookup)
        native.ngram_embedding = capture
        embeds = {}
        def fresh_prefix(label):
            case = native_cases[label]
            tokens = torch.tensor([case["tokens"]],dtype=torch.long)
            for t in case["tokens"]:
                if t not in embeds:
                    name = PREFIX+"embed_tokens.weight"
                    embeds[t] = reader.fetch(name,row=t)
                    rec = reader.records[-1]
                    prior = qrecords[name,t]
                    if any(rec[k]!=prior[k] for k in ("sha256","header_sha256","offset","bytes","dtype","shape")):
                        raise ValueError("Q1e embedding identity mismatch")
            state = torch.stack([embeds[t] for t in case["tokens"]]).unsqueeze(0)
            h,r0 = capture_router(first_layer,state.repeat(1,1,config.hc_count),tokens,stop=False)
            if not torch.isfinite(h).all() or reader.bytes+expert.bytes>CAP:
                raise ValueError("invalid native first layer output or payload")
            return h,r0
        prefix = {label:fresh_prefix(label) for label in CASES}
        for label in CASES:
            h,r0 = fresh_prefix(label)
            if not torch.equal(h,prefix[label][0]) or not same(r0,prefix[label][1]):
                raise ValueError("fresh first-layer repeat mismatch")
        old_slices = {(v["tensor"],v["expert"]):v for v in source["expert_slices"]}
        common = 0
        for rec in expert.records:
            prior = old_slices.get((rec["tensor"],rec["expert"]))
            if prior is not None:
                if any(rec[k]!=prior[k] for k in ("sha256","header_sha256","offset","bytes","shard_bytes")):
                    raise ValueError("Q1e common expert slice identity mismatch")
                common += 1
        def run(label, *, archived_input=False):
            case = native_cases[label]
            tokens = torch.tensor([case["tokens"]],dtype=torch.long)
            state = reference[label+".layer0_output"] if archived_input else prefix[label][0]
            _,result = capture_router(layer,state,tokens,stop=True)
            if not torch.equal(capture.ids,torch.tensor([case["rows"]],dtype=torch.long)):
                raise ValueError("native PLE address changed")
            return result
        base = {label:run(label) for label in CASES}
        historical = {}
        for label in CASES:
            old_r1 = {k:reference[f"{label}.router1.{k}"] for k in base[label]}
            old_r0 = {k:reference[f"{label}.router0.{k}"] for k in prefix[label][1]}
            historical[label] = dict(
                archived_input_replay=difference(run(label,archived_input=True),old_r1),
                fresh_first_layer=difference({"output":prefix[label][0]},{"output":reference[label+".layer0_output"]}),
                fresh_router0=difference(prefix[label][1],old_r0),
                fresh_router1=difference(base[label],old_r1))
        dump(out/"historical_drift.json",historical)
        dump(out/"runtime.json",dict(torch=str(torch.__version__),platform=platform.platform(),
             processor=platform.processor(),threads=torch.get_num_threads(),
             torch_config=torch.__config__.show(),
             cpu_model=next((v.split(":",1)[1].strip() for v in Path("/proc/cpuinfo").read_text().splitlines()
                             if v.startswith("model name")),None) if Path("/proc/cpuinfo").is_file() else None))
        parity = {label:same(run(label),base[label]) for label in CASES}
        if not all(parity.values()):
            report = dict(verdict="INVALID_SAME_RUN_BASELINE",baseline_exact=parity,
                          historical_reference_required=False,weights_modified=False,behavior_certified=False)
            dump(out/"summary.json",report)
            print(json.dumps(report,indent=2),flush=True)
            return 1
        w = original(row)
        norm = float(w.double().norm())
        if norm<=0:
            raise ValueError("zero target row norm")
        wrong = next((v for v in wrong_candidates if float(original(v).double().norm())>=.9*norm),None)
        if wrong is None:
            raise ValueError("no preregistered wrong address control")
        require_eligible(aliases,target_cases,protected,[row,wrong])
        baseline_logits = base["arithmetic-0"]["logits"][-1].double()
        first,second = baseline_logits.topk(2).indices.tolist()
        def margin(result):
            l = result["logits"][-1].double()
            return float(l[second]-l[first])
        initial = margin(base["arithmetic-0"])
        restores = []
        def arm(row_id,direction,dose,labels):
            src = original(row_id)
            patch,rep = make_patch(src,direction,dose)
            if slice_sha256(src)!=addresses[str(row_id)]["source"]["sha256"]:
                raise ValueError("source bytes mismatch")
            overrides[row_id] = replay_slice(src.reshape(1,-1),patch,rep).reshape(-1)
            try:
                result = {label:run(label) for label in labels}
            finally:
                restored = replay_slice(overrides.pop(row_id).reshape(1,-1),patch,rep,reverse=True)
                if not torch.equal(restored.reshape(-1),src):
                    raise ValueError("restore bytes mismatch")
            restores.append(all(same(run(label),base[label]) for label in labels))
            return result,patch,rep
        gen = torch.Generator().manual_seed(20261206)
        directions,_ = torch.linalg.qr(torch.randn(128,8,dtype=torch.float64,generator=gen))
        slopes = []
        calibration = []
        for d in directions.T:
            plus,_,p = arm(row,d,.01*norm,("arithmetic-0",))
            minus,_,m = arm(row,-d,.01*norm,("arithmetic-0",))
            a,z = margin(plus["arithmetic-0"]),margin(minus["arithmetic-0"])
            slopes.append((a-z)/(.02*norm))
            calibration.append(dict(plus=a,minus=z,plus_norm=p["actual_norm"],minus_norm=m["actual_norm"]))
        dump(out/"calibration.json",calibration)
        direction = directions @ torch.tensor(slopes,dtype=torch.float64)
        if float(direction.norm())==0:
            report = dict(verdict="NOT_SUPPORTED",reason="zero_calibrated_direction",
                          baseline_exact=parity,restore_exact=all(restores),weights_modified=False,
                          behavior_certified=False)
            dump(out/"summary.json",report)
            print(json.dumps(report,indent=2),flush=True)
            return 1
        random = torch.randn(128,dtype=torch.float64,generator=torch.Generator().manual_seed(20261207))
        reports,arms = {},{}
        for label,row_id,d in (("positive",row,direction),("negative",row,-direction),
                               ("random",row,random),("wrong_address",wrong,direction)):
            result,patch,rep = arm(row_id,d,.04*norm,CASES)
            path = out/(label+".safetensors")
            save_file(patch,str(path))
            reports[label] = dict(row=row_id,source=addresses[str(row_id)]["source"],
                                  patch_file=path.name,patch_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  margin=margin(result["arithmetic-0"]),
                                  gain=margin(result["arithmetic-0"])-initial,
                                  controls_exact={k:same(result[k],base[k]) for k in CASES[1:]},**rep)
            arms[label] = result
        gates = causal_gates(reports["positive"]["gain"],reports["negative"]["gain"],reports["random"]["gain"],
                            all(same(arms["wrong_address"][k],base[k]) for k in CASES),
                            all(all(rep["controls_exact"].values()) for rep in reports.values()),
                            all(restores) and len(restores)==20,
                            [rep["actual_norm"] for rep in reports.values()])
        gates.update(baseline_exact=all(parity.values()),guard=True,native_replay=True,
                     bounded_payload=reader.bytes+expert.bytes<=CAP,
                     first_layer_repeat_exact=True,compact_native_exact=len(expert.parity)==6 and all(expert.parity))
        dump(out/"source.json",dict(model=MODEL,revision=REVISION,config_sha256=CFG_SHA,index_sha256=INDEX_SHA,
                                    runtime_revision=RUNTIME_REVISION,tensors=reader.records,expert_slices=expert.records,
                                    prior_zip_sha256={"ple":PLE_SHA,"routes":ROUTES_SHA,"second":SECOND_SHA}))
        activation_tensors = {}
        for label in CASES:
            activation_tensors[f"{label}.layer0_output"] = prefix[label][0].contiguous()
            for k,v in base[label].items():
                activation_tensors[f"{label}.base.{k}"] = v.contiguous()
            for name,result in arms.items():
                for k,v in result[label].items():
                    activation_tensors[f"{label}.{name}.{k}"] = v.contiguous()
        save_file(activation_tensors,str(out/"activations.safetensors"))
        report = dict(verdict="LOCAL_ROUTER_CAUSAL_SAME_RUN" if all(gates.values()) else "NOT_SUPPORTED",
                      target_row=row,target_position=pos,target_head=head,wrong_address=wrong,
                      baseline_top=first,baseline_second=second,baseline_margin=initial,
                      tensor_payload_bytes=reader.bytes+expert.bytes,arms=reports,gates=gates,
                      historical_reference_required=False,historical_q1g_verdict="INVALID_REFERENCE",
                      historical_drift_file="historical_drift.json",common_expert_slices=common,
                      new_expert_slices=len(expert.records)-common,real_first_layer_experts=len(expert.cache),
                      protected_address_cases=60,executed_protection_cases=2,
                      calibration_cases=1,heldout_behavior_cases=0,
                      checkpoint_modified=False,behavior_certified=False,full_model_executed=False)
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if all(gates.values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
