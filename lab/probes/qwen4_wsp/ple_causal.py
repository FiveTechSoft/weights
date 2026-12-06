"""Q1g: fixed single-row causal router diagnostic, not behavioral editing."""
import argparse
import hashlib
import json
from pathlib import Path

import requests
from safetensors.torch import load, save_file
import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from engine.expert_slice import create_slice_patch, replay_slice, slice_sha256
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
EPS = 1/64


def same(a,b):
    return set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)


def make_patch(source,direction,dose):
    d = direction.double()
    if not torch.isfinite(d).all() or float(d.norm())==0:
        raise ValueError("invalid intervention direction")
    delta = d/d.norm()*dose
    patch,report = create_slice_patch(source.reshape(1,-1),torch.ones(1,1,dtype=torch.float64),
                                     delta.reshape(1,-1),relative_cap=.05)
    if report["changed_elements"]==0:
        raise ValueError("rounded intervention is empty")
    return patch,report


def causal_gates(positive,negative,random,wrong_exact,controls_exact,restore_exact,norms):
    return dict(signed_positive=positive>=EPS,signed_negative=negative<=-EPS,
                beats_random=positive-abs(random)>=EPS,wrong_address_exact=wrong_exact,
                executed_controls_exact=controls_exact,restore_exact=restore_exact,
                matched_actual_norm=norms[0]>0 and all(abs(n/norms[0]-1)<=.1 for n in norms[1:]))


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
        capture = CaptureLookup(torch.bfloat16,128,lookup)
        native.ngram_embedding = capture
        def run(label):
            case = native_cases[label]
            tokens = torch.tensor([case["tokens"]],dtype=torch.long)
            state = reference[label+".layer0_output"]
            _,result = capture_router(layer,state,tokens,stop=True)
            if not torch.equal(capture.ids,torch.tensor([case["rows"]],dtype=torch.long)):
                raise ValueError("native PLE address changed")
            return result
        base = {label:run(label) for label in CASES}
        parity = {label:same(base[label],{k:reference[f"{label}.router1.{k}"] for k in base[label]})
                  for label in CASES}
        if not all(parity.values()):
            report = dict(verdict="INVALID_REFERENCE",baseline_exact=parity,weights_modified=False,
                          behavior_certified=False)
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
                     bounded_payload=reader.bytes<=CAP)
        dump(out/"source.json",dict(model=MODEL,revision=REVISION,config_sha256=CFG_SHA,index_sha256=INDEX_SHA,
                                    runtime_revision=RUNTIME_REVISION,tensors=reader.records,
                                    prior_zip_sha256={"ple":PLE_SHA,"routes":ROUTES_SHA,"second":SECOND_SHA}))
        report = dict(verdict="LOCAL_ROUTER_CAUSAL" if all(gates.values()) else "NOT_SUPPORTED",
                      target_row=row,target_position=pos,target_head=head,wrong_address=wrong,
                      baseline_top=first,baseline_second=second,baseline_margin=initial,
                      tensor_payload_bytes=reader.bytes,arms=reports,gates=gates,
                      protected_address_cases=60,executed_protection_cases=2,
                      calibration_cases=1,heldout_behavior_cases=0,
                      checkpoint_modified=False,behavior_certified=False,full_model_executed=False)
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0 if all(gates.values()) else 1


if __name__=="__main__":
    raise SystemExit(main())
