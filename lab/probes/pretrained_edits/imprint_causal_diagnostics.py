"""Online-only D1 diagnostic. No weight edits, no behavioral certification.

Run after reviewing V2-Frozen, on the separately fixed development cohort.
See IMPRINT_CAUSAL_DIAGNOSTICS_PLAN.md.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from engine.imprint_alignment import fit_alignment, paired_layers
from engine.imprint_subspace import image_basis
from engine.repair_patch import model_id
from lab.probes.pretrained_edits import imprint_real_pilot as p


def development_targets(rows, pd, pr, sel, n=20):
    exclude = {i for group in sel.values() for i in group}
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        if (i not in exclude and r["relation"] in p.V2_TARGET_REL
                and pd[i]==r["labels"][0] and pr[i]!=r["labels"][1]):
            groups[r["relation"]].append(i)
    order = sorted(groups,key=lambda r:(p.digest(r),r))
    selected = []
    level = 0
    while len(selected)<n:
        added = False
        for relation in order:
            if level<len(groups[relation]):
                selected.append(groups[relation][level])
                added = True
                if len(selected)==n:
                    return selected
        if not added:
            raise ValueError("insufficient fixed development cases")
        level += 1
    return selected


def true_token_metrics(logits,label):
    """Strict-greater rank, actual greedy token and signed top-competitor margin."""
    x = logits.float()
    if x.ndim!=1 or not 0<=label<len(x) or len(x)<2 or not torch.isfinite(x).all():
        raise ValueError("invalid logit row")
    truth = x[label]
    top = int(x.argmax())
    other = x.clone()
    other[label] = -torch.inf
    return dict(prediction=top,correct=top==label,rank=int((x>truth).sum())+1,
                margin=float(truth-other.max()))


def measure(model, ids, plan, selected, labels, *, positions=None, targets=None,
            basis=None):
    seen = {}
    label_map = dict(zip(selected,labels))

    def observe(ix,logits):
        for j,i in enumerate(ix):
            if i in label_map:
                if i in seen:
                    raise RuntimeError("repeated evaluation row")
                seen[i] = true_token_metrics(logits[j],label_map[i])

    p.score(model,ids,16,batch_plan=plan,target_rows=selected,positions=positions,
            targets=targets,preserve_basis=basis,logit_observer=observe)
    if set(seen)!=set(selected):
        raise RuntimeError("missing evaluation rows")
    values = [seen[i] for i in selected]
    return dict(hits=sum(v["correct"] for v in values),total=len(values),
                median_rank=float(np.median([v["rank"] for v in values])),
                median_margin=float(np.median([v["margin"] for v in values])),
                rows=values)


def paired_metrics(base, arm, eligible):
    if len(base["rows"]) != len(arm["rows"]) or len(base["rows"]) != len(eligible):
        raise ValueError("paired row count mismatch")
    pairs = [(a,b) for a,b,keep in zip(base["rows"],arm["rows"],eligible) if keep]
    if not pairs:
        raise ValueError("no eligible pairs")
    return dict(total=len(pairs),hits=sum(b["correct"] for a,b in pairs),
                gained=sum(not a["correct"] and b["correct"] for a,b in pairs),
                lost=sum(a["correct"] and not b["correct"] for a,b in pairs),
                median_margin_delta=float(np.median([b["margin"]-a["margin"] for a,b in pairs])),
                margin_delta=[b["margin"]-a["margin"] if keep else None
                              for a,b,keep in zip(base["rows"],arm["rows"],eligible)])


def run(args):
    from huggingface_hub import hf_hub_download,snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    dtype = torch.float32 if args.dtype=="float32" else torch.bfloat16
    start = time.monotonic()
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    report = dict(status="INCONCLUSIVE",behavior_certified=False,weights_edited=False,
                  development_only=True,arms={},geometry={},torch=str(torch.__version__),
                  numpy=np.__version__,transformers=transformers.__version__,
                  threads=torch.get_num_threads(),devices=[args.donor_device,args.recipient_device],
                  dtype=args.dtype,cuda_version=torch.version.cuda,
                  deterministic=torch.are_deterministic_algorithms_enabled(),
                  matmul_precision=torch.get_float32_matmul_precision(),
                  cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"])

    def checkpoint(phase):
        report["phase"] = phase
        report["seconds"] = time.monotonic()-start
        p.write(out/"report.json",report)
        print("D1_PHASE",phase,flush=True)

    def download(spec):
        return Path(snapshot_download(spec[0],revision=spec[1],
                    allow_patterns=["*.safetensors","*.json","*.txt"]))

    def load(path,device):
        return AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,
                    dtype=dtype,attn_implementation="eager",
                    trust_remote_code=False).eval().to(device)

    checkpoint("download")
    try:
        data = Path(hf_hub_download(p.DATA[0],"counterfact.json",repo_type="dataset",revision=p.DATA[1]))
        if hashlib.sha256(data.read_bytes()).hexdigest()!=p.DATA_HASH:
            raise ValueError("dataset hash mismatch")
        dp,rp = download(p.DONOR),download(p.RECIPIENT)
        hashes = dict(donor_sha256=model_id(dp),recipient_sha256=model_id(rp))
        report.update(hashes,dataset_sha256=p.DATA_HASH,screen_sha256=p.FROZEN_ZIP_SHA)
        toks = [AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,
                    trust_remote_code=False) for path in (dp,rp)]
        rows = p.prepare(json.loads(data.read_text(encoding="utf-8")),toks,max_rows=None)
        pd,pr,sel,_ = p.frozen_selection(args.frozen_screen,rows,hashes,16)
        selected = development_targets(rows,pd,pr,sel)
        report["case_ids"] = [rows[i]["case_id"] for i in selected]
        report["relations"] = [rows[i]["relation"] for i in selected]
        d_ids = [r["inputs"][0][0] for r in rows]
        r_ids = [r["inputs"][1][0] for r in rows]
        d_plan = p.original_batches(d_ids,16,selected)
        r_plan = p.original_batches(r_ids,16,selected)
        labels = [rows[i]["labels"][1] for i in selected]
        p.write(out/"evaluation.json",dict(selected=selected,rows=[rows[i] for i in selected],
                anchors=[rows[i] for i in sel["anchors"]],
                holdout=[rows[i] for i in sel["alignment_holdout"]],
                donor_batches=d_plan,recipient_batches=r_plan))
        checkpoint("load")
        donor,recipient = load(dp,args.donor_device),load(rp,args.recipient_device)
        if donor.config.model_type!="llama" or recipient.config.model_type!="qwen2":
            raise ValueError("unexpected architecture")
        original = p.state_hash(recipient)
        report["device_names"] = [torch.cuda.get_device_name(torch.device(dev)) if torch.device(dev).type=="cuda"
                                  else "cpu" for dev in (args.donor_device,args.recipient_device)]
        dtop = p.score(donor,d_ids,16,batch_plan=d_plan)
        base = measure(recipient,r_ids,r_plan,selected,labels)
        dtop_repeat = p.score(donor,d_ids,16,batch_plan=d_plan)
        base_repeat = measure(recipient,r_ids,r_plan,selected,labels)
        eligible = [dtop[i]==rows[i]["labels"][0] and not v["correct"]
                    for i,v in zip(selected,base["rows"])]
        report["arms"]["base"] = base
        report["donor_target_predictions"] = [dtop[i] for i in selected]
        report["baseline_repeat"] = base_repeat
        report["donor_repeat_predictions"] = [dtop_repeat[i] for i in selected]
        report["eligible_mask"] = eligible
        report["eligible_count"] = sum(eligible)
        report["historical_top1_changes"] = [
            dict(row=i,donor_old=pd[i],donor_new=dtop[i],recipient_old=pr[i],recipient_new=v["prediction"])
            for i,v in zip(selected,base["rows"]) if pd[i]!=dtop[i] or pr[i]!=v["prediction"]]
        checkpoint("eligibility")
        if dtop_repeat!=dtop or base_repeat!=base or p.state_hash(recipient)!=original:
            raise RuntimeError("same-session baseline not reproducible")
        if sum(eligible)<18:
            raise RuntimeError("fewer than 18 fixed cases eligible in current session")
        pairs = paired_layers(len(donor.model.layers),len(recipient.model.layers))
        dl,rl = sorted({d for d,_ in pairs}),[r for _,r in pairs]
        report["layer_pairs"] = pairs
        indices = sel["anchors"]+sel["alignment_holdout"]+selected
        perm = np.random.default_rng(p.SEED).permutation(300)
        for position in ("subject","last"):
            checkpoint("capture_"+position)
            def capture_rows(side):
                result = []
                for i in indices:
                    ids,pos = rows[i]["inputs"][side]
                    result.append((ids,pos if position=="subject" else len(ids)-1))
                return result
            ds,_ = p.capture_many(donor,capture_rows(0),dl,16)
            rs,_ = p.capture_many(recipient,capture_rows(1),rl,16)
            desired,bases,diag = {},{},{}
            for d,r in pairs:
                a = fit_alignment(ds[d][:300],rs[r][:300],rank=128)
                sh = fit_alignment(ds[d][:300],rs[r][:300][perm],rank=128)
                y = rs[r][300:350]
                desired[r] = a.map_full(ds[d][350:])
                bases[r] = image_basis(a.right)
                diag[str(r)] = dict(**a.diagnostics,
                    holdout_rmse=float(np.sqrt(np.mean((a.map_full(ds[d][300:350])-y)**2))),
                    shuffled_rmse=float(np.sqrt(np.mean((sh.map_full(ds[d][300:350])-y)**2))))
            report["geometry"][position] = diag
            positions = [r["inputs"][1][1] if position=="subject" else len(r["inputs"][1][0])-1
                         for r in rows]
            shuffled = {r:np.roll(v,1,axis=0) for r,v in desired.items()}
            for mode in ("full","projected"):
                for variant,t in (("aligned",desired),("shuffled",shuffled)):
                    arm = position+"_"+mode+"_"+variant
                    checkpoint(arm)
                    report["arms"][arm] = measure(recipient,r_ids,r_plan,selected,labels,
                        positions=positions,targets=t,basis=bases if mode=="projected" else None)
                    if p.state_hash(recipient)!=original:
                        raise RuntimeError("online intervention modified weights")
                    checkpoint(arm+"_complete")
        after = measure(recipient,r_ids,r_plan,selected,labels)
        report["arms"]["restored_base"] = after
        if after!=base or p.state_hash(recipient)!=original:
            raise RuntimeError("base changed after online interventions")
        report["source_unchanged"] = model_id(rp)==hashes["recipient_sha256"]
        if not report["source_unchanged"]:
            raise RuntimeError("source changed")
        report["paired_eligible"] = {name:paired_metrics(base,v,eligible) for name,v in report["arms"].items()}
        promising = []
        for position in ("subject","last"):
            for mode in ("full","projected"):
                name = position+"_"+mode
                a,b = (report["paired_eligible"][name+"_"+v] for v in ("aligned","shuffled"))
                if a["hits"]-b["hits"]>=4 and a["median_margin_delta"]>0:
                    promising.append(name)
        report.update(status="DIAGNOSTIC_COMPLETE",promising_arms=promising)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise
    checkpoint("complete")
    print("D1_RESULT",report["status"],{a:(v["hits"],v["median_rank"],v["median_margin"])
        for a,v in report["arms"].items()},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-screen",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    parser.add_argument("--donor-device",default="cuda:0")
    parser.add_argument("--recipient-device",default="cuda:1")
    run(parser.parse_args())


if __name__=="__main__":
    main()
