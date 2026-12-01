"""Online-only D1 diagnostic. No weight edits, no behavioral certification.

Run after reviewing V2-Frozen, on the separately fixed development cohort.
See IMPRINT_CAUSAL_DIAGNOSTICS_PLAN.md.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from engine.imprint_alignment import fit_alignment, paired_layers
from engine.imprint_subspace import image_basis
from engine.repair_patch import model_id
from lab.probes.pretrained_edits import imprint_real_pilot as p
from lab.probes.pretrained_edits import imprint_d3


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


D2_CASE_SHA = "c8278ef75a70f20f767730fe5be918d497321997bc470ec23ed523bf030a4e0b"


def confirmation_targets(rows,pd,pr,sel):
    d1 = development_targets(rows,pd,pr,sel)
    extended = dict(sel,d1=d1)
    selected = development_targets(rows,pd,pr,extended,n=100)
    cases = [rows[i]["case_id"] for i in selected]
    sha = hashlib.sha256(json.dumps(cases,separators=(",",":")).encode()).hexdigest()
    if sha!=D2_CASE_SHA:
        raise ValueError("fixed D2 case identity mismatch")
    relation_controls([rows[i]["relation"] for i in selected])
    return selected


def relation_controls(relations):
    """Fixed cyclic controls; 10 equally sized relation strata in round-robin order."""
    if len(relations)!=100 or len(set(relations[:10]))!=10 or relations!=relations[:10]*10:
        raise ValueError("D2 must have exactly ten rows per relation")
    return dict(global_shuffled=np.roll(np.arange(100),1),
                relation_shuffled=np.roll(np.arange(100),10))


def paired_control(candidate,control,eligible):
    if len(candidate["rows"])!=len(control["rows"]) or len(candidate["rows"])!=len(eligible):
        raise ValueError("control pairing mismatch")
    pairs = [(a["correct"],b["correct"]) for a,b,keep in zip(candidate["rows"],control["rows"],eligible) if keep]
    wins = sum(a and not b for a,b in pairs)
    losses = sum(b and not a for a,b in pairs)
    n = wins+losses
    pvalue = min(1.,2.*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n)
    return dict(wins=wins,losses=losses,net=wins-losses,exact_mcnemar_p=pvalue)


def confirmation_result(arms,eligible):
    base = arms["base"]
    candidate = arms["last_projected_aligned"]
    metrics = paired_metrics(base,candidate,eligible)
    comparisons = {name:paired_control(candidate,arms["last_projected_"+name],eligible)
                   for name in ("global_shuffled","relation_shuffled")}
    supported = (sum(eligible)>=85 and metrics["hits"]>=15
                 and metrics["median_margin_delta"]>0
                 and all(v["net"]>=10 and v["exact_mcnemar_p"]<=.025 for v in comparisons.values()))
    return dict(supported=supported,primary=metrics,comparisons=comparisons)


def d3_result(arms,eligible,labels,permutation):
    base = arms["base"]
    candidate = arms["last_projected_centered_aligned"]
    metrics = paired_metrics(base,candidate,eligible)
    comparisons = {name:paired_control(candidate,arms["last_projected_"+name],eligible)
                   for name in ("centered_shuffled","recipient_mean")}
    supported = (sum(eligible)>=60 and metrics["hits"]>=14
                 and metrics["median_margin_delta"]>0
                 and all(v["net"]>=8 and v["exact_mcnemar_p"]<=.025 for v in comparisons.values()))
    strata = {}
    for lo,hi in ((2,5),(6,10),(11,50),(51,float("inf"))):
        mask = [keep and lo<=v["rank"]<=hi for keep,v in zip(eligible,base["rows"])]
        strata[f"{lo}-{hi}"] = dict(total=sum(mask),hits={name:sum(keep and row["correct"]
            for keep,row in zip(mask,arm["rows"])) for name,arm in arms.items()})
    swapped = {name:sum(keep and v["prediction"]==labels[j]
                        for keep,v,j in zip(eligible,arm["rows"],permutation))
               for name,arm in arms.items()}
    return dict(supported=supported,primary=metrics,comparisons=comparisons,
                rank_strata=strata,swapped_answer_hits=swapped)


def compact_plan(ids, selected, batch_size=16):
    if len(set(selected))!=len(selected) or not selected or min(selected)<0 or max(selected)>=len(ids):
        raise ValueError("invalid compact cohort")
    return [[selected[j] for j in ix] for ix in p.batches([ids[i] for i in selected],batch_size)]


@torch.inference_mode()
def capture_positions(model, rows, layers, batch_size=16):
    """Gather both positions in one unchanged forward per batch."""
    ids = [r[0] for r in rows]
    if not ids:
        raise ValueError("empty capture")
    result = {name:{l:[None]*len(rows) for l in layers} for name in ("subject","last")}
    for ix in p.batches(ids,batch_size):
        tokens = torch.tensor([ids[i] for i in ix],device=p.device(model))
        row = torch.arange(len(ix),device=p.device(model))
        subject = torch.tensor([rows[i][1] for i in ix],device=p.device(model))
        handles = []
        seen = set()

        def hook(layer):
            def collect(_module,_args,output):
                if layer in seen:
                    raise RuntimeError("repeated capture")
                seen.add(layer)
                h = output[0] if isinstance(output,tuple) else output
                for name,states in (("subject",h[row,subject]),("last",h[:,-1])):
                    for i,value in zip(ix,states.detach().float().cpu().numpy()):
                        result[name][layer][i] = value.copy()
            return collect

        try:
            for layer in layers:
                handles.append(model.model.layers[layer].register_forward_hook(hook(layer)))
            model.model(input_ids=tokens,use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if seen!=set(layers):
            raise RuntimeError("missing capture")
    return {name:{l:np.stack(v) for l,v in states.items()} for name,states in result.items()}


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
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float32 if args.dtype=="float32" else torch.bfloat16
    start = time.monotonic()
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    report = dict(status="INCONCLUSIVE",behavior_certified=False,weights_edited=False,
                  protocol=args.protocol,development_only=args.protocol=="d1",online_only=True,
                  arms={},geometry={},torch=str(torch.__version__),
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
        calibration = []
        if args.protocol=="d3":
            previous = set(i for group in sel.values() for i in group)
            previous.update(development_targets(rows,pd,pr,sel))
            previous.update(confirmation_targets(rows,pd,pr,sel))
            selected,calibration,d3_permutation = imprint_d3.cohort(rows,pd,pr,previous)
            report["calibration_case_ids"] = [rows[i]["case_id"] for i in calibration]
            report["control_permutations"] = {"relation_shuffled":d3_permutation.tolist()}
            report["control_answer_collisions"] = {"relation_shuffled":0}
            report["case_sha256"] = imprint_d3.CASE_SHA
        else:
            selected = confirmation_targets(rows,pd,pr,sel) if args.protocol=="d2" else development_targets(rows,pd,pr,sel)
        report["case_ids"] = [rows[i]["case_id"] for i in selected]
        report["relations"] = [rows[i]["relation"] for i in selected]
        if args.protocol=="d2":
            permutations = relation_controls(report["relations"])
            report["control_permutations"] = {k:v.tolist() for k,v in permutations.items()}
            report["control_answer_collisions"] = {k:sum(rows[selected[i]]["labels"][1]==rows[selected[j]]["labels"][1]
                for i,j in enumerate(v)) for k,v in permutations.items()}
        d_ids = [r["inputs"][0][0] for r in rows]
        r_ids = [r["inputs"][1][0] for r in rows]
        d_plan = compact_plan(d_ids,selected) if args.compact_batches else p.original_batches(d_ids,16,selected)
        r_plan = compact_plan(r_ids,selected) if args.compact_batches else p.original_batches(r_ids,16,selected)
        report["batch_mode"] = "compact" if args.compact_batches else "original"
        report["batch_rows"] = dict(donor=sum(map(len,d_plan)),recipient=sum(map(len,r_plan)))
        labels = [rows[i]["labels"][1] for i in selected]
        p.write(out/"evaluation.json",dict(selected=selected,rows=[rows[i] for i in selected],
                anchors=[rows[i] for i in sel["anchors"]],
                holdout=[rows[i] for i in sel["alignment_holdout"]],
                donor_batches=d_plan,recipient_batches=r_plan,
                calibration=[rows[i] for i in calibration]))
        checkpoint("load")
        donor,recipient = load(dp,args.donor_device),load(rp,args.recipient_device)
        if donor.config.model_type!="llama" or recipient.config.model_type!="qwen2":
            raise ValueError("unexpected architecture")
        if next(donor.parameters()).dtype!=dtype or next(recipient.parameters()).dtype!=dtype:
            raise ValueError("unexpected loaded dtype")
        original = p.state_hash(recipient)
        donor_original = p.state_hash(donor)
        report["device_names"] = [torch.cuda.get_device_name(torch.device(dev)) if torch.device(dev).type=="cuda"
                                  else "cpu" for dev in (args.donor_device,args.recipient_device)]
        dtop = p.score(donor,d_ids,16,batch_plan=d_plan)
        base = measure(recipient,r_ids,r_plan,selected,labels)
        report["arms"]["base"] = base
        report["donor_target_predictions"] = [dtop[i] for i in selected]
        checkpoint("baseline_first")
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
        minimum = {"d1":18,"d2":85,"d3":60}[args.protocol]
        if sum(eligible)<minimum:
            raise RuntimeError(f"fewer than {minimum} fixed cases eligible in current session")
        pairs = paired_layers(len(donor.model.layers),len(recipient.model.layers))
        dl,rl = sorted({d for d,_ in pairs}),[r for _,r in pairs]
        report["layer_pairs"] = pairs
        indices = sel["anchors"]+sel["alignment_holdout"]+selected+calibration
        perm = np.random.default_rng(p.SEED).permutation(300)
        checkpoint("capture_donor_both_positions")
        donor_states = capture_positions(donor,[rows[i]["inputs"][0] for i in indices],dl)
        if p.state_hash(donor)!=donor_original or model_id(dp)!=hashes["donor_sha256"]:
            raise RuntimeError("donor changed during capture")
        report["donor_unchanged"] = True
        if torch.device(args.donor_device).type=="cuda":
            report["donor_cuda_peak_bytes"] = torch.cuda.max_memory_allocated(torch.device(args.donor_device))
        del donor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        checkpoint("capture_recipient_both_positions")
        recipient_states = capture_positions(recipient,[rows[i]["inputs"][1] for i in indices],rl)
        for position in (("last",) if args.protocol in ("d2","d3") else ("subject","last")):
            checkpoint("align_"+position)
            ds,rs = donor_states[position],recipient_states[position]
            desired,bases,diag,d3_targets = {},{},{},{}
            for d,r in pairs:
                a = fit_alignment(ds[d][:300],rs[r][:300],rank=128)
                sh = fit_alignment(ds[d][:300],rs[r][:300][perm],rank=128)
                y = rs[r][300:350]
                end = 350+len(selected)
                desired[r] = a.map_full(ds[d][350:end])
                if args.protocol=="d3":
                    for name,v in imprint_d3.relation_targets(desired[r],a.map_full(ds[d][end:]),
                            rs[r][end:],report["relations"],[rows[i]["relation"] for i in calibration],
                            d3_permutation).items():
                        d3_targets.setdefault(name,{})[r] = v
                bases[r] = image_basis(a.right)
                diag[str(r)] = dict(**a.diagnostics,
                    holdout_rmse=float(np.sqrt(np.mean((a.map_full(ds[d][300:350])-y)**2))),
                    shuffled_rmse=float(np.sqrt(np.mean((sh.map_full(ds[d][300:350])-y)**2))))
            report["geometry"][position] = diag
            positions = [r["inputs"][1][1] if position=="subject" else len(r["inputs"][1][0])-1
                         for r in rows]
            shuffled = {r:np.roll(v,1,axis=0) for r,v in desired.items()}
            if args.protocol=="d3":
                variants = [("projected",name,t) for name,t in d3_targets.items()]
            elif args.protocol=="d2":
                variants = [("projected","aligned",desired),("full","aligned",desired)]
                variants.extend(("projected",name,{r:v[ix] for r,v in desired.items()})
                                for name,ix in permutations.items())
            else:
                variants = [(mode,variant,t) for mode in ("full","projected")
                            for variant,t in (("aligned",desired),("shuffled",shuffled))]
            for mode,variant,t in variants:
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
        if args.protocol=="d3":
            result = d3_result(report["arms"],eligible,labels,d3_permutation)
            report.update(status="D3_ONLINE_SUPPORTED" if result["supported"] else "D3_NOT_SUPPORTED",
                          confirmation=result)
        elif args.protocol=="d2":
            result = confirmation_result(report["arms"],eligible)
            report.update(status="D2_ONLINE_SUPPORTED" if result["supported"] else "D2_NOT_SUPPORTED",
                          confirmation=result)
        else:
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
    if torch.device(args.recipient_device).type=="cuda":
        report["recipient_cuda_peak_bytes"] = torch.cuda.max_memory_allocated(torch.device(args.recipient_device))
    checkpoint("complete")
    print(args.protocol.upper()+"_RESULT",report["status"],{a:(v["hits"],v["median_rank"],v["median_margin"])
        for a,v in report["arms"].items()},flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-screen",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--protocol",choices=["d1","d2","d3"],default="d1")
    parser.add_argument("--compact-batches",action="store_true")
    parser.add_argument("--dtype",choices=["float32","bfloat16"],default="float32")
    parser.add_argument("--donor-device",default="cuda:0")
    parser.add_argument("--recipient-device",default="cuda:1")
    args = parser.parse_args()
    if args.protocol in ("d2","d3") and (not args.compact_batches or args.dtype!="float32"):
        parser.error("D2/D3 require compact fixed batches and FP32")
    run(args)


if __name__=="__main__":
    main()
