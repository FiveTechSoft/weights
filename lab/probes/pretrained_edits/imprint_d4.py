"""D4: recipient-only relation retrieval, with retention and logit controls.

No donor model is loaded. Uses the pinned historical prompt pool, explicit
relation metadata, and a recipient-only PCA basis. No persistent weights edited.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from engine.repair_patch import model_id
from lab.probes.pretrained_edits import imprint_real_pilot as p
from lab.probes.pretrained_edits import imprint_causal_diagnostics as d
from lab.probes.pretrained_edits import imprint_d3

RELATIONS = ("P37","P27","P937","P178","P30","P159")
HASHES = {
    "targets":"77a35264911f4c0ca8a6554bf667dbbc344647931441eb1f909ad713a9a72c2b",
    "preserve":"449eb14d17d2f457315fbb479270bad6bbaa47e9664e3cf1354d871cf6fdf340",
    "calibration":"9065ef814647dee193172e2ae8a09daf43eeeb679d97f0a2981dc477ac329373",
    "fit":"5b4361e0c731825039ee2a55feb7a43290f604820a4569d63a5186bdd2356f34",
}
RECIPIENT_SHA = "584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"


def read_pool(path):
    with Path(path).open("rb") as f:
        blob = f.read(16*1024*1024+1)
    if len(blob)>16*1024*1024 or hashlib.sha256(blob).hexdigest()!=p.FROZEN_ZIP_SHA:
        raise ValueError("pinned historical archive hash mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if sum(x.file_size for x in z.infolist())>128*1024*1024:
            raise ValueError("oversized screening archive")
        pool = json.loads(z.read("pool.json"))
        hist = json.loads(z.read("report.json"))
    if (hist["recipient_sha256"]!=RECIPIENT_SHA or hist["dataset_sha256"]!=p.DATA_HASH
            or len(pool["rows"])!=18080 or len(pool["recipient_top1"])!=18080):
        raise ValueError("screen provenance mismatch")
    return pool


def choose(pool):
    rows,pr,pd,sel = (pool[k] for k in ("rows","recipient_top1","donor_top1","selection"))
    # Donor scores are used ONLY to identify previously used cohorts to exclude.
    old = {i for group in sel.values() for i in group}
    old.update(d.development_targets(rows,pd,pr,sel))
    old.update(d.confirmation_targets(rows,pd,pr,sel))
    d3,cal,_ = imprint_d3.cohort(rows,pd,pr,old)
    old.update(d3)
    old.update(cal)
    if len(old)!=1009:
        raise ValueError("historical exclusions mismatch")
    used = set(old)
    groups = {}
    for kind in ("targets","preserve"):
        by_relation = {}
        for rel in RELATIONS:
            counts = Counter()
            group = []
            for i,row in enumerate(rows):
                label = row["labels"][1]
                if (i in used or row["relation"]!=rel or
                        (pr[i]==label)!=(kind=="preserve") or counts[label]>=5):
                    continue
                group.append(i)
                counts[label]+=1
                if len(group)==10:
                    break
            if len(group)!=10:
                raise ValueError("insufficient fixed D4 cohort")
            by_relation[rel] = group
        groups[kind] = [by_relation[r][j] for j in range(10) for r in RELATIONS]
        used.update(groups[kind])
    groups["calibration"] = [i for i in cal if rows[i]["relation"] in RELATIONS]
    groups["fit"] = [i for i,r in enumerate(rows) if i not in used
                     and r["relation"] not in RELATIONS and pr[i]==r["labels"][1]][:300]
    if {k:len(v) for k,v in groups.items()}!={"targets":60,"preserve":60,"calibration":42,"fit":300}:
        raise ValueError("D4 cohort size mismatch")
    flat = [i for v in groups.values() for i in v]
    if len(set(flat))!=len(flat):
        raise ValueError("D4 cohort overlap")
    for k,indices in groups.items():
        if imprint_d3.sha([rows[i]["case_id"] for i in indices])!=HASHES[k]:
            raise ValueError("D4 "+k+" identity mismatch")
    return groups


def recipient_basis(states,rank=128):
    x = np.asarray(states,dtype=np.float64)
    if x.ndim!=2 or len(x)<=rank or x.shape[1]<rank or not np.isfinite(x).all():
        raise ValueError("invalid recipient PCA states")
    _,s,v = np.linalg.svd(x-x.mean(0),full_matrices=False)
    if s[rank-1]<=s[0]*1e-10:
        raise ValueError("recipient PCA rank deficient")
    return v[:rank].T.copy(),float(np.sum(s[:rank]**2)/np.sum(s**2))


def centroids(states,cal_rel,eval_rel):
    x = np.asarray(states,dtype=np.float64)
    if x.ndim!=2 or len(x)!=len(cal_rel) or not np.isfinite(x).all():
        raise ValueError("invalid centroid states")
    cal_rel = np.asarray(cal_rel)
    if set(cal_rel)!=set(RELATIONS) or any(np.sum(cal_rel==r)!=7 for r in RELATIONS):
        raise ValueError("invalid relation calibration")
    if not set(eval_rel)<=set(RELATIONS):
        raise ValueError("invalid evaluation relation")
    mu = {r:x[cal_rel==r].mean(0) for r in RELATIONS}
    pooled = x.mean(0)
    wrong = {r:RELATIONS[(i+1)%len(RELATIONS)] for i,r in enumerate(RELATIONS)}
    return dict(relation_pca=np.stack([mu[r] for r in eval_rel]),
                global_pca=np.repeat(pooled[None,:],len(eval_rel),axis=0),
                wrong_relation_pca=np.stack([mu[wrong[r]] for r in eval_rel]))


def summarize(arms,eligible,preserve):
    base = arms["base"]
    result = {}
    for name,arm in arms.items():
        m = d.paired_metrics(base,arm,eligible)
        retention = d.paired_metrics(base,arm,preserve)
        result[name] = dict(target=m,preservation=retention,net=m["gained"]-retention["lost"])
    candidate = arms["relation_pca"]
    comparisons = {name:d.paired_control(candidate,arms[name],eligible)
                   for name in ("global_pca","logit_relation")}
    primary = result["relation_pca"]
    supported = (sum(eligible)>=54 and sum(preserve)>=54 and primary["target"]["hits"]>=12
                 and primary["target"]["median_margin_delta"]>0
                 and primary["preservation"]["hits"]>=.95*sum(preserve)
                 and all(v["net"]>=8 and v["exact_mcnemar_p"]<=.025 for v in comparisons.values()))
    strata = {}
    for lo,hi in ((2,5),(6,10),(11,50),(51,float("inf"))):
        mask = [keep and lo<=v["rank"]<=hi for keep,v in zip(eligible,base["rows"])]
        strata[f"{lo}-{hi}"] = dict(total=sum(mask),hits={name:sum(keep and row["correct"]
            for keep,row in zip(mask,arm["rows"])) for name,arm in arms.items()})
    return dict(supported=supported,arms=result,comparisons=comparisons,rank_strata=strata)


def run(args):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    start = time.monotonic()
    report = dict(status="INCONCLUSIVE",protocol="d4",online_only=True,donor_loaded=False,
                  weights_edited=False,behavior_certified=False,oracle_relation_routing=True,
                  torch=str(torch.__version__),numpy=np.__version__,transformers=transformers.__version__,
                  cuda_version=torch.version.cuda,device=args.device,dtype="float32",
                  deterministic=torch.are_deterministic_algorithms_enabled(),arms={},
                  screen_sha256=p.FROZEN_ZIP_SHA,cohort_hashes=HASHES)

    def checkpoint(phase):
        report["phase"]=phase
        report["seconds"]=time.monotonic()-start
        p.write(out/"report.json",report)
        print("D4_PHASE",phase,flush=True)

    try:
        checkpoint("cohort")
        pool = read_pool(args.frozen_screen)
        rows = pool["rows"]
        groups = choose(pool)
        p.write(out/"evaluation.json",{k:[rows[i] for i in v] for k,v in groups.items()})
        checkpoint("download_recipient_only")
        path = Path(snapshot_download(p.RECIPIENT[0],revision=p.RECIPIENT[1],
                    allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=RECIPIENT_SHA:
            raise ValueError("recipient fingerprint mismatch")
        report["recipient_sha256"]=RECIPIENT_SHA
        tok = AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        for indices in groups.values():
            for i in indices:
                row = rows[i]
                if p.completion(tok,row["prompt"],row["answer"])!=(row["inputs"][1][0],row["labels"][1]):
                    raise ValueError("recipient tokenization mismatch")
        checkpoint("load_recipient")
        model = AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,dtype=torch.float32,
                    attn_implementation="eager",trust_remote_code=False).eval().to(args.device)
        if model.config.model_type!="qwen2" or next(model.parameters()).dtype!=torch.float32:
            raise ValueError("recipient architecture/dtype mismatch")
        original = p.state_hash(model)
        report["device_name"]=torch.cuda.get_device_name(torch.device(args.device)) if torch.device(args.device).type=="cuda" else "cpu"
        selected = groups["targets"]+groups["preserve"]
        ids = [r["inputs"][1][0] for r in rows]
        labels = [rows[i]["labels"][1] for i in selected]
        eval_rel = [rows[i]["relation"] for i in selected]
        cal_rel = [rows[i]["relation"] for i in groups["calibration"]]
        plan = d.compact_plan(ids,selected)
        report["batch_plan"] = plan
        report["case_ids"] = [rows[i]["case_id"] for i in selected]
        positions = [len(v)-1 for v in ids]
        base = d.measure(model,ids,plan,selected,labels)
        report["arms"]["base"]=base
        checkpoint("baseline_first")
        repeat = d.measure(model,ids,plan,selected,labels)
        eligible = [i<60 and not v["correct"] for i,v in enumerate(base["rows"])]
        preserve = [i>=60 and v["correct"] for i,v in enumerate(base["rows"])]
        report.update(baseline_repeat=repeat,eligible_mask=eligible,preservation_mask=preserve,
                      eligible_count=sum(eligible),preservation_count=sum(preserve))
        checkpoint("eligibility")
        if repeat!=base or p.state_hash(model)!=original or min(sum(eligible),sum(preserve))<54:
            raise RuntimeError("D4 baseline stability/eligibility failed")
        layers = list(range(5,19))
        if len(model.model.layers)<=layers[-1]:
            raise ValueError("recipient layer count mismatch")
        fit_cal = groups["fit"]+groups["calibration"]
        checkpoint("capture_recipient_only")
        states,_ = p.capture_many(model,[(ids[i],positions[i]) for i in fit_cal],layers,16)
        basis,targets,report["pca_explained_energy"] = {},{},{}
        for layer in layers:
            basis[layer],energy = recipient_basis(states[layer][:300])
            report["pca_explained_energy"][str(layer)]=energy
            for name,v in centroids(states[layer][300:],cal_rel,eval_rel).items():
                targets.setdefault(name,{})[layer]=v
        for name,values in targets.items():
            checkpoint(name)
            report["arms"][name]=d.measure(model,ids,plan,selected,labels,
                positions=positions,targets=values,basis=basis)
            if p.state_hash(model)!=original:
                raise RuntimeError("online arm changed recipient weights")
            checkpoint(name+"_complete")
        # No hooks or donor-derived vectors: direct relation-conditional output bias.
        checkpoint("calibration_logits")
        cal_logits = {}
        def collect(ix,logits):
            for i,x in zip(ix,logits.detach().cpu().numpy()):
                cal_logits[i]=x.copy()
        p.score(model,ids,16,batch_plan=d.compact_plan(ids,groups["calibration"]),logit_observer=collect)
        if set(cal_logits)!=set(groups["calibration"]):
            raise RuntimeError("missing calibration logits")
        calibration = np.stack([cal_logits[i] for i in groups["calibration"]])
        means = centroids(calibration,cal_rel,list(RELATIONS))
        bias = dict(zip(RELATIONS,means["relation_pca"]-calibration.astype(np.float64).mean(0)))
        observed = {}
        label_map = dict(zip(selected,labels))
        def score_bias(ix,logits):
            for j,i in enumerate(ix):
                delta = torch.as_tensor(bias[rows[i]["relation"]],device=logits.device,dtype=logits.dtype)
                observed[i]=d.true_token_metrics(logits[j]+delta,label_map[i])
        checkpoint("logit_relation")
        p.score(model,ids,16,batch_plan=plan,logit_observer=score_bias)
        if set(observed)!=set(selected):
            raise RuntimeError("missing logit control rows")
        results = [observed[i] for i in selected]
        report["arms"]["logit_relation"]=dict(rows=results,hits=sum(v["correct"] for v in results),
            total=len(results),median_rank=float(np.median([v["rank"] for v in results])),
            median_margin=float(np.median([v["margin"] for v in results])))
        checkpoint("restore")
        restored = d.measure(model,ids,plan,selected,labels)
        report["arms"]["restored_base"]=restored
        report["source_unchanged"]=model_id(path)==RECIPIENT_SHA
        report["state_unchanged"]=p.state_hash(model)==original
        if restored!=base or not report["source_unchanged"] or not report["state_unchanged"]:
            raise RuntimeError("recipient changed")
        report["result"]=summarize(report["arms"],eligible,preserve)
        report["per_relation"] = {rel: {name: dict(
            target_hits=sum(keep and rr==rel and v["correct"] for keep,rr,v in zip(eligible,eval_rel,arm["rows"])),
            target_total=sum(keep and rr==rel for keep,rr in zip(eligible,eval_rel)),
            preserved=sum(keep and rr==rel and v["correct"] for keep,rr,v in zip(preserve,eval_rel,arm["rows"])),
            preserve_total=sum(keep and rr==rel for keep,rr in zip(preserve,eval_rel)))
            for name,arm in report["arms"].items()} for rel in RELATIONS}
        report["status"]="D4_ONLINE_SUPPORTED" if report["result"]["supported"] else "D4_NOT_SUPPORTED"
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        checkpoint("complete")
        print("D4_RESULT",report["status"],{k:(v["target"]["hits"],v["preservation"]["hits"])
            for k,v in report["result"]["arms"].items()},flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        checkpoint("failed")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-screen",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--device",default="cuda:0")
    run(parser.parse_args())


if __name__=="__main__":
    main()
