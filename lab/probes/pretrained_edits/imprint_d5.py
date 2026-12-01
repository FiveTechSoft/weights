"""D5: bounded recipient-only residual correction, independently tuned logit control."""
import argparse
from collections import Counter
import os
from pathlib import Path
import time

import numpy as np
import torch

from engine.repair_patch import model_id
from lab.probes.pretrained_edits import imprint_real_pilot as p
from lab.probes.pretrained_edits import imprint_causal_diagnostics as d
from lab.probes.pretrained_edits import imprint_d3, imprint_d4 as d4

HASHES = {
    "targets":"a8ed0cb1b6762be1b67f6d26663d67c80e660cbb653862d8a1e70679ef551eea",
    "preserve":"825b461111218c5067056bea3b52f6f4c4f018f2a64e1a37f926b7bbfaaff131",
}
POLICIES = [("zero",0.)]+[(mode,a) for mode in ("constant","confidence") for a in (.25,.5,.75,1.)]


def name(policy):
    mode,a = policy
    return f"{mode}_{a:g}"


def strengths(policy,gap):
    mode,a = policy
    g = np.asarray(gap,dtype=np.float64)
    if policy not in POLICIES or g.ndim!=1 or not np.isfinite(g).all() or np.any(g<0):
        raise ValueError("invalid D5 policy or gaps")
    return a/(1.+g) if mode=="confidence" else np.full(g.shape,a)


def choose(pool):
    rows,pr,pd,sel = (pool[k] for k in ("rows","recipient_top1","donor_top1","selection"))
    dev = d4.choose(pool)
    old = {i for group in sel.values() for i in group}
    old.update(d.development_targets(rows,pd,pr,sel))
    old.update(d.confirmation_targets(rows,pd,pr,sel))
    d3,cal,_ = imprint_d3.cohort(rows,pd,pr,old)
    old.update(d3)
    old.update(cal)
    old.update(i for group in dev.values() for i in group)
    if len(old)!=1429:
        raise ValueError("D5 historical exclusion mismatch")
    used,groups = set(old),{}
    for kind in ("targets","preserve"):
        by_relation = {}
        for rel in d4.RELATIONS:
            counts,group = Counter(),[]
            for i,row in enumerate(rows):
                label = row["labels"][1]
                if (i in used or row["relation"]!=rel or
                        (pr[i]==label)!=(kind=="preserve") or counts[label]>=10):
                    continue
                group.append(i)
                counts[label]+=1
                if len(group)==20:
                    break
            if len(group)!=20:
                raise ValueError("insufficient D5 fixed cohort")
            by_relation[rel]=group
        groups[kind]=[by_relation[r][j] for j in range(20) for r in d4.RELATIONS]
        used.update(groups[kind])
        if imprint_d3.sha([rows[i]["case_id"] for i in groups[kind]])!=HASHES[kind]:
            raise ValueError("D5 "+kind+" identity mismatch")
    return dev,groups


def masks(base,n):
    return ([i<n and not v["correct"] for i,v in enumerate(base["rows"])],
            [i>=n and v["correct"] for i,v in enumerate(base["rows"])])


def metrics(base,arm,eligible,preserve):
    a,b = d.paired_metrics(base,arm,eligible),d.paired_metrics(base,arm,preserve)
    return dict(target=a,preservation=b,net=a["gained"]-b["lost"])


def select_policy(base,arms,eligible,preserve):
    scores = {name(policy):metrics(base,arms[name(policy)],eligible,preserve) for policy in POLICIES}
    valid = [policy for policy in POLICIES
             if scores[name(policy)]["preservation"]["hits"]>=.95*sum(preserve)]
    if not valid:
        raise ValueError("no valid D5 policy, zero baseline must be available")
    def key(policy):
        s = scores[name(policy)]
        return s["net"],s["target"]["hits"],s["preservation"]["hits"]
    return max(valid,key=key),scores


def verdict(base,candidate,control,eligible,preserve):
    joint = [a or b for a,b in zip(eligible,preserve)]
    m = metrics(base,candidate,eligible,preserve)
    c = d.paired_control(candidate,control,joint)
    b = d.paired_control(candidate,base,joint)
    supported = (sum(eligible)>=100 and sum(preserve)>=100 and m["target"]["hits"]>=24
                 and m["preservation"]["hits"]>=.95*sum(preserve) and m["net"]>=10
                 and m["target"]["median_margin_delta"]>0
                 and c["net"]>=10 and c["exact_mcnemar_p"]<=.025
                 and b["net"]>0 and b["exact_mcnemar_p"]<=.025)
    return dict(supported=supported,primary=m,joint_vs_logit=c,joint_vs_base=b)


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
    report = dict(status="INCONCLUSIVE",protocol="d5",online_only=True,donor_loaded=False,
                  weights_edited=False,behavior_certified=False,oracle_relation_routing=True,
                  torch=str(torch.__version__),numpy=np.__version__,transformers=transformers.__version__,
                  cuda_version=torch.version.cuda,device=args.device,dtype="float32",
                  deterministic=torch.are_deterministic_algorithms_enabled(),cohort_hashes=HASHES,
                  screen_sha256=p.FROZEN_ZIP_SHA)

    def checkpoint(phase):
        report["phase"]=phase
        report["seconds"]=time.monotonic()-start
        p.write(out/"report.json",report)
        print("D5_PHASE",phase,flush=True)

    try:
        checkpoint("cohort")
        pool = d4.read_pool(args.frozen_screen)
        rows = pool["rows"]
        dev,hold = choose(pool)
        p.write(out/"evaluation.json",dict(development={k:[rows[i] for i in v] for k,v in dev.items()},
                                          holdout={k:[rows[i] for i in v] for k,v in hold.items()}))
        checkpoint("load_recipient")
        path = Path(snapshot_download(p.RECIPIENT[0],revision=p.RECIPIENT[1],
                    allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=d4.RECIPIENT_SHA:
            raise ValueError("recipient fingerprint mismatch")
        report["recipient_sha256"]=d4.RECIPIENT_SHA
        tok = AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        for group in list(dev.values())+list(hold.values()):
            for i in group:
                row = rows[i]
                if p.completion(tok,row["prompt"],row["answer"])!=(row["inputs"][1][0],row["labels"][1]):
                    raise ValueError("recipient tokenization mismatch")
        model = AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,dtype=torch.float32,
                    attn_implementation="eager",trust_remote_code=False).eval().to(args.device)
        if model.config.model_type!="qwen2" or next(model.parameters()).dtype!=torch.float32:
            raise ValueError("recipient architecture/dtype mismatch")
        original = p.state_hash(model)
        report["device_name"]=torch.cuda.get_device_name(torch.device(args.device)) if torch.device(args.device).type=="cuda" else "cpu"
        ids = [row["inputs"][1][0] for row in rows]
        positions = [len(v)-1 for v in ids]
        layers = list(range(5,19))
        if len(model.model.layers)<=layers[-1]:
            raise ValueError("recipient layer count mismatch")
        cal = dev["calibration"]
        cal_rel = [rows[i]["relation"] for i in cal]
        checkpoint("fit_recipient_pca")
        states,_ = p.capture_many(model,[(ids[i],positions[i]) for i in dev["fit"]+cal],layers,16)
        basis,report["pca_explained_energy"] = {},{}
        for layer in layers:
            basis[layer],energy = d4.recipient_basis(states[layer][:300])
            report["pca_explained_energy"][str(layer)]=energy
        cal_logits = {}
        def collect(ix,logits):
            for i,x in zip(ix,logits.detach().cpu().numpy()):
                cal_logits[i]=x.copy()
        p.score(model,ids,16,batch_plan=d.compact_plan(ids,cal),logit_observer=collect)
        if set(cal_logits)!=set(cal):
            raise RuntimeError("missing calibration logits")
        calibration = np.stack([cal_logits[i] for i in cal])
        means = d4.centroids(calibration,cal_rel,list(d4.RELATIONS))
        bias = dict(zip(d4.RELATIONS,means["relation_pca"]-calibration.astype(np.float64).mean(0)))

        def prepare(group):
            selected = group["targets"]+group["preserve"]
            rel = [rows[i]["relation"] for i in selected]
            targets = {layer:d4.centroids(states[layer][300:],cal_rel,rel)["relation_pca"] for layer in layers}
            return selected,d.compact_plan(ids,selected),targets

        def evaluate(prepared,method=None,alpha=None):
            selected,plan,targets = prepared
            lookup = {i:j for j,i in enumerate(selected)}
            observed = {}
            def observe(ix,logits):
                for i,x in zip(ix,logits):
                    if i in observed or i not in lookup:
                        raise RuntimeError("invalid evaluation row")
                    if method=="logit":
                        delta = torch.as_tensor(alpha[lookup[i]]*bias[rows[i]["relation"]],device=x.device,dtype=x.dtype)
                        x = x+delta
                    v = d.true_token_metrics(x,rows[i]["labels"][1])
                    top = torch.topk(x,2).values
                    v["top_gap"]=float(top[0]-top[1])
                    observed[i]=v
            kwargs = dict(positions=positions,targets=targets,preserve_basis=basis,
                          target_rows=selected,project_strength=alpha) if method=="pca" else {}
            p.score(model,ids,16,batch_plan=plan,logit_observer=observe,**kwargs)
            if set(observed)!=set(selected):
                raise RuntimeError("missing evaluation rows")
            v = [observed[i] for i in selected]
            return dict(rows=v,hits=sum(x["correct"] for x in v),total=len(v),
                        median_rank=float(np.median([x["rank"] for x in v])),
                        median_margin=float(np.median([x["margin"] for x in v])))

        def initial(prepared,n,minimum,section):
            base = evaluate(prepared)
            repeat = evaluate(prepared)
            eligible,preserve = masks(base,n)
            section.update(base=base,baseline_repeat=repeat,eligible_mask=eligible,preservation_mask=preserve,
                           eligible_count=sum(eligible),preservation_count=sum(preserve),
                           batch_plan=prepared[1],case_ids=[rows[i]["case_id"] for i in prepared[0]])
            if base!=repeat or p.state_hash(model)!=original or min(sum(eligible),sum(preserve))<minimum:
                raise RuntimeError("D5 baseline stability or eligibility failed")
            return base,eligible,preserve

        checkpoint("development_baseline")
        prepared = prepare(dev)
        report["development"] = section = {}
        base,eligible,preserve = initial(prepared,60,54,section)
        gaps = [v["top_gap"] for v in base["rows"]]
        selected_policies = {}
        for method in ("pca","logit"):
            arms = {name(POLICIES[0]):base}
            section[method] = dict(arms=arms)
            for policy in POLICIES[1:]:
                checkpoint("development_"+method+"_"+name(policy))
                arms[name(policy)] = evaluate(prepared,method,strengths(policy,gaps))
            chosen,scores = select_policy(base,arms,eligible,preserve)
            selected_policies[method]=chosen
            section[method].update(selected=list(chosen),scores=scores)
        section["restored_base"]=evaluate(prepared)
        if section["restored_base"]!=base or p.state_hash(model)!=original:
            raise RuntimeError("development changed recipient")
        report["selected_policies"]={k:list(v) for k,v in selected_policies.items()}
        checkpoint("policies_frozen_before_holdout")
        print("D5_SELECTED",report["selected_policies"],flush=True)

        prepared = prepare(hold)
        report["holdout"] = section = {}
        checkpoint("holdout_baseline")
        base,eligible,preserve = initial(prepared,120,100,section)
        gaps = [v["top_gap"] for v in base["rows"]]
        arms = section["arms"] = {"base":base}
        section["strengths"]={}
        for method,policy in selected_policies.items():
            a = strengths(policy,gaps)
            section["strengths"][method]=a.tolist()
            checkpoint("holdout_"+method)
            arms[method] = base if policy==POLICIES[0] else evaluate(prepared,method,a)
            arms[method+"_full"] = arms[method] if policy==("constant",1.) else evaluate(
                prepared,method,np.ones(len(gaps),dtype=np.float64))
        restored = arms["restored_base"]=evaluate(prepared)
        report["source_unchanged"]=model_id(path)==d4.RECIPIENT_SHA
        report["state_unchanged"]=p.state_hash(model)==original
        if restored!=base or not report["source_unchanged"] or not report["state_unchanged"]:
            raise RuntimeError("holdout changed recipient")
        section["metrics"]={k:metrics(base,v,eligible,preserve) for k,v in arms.items()}
        strata = {}
        for lo,hi in ((2,5),(6,10),(11,50),(51,float("inf"))):
            mask = [keep and lo<=v["rank"]<=hi for keep,v in zip(eligible,base["rows"])]
            strata[f"{lo}-{hi}"] = dict(total=sum(mask),hits={k:sum(keep and row["correct"]
                for keep,row in zip(mask,arm["rows"])) for k,arm in arms.items()})
        section["rank_strata"]=strata
        report["result"]=verdict(base,arms["pca"],arms["logit"],eligible,preserve)
        report["status"]="D5_ONLINE_SUPPORTED" if report["result"]["supported"] else "D5_NOT_SUPPORTED"
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        checkpoint("complete")
        print("D5_RESULT",report["status"],{k:(v["target"]["hits"],v["preservation"]["hits"],v["net"])
            for k,v in section["metrics"].items()},flush=True)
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
