"""D6: fixed-strength paraphrases and synthetic arithmetic/order deduction.

New tasks use separate correct calibration examples. No donor or weight writes.
"""
import argparse
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from engine.repair_patch import model_id
from lab.probes.pretrained_edits import imprint_real_pilot as p
from lab.probes.pretrained_edits import imprint_causal_diagnostics as d
from lab.probes.pretrained_edits import imprint_d4 as d4
from lab.probes.pretrained_edits import imprint_d5 as d5

ALPHA = .25
LETTERS = "ABCD"
NAMES = ("Alice","Ben","Clara","David","Emma","Felix","Grace","Henry",
         "Iris","Jack","Kate","Leo","Maya","Noah","Olivia","Paul")


def synthetic(domain, seed, n, used):
    rng = random.Random(seed)
    rows = []
    while len(rows)<n:
        if domain=="arithmetic":
            a,b,c = rng.randint(2,30),rng.randint(2,30),rng.randint(2,12)
            mode = len(rows)%2
            # Commutative operands must not create calibration/evaluation duplicates.
            key = (domain,mode,min(a,b),max(a,b),c)
            truth = (a+b)*c if mode==0 else a*b-c
            question = f"What is ({a} + {b}) * {c}?" if mode==0 else f"What is {a} * {b} - {c}?"
            k = rng.randrange(4)
            options = ([truth]+[truth-v for v in rng.sample(range(1,13),k)]
                       +[truth+v for v in rng.sample(range(1,13),3-k)])
        elif domain=="logic":
            order = rng.sample(NAMES,4)
            rank = rng.randrange(4)
            key = (domain,tuple(order),rank)
            truth = order[rank]
            clues = [f"{a} is taller than {b}." if rng.randrange(2)
                     else f"{b} is shorter than {a}." for a,b in zip(order,order[1:])]
            rng.shuffle(clues)
            question = " ".join(clues)+" Who is "+("the tallest","the second tallest",
                       "the third tallest","the shortest")[rank]+"?"
            options = order.copy()
        else:
            raise ValueError("unknown synthetic task")
        if key in used:
            continue
        used.add(key)
        rng.shuffle(options)
        prompt = "Question: "+question+"\n"+"\n".join(f"{letter}. {v}"
                   for letter,v in zip(LETTERS,options))+"\nAnswer:"
        rows.append(dict(case_id=f"{domain}-{seed}-{len(rows)}",relation=domain,
                         prompt=prompt,answer=LETTERS[options.index(truth)],
                         options=options,solution=truth,problem_key=key))
    return rows


def encode(tok,row,choice=False):
    pair = p.completion(tok,row["prompt"],row["answer"])
    if pair is None:
        return None
    ids,label = pair
    result = dict(row,ids=ids,label=label)
    if choice:
        pairs = [p.completion(tok,row["prompt"],x) for x in LETTERS]
        if any(x is None or x[0]!=ids for x in pairs):
            return None
        choices = [x[1] for x in pairs]
        if len(set(choices))!=4 or label not in choices:
            return None
        result["choices"]=choices
    return result


def paraphrases(tok,rows):
    result,excluded,seen = [],[],{r["prompt"] for r in rows}
    for row in rows:
        found = None
        for prompt in row["paraphrases"]:
            if prompt in seen:
                continue
            candidate = encode(tok,dict(case_id=row["case_id"],relation=row["relation"],
                original_prompt=row["prompt"],prompt=prompt,answer=row["answer"]))
            if candidate is not None:
                found = candidate
                seen.add(prompt)
                break
        if found is None:
            excluded.append(dict(case_id=row["case_id"],reason="no distinct valid single-token paraphrase"))
        else:
            result.append(found)
    return result,excluded


def scores(rows, model, *, targets=None, basis=None, biases=None):
    if not rows:
        raise ValueError("empty score cohort")
    ids = [r["ids"] for r in rows]
    selected = list(range(len(rows)))
    plan = d.compact_plan(ids,selected)
    observed = {}
    def observe(ix,logits):
        for i,x in zip(ix,logits):
            if i in observed:
                raise RuntimeError("repeated evaluation row")
            row = rows[i]
            if biases is not None:
                x = x+torch.as_tensor(ALPHA*biases[row["relation"]],device=x.device,dtype=x.dtype)
            full = d.true_token_metrics(x,row["label"])
            if "choices" in row:
                choices = row["choices"]
                primary = d.true_token_metrics(x[choices],choices.index(row["label"]))
                primary["prediction"]=choices[primary["prediction"]]
            else:
                primary = full.copy()
            observed[i]=dict(primary,full=full)
    kwargs = {}
    if targets is not None:
        kwargs = dict(positions=[len(v)-1 for v in ids],targets=targets,preserve_basis=basis,
                      target_rows=selected,project_strength=np.full(len(rows),ALPHA))
    p.score(model,ids,16,batch_plan=plan,logit_observer=observe,**kwargs)
    if set(observed)!=set(selected):
        raise RuntimeError("missing evaluation rows")
    values = [observed[i] for i in selected]
    return dict(rows=values,total=len(rows),hits=sum(v["correct"] for v in values),
                full_hits=sum(v["full"]["correct"] for v in values))


def rank_summary(base,arm):
    a,b = base["rows"],arm["rows"]
    if len(a)!=len(b) or not a:
        raise ValueError("rank pairing mismatch")
    result = {}
    for kind in ("primary","full"):
        for group,mask in (("all",[True]*len(a)),("base_wrong",[not v["correct"] for v in a])):
            pairs = [(v["rank"],w["rank"]) if kind=="primary" else (v["full"]["rank"],w["full"]["rank"])
                     for v,w,keep in zip(a,b,mask) if keep]
            if not pairs:
                continue
            left,right = zip(*pairs)
            result[kind+"_"+group] = dict(total=len(pairs),improved=sum(i>j for i,j in pairs),
                unchanged=sum(i==j for i,j in pairs),worsened=sum(i<j for i,j in pairs),
                median_before=float(np.median(left)),median_after=float(np.median(right)),
                mrr_before=float(np.mean(1./np.asarray(left))),mrr_after=float(np.mean(1./np.asarray(right))),
                topk_before={str(k):sum(i<=k for i in left) for k in (1,3,5,10,50)},
                topk_after={str(k):sum(i<=k for i in right) for k in (1,3,5,10,50)})
    return result


def summarize(arms):
    base,candidate,control = (arms[k] for k in ("base","pca","logit"))
    eligible = [not v["correct"] for v in base["rows"]]
    preserve = [v["correct"] for v in base["rows"]]
    all_rows = [True]*len(eligible)
    if min(sum(eligible),sum(preserve))==0:
        raise ValueError("empty eligibility stratum")
    metrics = {k:d5.metrics(base,v,eligible,preserve) for k,v in arms.items()}
    contrasts = dict(vs_base=d.paired_control(candidate,base,all_rows),
                     vs_logit=d.paired_control(candidate,control,all_rows))
    m = metrics["pca"]
    supported = (len(eligible)>=100 and min(sum(eligible),sum(preserve))>=20
                 and m["net"]>=10 and m["preservation"]["hits"]>=.95*sum(preserve)
                 and contrasts["vs_logit"]["net"]>=8
                 and all(v["exact_mcnemar_p"]<=.025 for v in contrasts.values()))
    return dict(supported=supported,metrics=metrics,contrasts=contrasts,
                ranks={k:rank_summary(base,v) for k,v in arms.items()})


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
    report = dict(protocol="d6",status="INCONCLUSIVE",alpha=ALPHA,online_only=True,
        donor_loaded=False,weights_edited=False,behavior_certified=False,oracle_task_routing=True,
        torch=str(torch.__version__),numpy=np.__version__,transformers=transformers.__version__,
        cuda_version=torch.version.cuda,device=args.device,dtype="float32",
        deterministic=torch.are_deterministic_algorithms_enabled(),domains={})

    def checkpoint(phase):
        report.update(phase=phase,seconds=time.monotonic()-start)
        p.write(out/"report.json",report)
        print("D6_PHASE",phase,flush=True)

    try:
        checkpoint("cohort")
        pool = d4.read_pool(args.frozen_screen)
        old = pool["rows"]
        dev,hold = d5.choose(pool)
        path = Path(snapshot_download(p.RECIPIENT[0],revision=p.RECIPIENT[1],
                    allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(path)!=d4.RECIPIENT_SHA:
            raise ValueError("recipient fingerprint mismatch")
        report.update(recipient_sha256=d4.RECIPIENT_SHA,screen_sha256=p.FROZEN_ZIP_SHA)
        tok = AutoTokenizer.from_pretrained(str(path),local_files_only=True,use_fast=True,trust_remote_code=False)
        fixed = {k:[encode(tok,old[i]) for i in dev[k]] for k in ("fit","calibration")}
        for k,rows in fixed.items():
            for i,row in zip(dev[k],rows):
                if row is None or (row["ids"],row["label"])!=(old[i]["inputs"][1][0],old[i]["labels"][1]):
                    raise ValueError("fixed recipient tokenization mismatch")
        factual,excluded = paraphrases(tok,[old[i] for i in hold["targets"]+hold["preserve"]])
        data = {"factual":dict(calibration=fixed["calibration"],evaluation=factual,excluded=excluded)}
        used = set()
        for domain,seed in (("arithmetic",61301),("logic",61401)):
            raw_cal = synthetic(domain,seed,96,used)
            raw_eval = synthetic(domain,seed+1,120,used)
            cal,ev = ([encode(tok,row,True) for row in raw] for raw in (raw_cal,raw_eval))
            if any(row is None for row in cal+ev):
                data[domain]=dict(error="option tokenization invalid",raw_calibration=raw_cal,raw_evaluation=raw_eval)
            else:
                no_question = [encode(tok,dict(row,prompt="Question: [question omitted]\n"+row["prompt"].split("\n",1)[1]),True) for row in raw_eval]
                if any(row is None for row in no_question):
                    raise ValueError("option-only baseline tokenization invalid")
                data[domain]=dict(calibration=cal,evaluation=ev,excluded=[],option_only=no_question)
        p.write(out/"evaluation.json",dict(fit=fixed["fit"],domains=data))
        checkpoint("load_recipient")
        model = AutoModelForCausalLM.from_pretrained(str(path),local_files_only=True,dtype=torch.float32,
                    attn_implementation="eager",trust_remote_code=False).eval().to(args.device)
        if model.config.model_type!="qwen2" or next(model.parameters()).dtype!=torch.float32:
            raise ValueError("recipient architecture/dtype mismatch")
        original = p.state_hash(model)
        report["device_name"]=torch.cuda.get_device_name(torch.device(args.device)) if torch.device(args.device).type=="cuda" else "cpu"
        layers = list(range(5,19))
        def capture(rows):
            return p.capture_many(model,[(r["ids"],len(r["ids"])-1) for r in rows],layers,16)[0]
        checkpoint("fit_recipient_pca")
        fit = capture(fixed["fit"]+fixed["calibration"])
        basis = {layer:d4.recipient_basis(fit[layer][:300])[0] for layer in layers}
        factual_states = {layer:fit[layer][300:].copy() for layer in layers}
        del fit

        selected = {}
        for domain in ("arithmetic","logic"):
            section = report["domains"][domain]={}
            if "error" in data[domain]:
                section.update(status="INCONCLUSIVE",reason=data[domain]["error"])
                continue
            cal = data[domain]["calibration"]
            checkpoint("calibration_"+domain)
            base = scores(cal,model)
            chosen = [i for i,v in enumerate(base["rows"]) if v["correct"]][:16]
            section.update(calibration_base=base,calibration_indices=chosen)
            if len(chosen)<16:
                section.update(status="INCONCLUSIVE",reason="fewer than 16 correct calibration examples")
            else:
                selected[domain]=[cal[i] for i in chosen]

        def calibration(rows,states=None):
            if states is None:
                states = capture(rows)
            raw = {}
            ids = [r["ids"] for r in rows]
            def collect(ix,logits):
                for i,x in zip(ix,logits.detach().cpu().numpy()):
                    raw[i]=x.copy()
            p.score(model,ids,16,batch_plan=d.compact_plan(ids,list(range(len(ids)))),logit_observer=collect)
            if set(raw)!=set(range(len(ids))):
                raise RuntimeError("missing calibration logits")
            return states,np.stack([raw[i] for i in range(len(ids))])

        for domains,cal in [(("factual",),fixed["calibration"]),
                            (("arithmetic","logic"),selected.get("arithmetic",[])+selected.get("logic",[]))]:
            if len(domains)==2 and len(selected)!=2:
                for domain in domains:
                    report["domains"][domain].update(status="INCONCLUSIVE",reason="both synthetic calibrations required")
                continue
            checkpoint("centroids_"+domains[0])
            states,logits = calibration(cal,factual_states if len(domains)==1 else None)
            rel = np.array([r["relation"] for r in cal])
            pooled = logits.astype(np.float64).mean(0)
            biases = {r:logits[rel==r].astype(np.float64).mean(0)-pooled for r in set(rel)}
            means = {l:{r:states[l][rel==r].astype(np.float64).mean(0) for r in set(rel)} for l in layers}
            for domain in domains:
                section = report["domains"].setdefault(domain,{})
                ev = data[domain]["evaluation"]
                section["excluded"]=data[domain]["excluded"]
                if len(ev)<100:
                    section.update(status="INCONCLUSIVE",reason="fewer than 100 valid evaluation rows")
                    continue
                checkpoint(domain+"_baseline")
                base = scores(ev,model)
                repeat = scores(ev,model)
                section.update(base_repeat=repeat,case_ids=[r["case_id"] for r in ev])
                arms = section["arms"]={"base":base}
                if "option_only" in data[domain]:
                    section["option_only"]=scores(data[domain]["option_only"],model)
                if repeat!=base or p.state_hash(model)!=original:
                    raise RuntimeError("D6 repeated baseline mismatch")
                if min(base["hits"],base["total"]-base["hits"])<20:
                    section.update(status="INCONCLUSIVE",reason="fewer than 20 correct or incorrect baseline cases")
                    continue
                target = {l:np.stack([means[l][r["relation"]] for r in ev]) for l in layers}
                global_target = {l:np.repeat(states[l].astype(np.float64).mean(0)[None,:],len(ev),axis=0) for l in layers}
                checkpoint(domain+"_pca")
                arms["pca"]=scores(ev,model,targets=target,basis=basis)
                checkpoint(domain+"_global_pca")
                arms["global_pca"]=scores(ev,model,targets=global_target,basis=basis)
                checkpoint(domain+"_logit")
                arms["logit"]=scores(ev,model,biases=biases)
                arms["restored_base"]=scores(ev,model)
                if arms["restored_base"]!=base or p.state_hash(model)!=original:
                    raise RuntimeError("D6 restoration mismatch")
                section["result"]=summarize(arms)
                section["status"]="SUPPORTED" if section["result"]["supported"] else "NOT_SUPPORTED"
                checkpoint(domain+"_complete")
                print("D6_DOMAIN",domain,section["status"],{k:(v["hits"],v["total"],v["full_hits"])
                    for k,v in arms.items()},flush=True)
        report["source_unchanged"]=model_id(path)==d4.RECIPIENT_SHA
        report["state_unchanged"]=p.state_hash(model)==original
        if not report["source_unchanged"] or not report["state_unchanged"]:
            raise RuntimeError("D6 source/state changed")
        if torch.device(args.device).type=="cuda":
            report["cuda_peak_bytes"]=torch.cuda.max_memory_allocated(torch.device(args.device))
        report["status"]="D6_COMPLETE"
        checkpoint("complete")
        print("D6_RESULT",{k:v.get("status","INCONCLUSIVE") for k,v in report["domains"].items()},flush=True)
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
