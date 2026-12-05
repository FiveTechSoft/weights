"""Paired route audit; descriptive, not a causal or behavioral experiment."""
import itertools

import torch

VARIANTS = ("answer","response","none")
CATEGORIES = ("arithmetic","code","prose")


def vector(row):
    x = torch.zeros(256,dtype=torch.float64)
    x.index_add_(0,torch.tensor(row["ids"][-1],dtype=torch.long),
                 torch.tensor(row["weights"][-1],dtype=torch.float64))
    return x


def mean(values):
    return sum(values)/len(values)


def l1(a,b):
    return float((a-b).abs().sum())


def overlap(a,b):
    return len(set(a["ids"][-1])&set(b["ids"][-1]))/8


def classify(rows,train,test):
    centroids = {}
    for c in CATEGORIES:
        centroids[c] = torch.stack([vector(r) for r in rows if r["category"]==c
                                   and r["split"]=="discovery" and r["variant"]==train]).mean(dim=0)
    predictions = []
    for r in rows:
        if r["split"]!="validation" or r["variant"]!=test:
            continue
        x = vector(r)
        label = min(CATEGORIES,key=lambda c:(float((x-centroids[c]).square().sum()),c))
        predictions.append(dict(prompt_id=r["prompt_id"],expected=r["category"],predicted=label))
    return dict(correct=sum(p["expected"]==p["predicted"] for p in predictions),
                total=len(predictions),predictions=predictions)


def summarize(rows,reference,byte_count,limit):
    keys = [(r["prompt_id"],r["variant"]) for r in rows]
    if len(rows)!=72 or len(set(keys))!=72 or len(reference)!=24:
        raise ValueError("unexpected route cohort")
    by_key = dict(zip(keys,rows))
    orig = {r["prompt"]:r for r in reference}
    if len(orig)!=24:
        raise ValueError("duplicate reference prompt")
    replay = []
    prefixes = []
    for r in rows:
        if r["variant"]!="answer":
            continue
        prev = orig.get(r["prompt"])
        replay.append(prev is not None and all(prev[k]==r[k] for k in
                      ("category","split","tokens","ids","weights","router_replay_exact")))
        for variant in ("response","none"):
            other = by_key[r["prompt_id"],variant]
            n = 0
            for a,b in zip(r["tokens"],other["tokens"]):
                if a!=b:
                    break
                n += 1
            same = (r["ids"][:n]==other["ids"][:n] and
                    r["weights"][:n]==other["weights"][:n])
            prefixes.append(dict(prompt_id=r["prompt_id"],variant=variant,
                                 common_prefix_tokens=n,exact=same))
    gates = dict(all_routes=len(rows)==72,reference_exact=len(replay)==24 and all(replay),
                 router_replay=all(r["router_replay_exact"] for r in rows),
                 prefix_parity=all(p["exact"] and p["common_prefix_tokens"]>0 for p in prefixes),
                 bounded_transfer=byte_count<=limit)
    report = dict(gates=gates,prefixes=prefixes,tensor_payload_bytes=byte_count,
                  prompts=24,route_rows=len(rows))
    if not gates["reference_exact"]:
        return dict(report,verdict="INVALID_REFERENCE")
    if not all(gates.values()):
        return dict(report,verdict="NOT_SUPPORTED")
    metrics = {}
    for split in ("discovery","validation"):
        group = [r for r in rows if r["split"]==split]
        paired,within,means = {},{},{}
        for a,b in itertools.combinations(VARIANTS,2):
            pairs = [(r,by_key[r["prompt_id"],b]) for r in group if r["variant"]==a]
            paired[a+"_"+b] = dict(mean_l1=mean([l1(vector(x),vector(y)) for x,y in pairs]),
                                     mean_top8_overlap=mean([overlap(x,y) for x,y in pairs]),
                                     pairs=len(pairs))
        for variant in VARIANTS:
            subset = [r for r in group if r["variant"]==variant]
            pairs = [(a,b) for a,b in itertools.combinations(subset,2)
                     if a["category"]!=b["category"]]
            within[variant] = dict(mean_l1=mean([l1(vector(x),vector(y)) for x,y in pairs]),
                                   mean_top8_overlap=mean([overlap(x,y) for x,y in pairs]),
                                   pairs=len(pairs))
            means[variant] = {c:mean([float(vector(r)[[90,222]].sum()) for r in subset
                                      if r["category"]==c]) for c in CATEGORIES}
        metrics[split] = dict(paired_suffix=paired,cross_category=within,expert_90_222_mass=means)
    validation = metrics["validation"]
    dominance = (validation["paired_suffix"]["answer_response"]["mean_l1"] >
                 validation["cross_category"]["answer"]["mean_l1"])
    return dict(report,verdict="DIAGNOSTIC_COMPLETE",metrics=metrics,
                suffix_dominance_descriptive=dominance,
                classifiers={a+"_to_"+b:classify(rows,a,b) for a,b in
                             (("answer","answer"),("response","response"),("none","none"),
                              ("answer","response"),("answer","none"))},
                final_tokens=[dict(prompt_id=r["prompt_id"],variant=r["variant"],
                                   token=r["tokens"][-1]) for r in rows],
                interpretation="descriptive first-layer routing; no causal specialization claim")
