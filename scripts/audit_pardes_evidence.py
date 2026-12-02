"""Retrospective audit of fixed T1 and Compact30 artifacts, not new inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from engine.balanced_governance import dose_report, write_json_new
from engine.compiled_memory import sha_file

ARMS=("A","B","wrong_A","wrong_B","neutral")
DOSES=(0.,.1,.2,.35,.5,1.)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def need(condition,message):
    if not condition:
        raise ValueError(message)


def close(x,y):
    return math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-11)


def score(record):
    rows=record["rows"]
    need(len(rows)==record["total"]==8,"T1 score denominator")
    hits=0
    values=[]
    for row in rows:
        t,p=row["target"],row["prediction"]
        need(isinstance(t,list) and len(t)>0 and len(t)==len(p),"T1 answer shape")
        correct=t==p
        need(row["correct"] is correct,"T1 answer flag")
        hits+=correct
        v=row["logprob"]
        need(math.isfinite(v) and v<=0,"T1 logprob")
        values.append(v)
    utility=math.fsum(values)/len(values)
    need(hits==record["hits"] and close(utility,record["utility"]),"T1 score mismatch")
    return utility


def audit_t1(root):
    report=read(root/"report.json")
    frozen=read(root/"frozen_selection.json")
    need(report["status"] in ("T1_SUPPORTED","T1_NOT_SUPPORTED"),"T1 not measured")
    need(tuple(report["doses"])==DOSES,"T1 dose grid")
    need(report["gradient_steps"]==0 and report["model_files_written"] is False
         and report["weights_restored"] is True and report["baseline_exact"] is True,"T1 source flags")
    baseline={k:score(report["baseline"][k]) for k in ("dev","holdout")}
    arms=("original","balanced","random")
    need(set(report["results"])==set(frozen)==set(arms),"T1 arms")
    chosen={}
    hold={}
    for arm in arms:
        entry=report["results"][arm]
        saved=entry["selection"]
        path=root/(arm+".npz")
        fresh=dose_report(path,.04,.02)
        need(fresh["evidence_sha256"]==saved["evidence_sha256"],"T1 evidence hash")
        with np.load(path,allow_pickle=False) as data:
            need(data["base"].shape[0]==8 and data["doses"].shape==(6,1)
                 and tuple(data["doses"][:,0])==DOSES,"T1 measured shape")
            utility=data["utility"]
        need(len(entry["dev_metrics"])==6 and close(float(utility[0]),baseline["dev"]),"T1 dev baseline")
        for i,rec in enumerate(entry["dev_metrics"]):
            need(close(score(rec),float(utility[i])),"T1 archived utility")
        need(len(saved["candidates"])==len(fresh["candidates"])==6,"T1 candidate count")
        for a,b in zip(saved["candidates"],fresh["candidates"],strict=True):
            for k in ("index","doses","feasible"):
                need(a[k]==b[k],"T1 candidate field "+k)
            for k in ("utility","mean_kl","max_kl","max_ratio"):
                need(close(a[k],b[k]),"T1 numeric field "+k)
        choice=fresh["selected"]
        need(choice["index"]==saved["selected"]["index"] and
             choice["doses"]==saved["selected"]["doses"]==[frozen[arm]],"T1 selection")
        chosen[arm]=choice["doses"][0]
        hold[arm]=score(entry["holdout"])
        h=entry["holdout"]
        need(len(h["kl_rows"])==8 and all(math.isfinite(v) and v>=0 for v in h["kl_rows"])
             and close(max(h["kl_rows"]),h["max_kl"])
             and close(math.fsum(h["kl_rows"])/8,h["mean_kl"]),"T1 heldout KL summary")
        need(type(h["preserved_top1"]) is int and 0<=h["preserved_top1"]<=8,"T1 preservation count")
        if chosen[arm]==0:
            need(close(hold[arm],baseline["holdout"]) and h["max_kl"]==0
                 and h["norm_ratio"]==0 and h["preserved_top1"]==8,"T1 zero-dose evidence")
    b=report["results"]["balanced"]
    gates=dict(nonzero=chosen["balanced"]>0,
        dev=b["selection"]["selected"]["utility"]>baseline["dev"],
        holdout=hold["balanced"]>baseline["holdout"],kl=b["holdout"]["max_kl"]<=.04,
        preserve=b["holdout"]["preserved_top1"]==8,random_control=hold["balanced"]>=hold["random"])
    need(gates==report["gates"],"T1 gate reconstruction")
    supported=all(gates.values())
    need(report["status"]==("T1_SUPPORTED" if supported else "T1_NOT_SUPPORTED"),"T1 verdict")
    need(not supported and all(v==0 for v in chosen.values()),"unexpected T1 result")
    return dict(purpose="improve arithmetic without collateral damage",
        hypothesis="balanced rank-one direction with beneficial nonzero dose",
        action="fixed measured grid with KL/norm constraints",
        evidence=dict(candidates_recomputed=18,gates=gates,selected_doses=chosen,
                      archive_report_sha256=sha_file(root/"report.json")),
        levels=dict(P="archived run and artifacts",R="dose geometry recomputed from saved arrays",
                    D="improvement rejected; holdout measurements archived",
                    S="specific proposed constructive rule not supported"),
        verdict=report["status"],promotion=False)


def count(p):
    return sum(t.numel() for t in p.values())


def audit_compact(root,prior,single_root):
    rep=read(root/"report.json")
    c7=read(prior/"report.json")
    need(rep["status"]=="COMPACT30_PORTABLE_SUPPORTED"
         and rep["historical_strict_status"]=="COMPACT30_SUPPORTED","compact result status")
    need(c7["status"]=="C7_CUMULATIVE_SUPPORTED" and len(c7["stages"])==3,"C7 result status")
    need(rep["architecture_extension"] is True and rep["base_weights_edited"] is False
         and rep["gradient_steps"]==0 and rep["relation_refit"] is False,"compact scope")
    queries=read(root/"unlabeled.json")
    need(len(queries)==len(set(map(tuple,queries)))==rep["rows"]==289 and rep["facts"]==30,"compact query count")
    for filename,key in (("compact.safetensors","checkpoint_sha256"),("compact_A.safetensors","single_sha256")):
        need(sha_file(root/filename)==rep[key],"compact checkpoint digest")
    compact=load_file(str(root/"compact.safetensors"),device="cpu")
    single=load_file(str(root/"compact_A.safetensors"),device="cpu")
    expected={k:v for k,v in compact.items() if not k.startswith("hidden_") or k=="hidden_A"}
    need(set(single)==set(expected) and all(torch.equal(v,single[k]) for k,v in expected.items()),"compact subset")
    histories=[]
    stages=[]
    for i,stage in enumerate(c7["stages"]):
        d=prior/f"stage-{i}"
        file=d/"compiled.safetensors"
        need(stage["stage"]==i and stage["facts"]==10+10*i
             and sha_file(file)==stage["checkpoint_sha256"],"C7 checkpoint digest")
        need(read(d/"unlabeled.json")==queries,"C7 cohort")
        p=load_file(str(file),device="cpu")
        stages.append(p)
        h=read(d/"hashes.json")
        need(len(h)==289 and all(set(x["logits"])=={"base",*ARMS} for x in h.values()),"C7 historical hash records")
        histories.append(h)
    final=stages[-1]
    need(torch.equal(compact["relation"],final["relation"]),"compact relation changed")
    for i,p in enumerate(stages):
        need(torch.equal(p["relation"],final["relation"]),"C7 relation changed")
        for a in ARMS:
            key="value_"+a
            need(len(p[key])==10+10*i and torch.equal(p[key],final[key][:10+10*i]),"C7 old value changed")
    for i,h in enumerate(histories):
        need(set(h)==set(histories[0]),"C7 historical cohort keys")
        for rid,row in h.items():
            need(row["logits"]["base"]==histories[0][rid]["logits"]["base"],"C7 base changed")
            if row["active"] is None:
                need(all(row["logits"][arm]==row["logits"]["base"] for arm in ARMS),"C7 inactive changed")
            if i:
                # The original 169 IDs do not start c7-. New IDs carry a zero-based entity index.
                batch=int(rid.split("-")[1])//10+1 if rid.startswith("c7-") else 0
                if batch<i:
                    need(row==histories[i-1][rid],"C7 prior response changed")
    dense_single={k:v for k,v in final.items() if not k.startswith("value_") or k=="value_A"}
    ratio=count(final)/count(compact)
    single_ratio=count(dense_single)/count(single)
    need(ratio>=100 and single_ratio>=100 and close(ratio,rep["parameter_ratio"])
         and close(single_ratio,rep["single_parameter_ratio"]),"compact ratio")
    need((root/"compact.safetensors").stat().st_size==rep["compact_file_bytes"]
         and (root/"compact_A.safetensors").stat().st_size==rep["compact_single_file_bytes"],"compact bytes")
    audit=rep["portable_audit"]
    need(len(audit["gates"])==54 and audit["gates"]==c7["gates"]
         and all(v is True for v in audit["gates"].values()),"C7 archived gates")
    expected_conditions={"c7_gates","historical_discrete_parity","historical_address_parity",
                         "c6_original_predictions","cold_base_exact","cold_address_exact",
                         "cold_inactive_exact","full_logit_equivalence"}
    need(set(audit["conditions"])==expected_conditions and all(v is True for v in audit["conditions"].values()),"compact conditions")
    matches=audit["historical_hash_matches"]
    need(len(matches)==3 and all(set(x)=={"base",*ARMS} and all(v==289 for v in x.values()) for x in matches)
         and audit["historical_hash_total"]==5202 and audit["historical_hash_exact"] is True,"historical replay counts")
    comparisons=read(root/"comparisons.json")
    pairs={(r["id"],r["arm"]) for r in comparisons}
    need(len(comparisons)==rep["comparisons"]==1445 and pairs=={(rid,arm) for rid in histories[2] for arm in ARMS},"comparison denominator")
    for r in comparisons:
        need(r["passed"] is True and r["identical_greedy"] is True
             and r["atol"]==1e-4 and r["rtol"]==1e-5
             and math.isfinite(r["max_abs"]) and r["max_abs"]>=0,"archived logit comparison")
    need(close(max(r["max_abs"] for r in comparisons),audit["max_abs"]),"comparison maximum")
    standalone=read(single_root/"report.json")
    need(standalone["status"]=="SINGLE_RUNTIME_SUPPORTED" and standalone["rows"]==289
         and standalone["exact_rows"]==dict(base=289,A=289,active=289)
         and standalone["max_abs"]==0 and standalone["inactive_preserved"]==standalone["inactive_rows"]==129
         and standalone["single_sha256"]==rep["single_sha256"]
         and standalone["single_file_bytes"]==rep["compact_single_file_bytes"]
         and standalone["base_state_sha256"]==c7["base_state_sha256"]
         and standalone["source_unchanged"] is True and standalone["state_unchanged"] is True,"standalone evidence")
    file=single_root/"single"/"compact_A.safetensors"
    need(sha_file(file)==rep["single_sha256"],"standalone artifact hash")
    return dict(purpose="compress cumulative 30-fact memory without loss",
        hypothesis="bit-addressed hidden values preserve the dense extension",
        action="convert original checkpoint and verify cold replay",
        evidence=dict(archived_comparisons=len(comparisons),historical_hash_records=5202,
            archived_gates=len(audit["gates"]),parameter_ratio=ratio,single_parameter_ratio=single_ratio,
            single_file_bytes=rep["compact_single_file_bytes"],standalone_rows=289,
            archive_report_sha256=sha_file(root/"report.json")),
        levels=dict(P="archived checkpoint and cohort identity",R="tensor counts, hashes and retention checked",
                    D="recorded cold equivalence and gates checked; no new model forward",
                    S="bounded custom tensor extension, not native surgery"),
        verdict=rep["status"],promotion=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("t1","compact","c7","single","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    roots=[a.t1.resolve(),a.compact.resolve(),a.c7.resolve(),a.single.resolve()]
    out=a.out.resolve()
    need(out.suffix==".json" and all(root not in out.parents and out!=root for root in roots),"report must be outside inputs")
    t1=audit_t1(roots[0])
    compact=audit_compact(*roots[1:])
    report=dict(protocol="pardes-evidence-v1",audit_pass=True,
        scope="fixed archived evidence; not independent inference, semantic certification or write authorization",
        t1=t1,compact30=compact)
    write_json_new(out,report)
    print("PARDES_AUDIT_RESULT",json.dumps(report,sort_keys=True),flush=True)


if __name__=="__main__":
    main()
