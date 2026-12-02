"""Verify actual C7 stages in one runtime, without waiving historical hash checks."""
import json
from pathlib import Path

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_c6_head as dense
from lab.probes.pretrained_edits import context_to_weights_c7_compact as small


def read(path):
    return json.loads(Path(path).read_text())


def batch_metrics(records,rows,batch,world):
    out={}
    for arm in (world,"wrong_"+world,"neutral"):
        out[arm]={}
        for family in ("learning","fresh"):
            rr=[r for r in rows if r.get("batch")==batch and r["family"]==family]
            if len(rr)!=20 or len({r["entity"] for r in rr})!=10:
                raise ValueError("batch denominator")
            flags=[(r["entity"],records[r["id"]][arm][world]["correct"]) for r in rr]
            margins=[records[r["id"]][arm][world]["margin"]-
                     records[r["id"]]["base"][world]["margin"] for r in rr]
            out[arm][family]=dict(hits=sum(v for _,v in flags),
                facts=sum(all(v for e,v in flags if e==name) for name in set(e for e,_ in flags)),
                median_margin_delta=float(np.median(margins)))
    return out


@torch.inference_mode()
def replay(model,prior,c6dir,rows,compact_raw,report,reference):
    from safetensors.torch import load_file
    old_report=read(c6dir/"report.json")
    old_evidence=read(c6dir/"evaluation.json")
    if (old_report["status"]!="C6_EXTENDED_HEAD_SUPPORTED"
            or len(old_report["gates"])!=31 or not all(old_report["gates"].values())
            or old_report["base_state_sha256"]!=report["base_state_sha256"]
            or m.sha(old_evidence)!=old_report["evaluation_sha256"]
            or dense.sha_file(c6dir/"compiled.safetensors")!=old_report["checkpoint_sha256"]):
        raise ValueError("original C6 evidence mismatch")
    ids={r["id"] for r in rows}
    stages=[]
    histories=[]
    for s in range(3):
        path=prior/f"stage-{s}"
        if (dense.sha_file(path/"compiled.safetensors")!=report["stages"][s]["checkpoint_sha256"]
                or read(path/"unlabeled.json")!=[r["bare"] for r in rows]):
            raise ValueError("stage checkpoint or query digest mismatch")
        if s==0 and dense.sha_file(path/"compiled.safetensors")!=old_report["checkpoint_sha256"]:
            raise ValueError("stage0 differs from original C6 checkpoint")
        p=reference if s==2 else load_file(str(path/"compiled.safetensors"),device="cpu")
        if not torch.equal(p["relation"],reference["relation"]):
            raise ValueError("stage relation changed")
        for arm in dense.ARMS:
            key="value_"+arm
            if len(p[key])!=10+10*s or not torch.equal(p[key],reference[key][:10+10*s]):
                raise ValueError("stage value rows changed")
        stages.append(p)
        history=read(path/"hashes.json")
        if set(history)!=ids:
            raise ValueError("historical cohort mismatch")
        histories.append(history)
    arms=("base",*dense.ARMS)
    matches=[{a:0 for a in arms} for _ in stages]
    address_mismatch=[0]*3
    stage_gates=[dict(future_inactive=True,negative_inactive=True,old_retention=True,past_retention=True) for _ in stages]
    records=[{} for _ in stages]
    old_pred_mismatch=0
    old_activity_mismatch=0
    cold_base_mismatch=0
    cold_activity_mismatch=0
    cold_inactive_mismatch=0
    comparisons=[]
    for i,r in enumerate(rows):
        rid=r["id"]
        x,rel,base,_=small.features(model,r["bare"])
        current=[]
        for s,p in enumerate(stages):
            scores,active=dense.apply_head(x,rel,base,p)
            act=active[0]
            if float(act.sum()) not in (0.,1.):
                raise RuntimeError("ambiguous address")
            chosen=int(act.argmax()) if act.any() else None
            raw={"base":base[0],**{a:v[0] for a,v in scores.items()}}
            hashes={a:m.tensor_sha(v) for a,v in raw.items()}
            previous=histories[s][rid]
            address_mismatch[s]+=int(chosen!=previous["active"])
            for arm in arms:
                matches[s][arm]+=int(hashes[arm]==previous["logits"][arm])
            current.append(dict(active=chosen,logits=hashes))
            inactive=chosen is None and all(torch.equal(v,base) for v in scores.values())
            batch=r.get("batch")
            if batch and batch>s:
                stage_gates[s]["future_inactive"] &= inactive
            if batch and r["family"]=="other_relation":
                stage_gates[s]["negative_inactive"] &= inactive
            if not batch:
                if s==0:
                    old_activity_mismatch+=int(chosen!=old_evidence["active"][rid])
                    for arm in arms:
                        saved=old_evidence["base"][rid] if arm=="base" else old_evidence["arms"][arm][rid]
                        old_pred_mismatch+=int(int(raw[arm].argmax())!=saved["prediction"])
                else:
                    stage_gates[s]["old_retention"] &= current[s]==current[s-1]
            elif s and batch<s:
                stage_gates[s]["past_retention"] &= current[s]==current[s-1]
            if batch and r["family"] in ("learning","fresh"):
                records[s][rid]={arm:{w:m.metrics(v,r["labels"][w]) for w in ("A","B")}
                                 for arm,v in raw.items()}
            if s==2:
                cold_base_mismatch+=int(not torch.equal(base[0],compact_raw["base"][i]))
                cold_activity_mismatch+=int(not torch.equal(act,compact_raw["active"][i]))
                if chosen is None:
                    cold_inactive_mismatch+=sum(not torch.equal(compact_raw[a][i],compact_raw["base"][i]) for a in dense.ARMS)
                for arm in dense.ARMS:
                    comparisons.append(dict(arm=arm,id=rid,**m.compare_logits(raw[arm],compact_raw[arm][i])))
    gates={}
    metric_mismatches=[]
    for s in range(3):
        gates.update({f"{s}_{k}":bool(v) for k,v in stage_gates[s].items()})
        for batch in range(1,s+1):
            for w in ("A","B"):
                result=batch_metrics(records[s],rows,batch,w)
                saved=report["stages"][s]["metrics"][f"{batch}_{w}"]
                for family,minimum in (("learning",8),("fresh",6)):
                    q=result[w][family]
                    gates[f"{s}_{batch}_{w}_{family}"]=q["facts"]>=minimum
                    for control in ("wrong_"+w,"neutral"):
                        gates[f"{s}_{batch}_{w}_{family}_{control}"]=q["facts"]-result[control][family]["facts"]>=4
                    for arm in (w,"wrong_"+w,"neutral"):
                        for field in ("hits","facts"):
                            if result[arm][family][field]!=saved[arm][family][field]:
                                metric_mismatches.append(dict(stage=s,batch=batch,world=w,arm=arm,
                                    family=family,field=field,observed=result[arm][family][field],
                                    historical=saved[arm][family][field]))
                gates[f"{s}_{batch}_{w}_margin"]=result[w]["fresh"]["median_margin_delta"]>0
    if set(gates)!=set(report["gates"]) or len(gates)!=54:
        raise RuntimeError("C7 gate reconstruction mismatch")
    history_exact=all(n==len(rows) for by_arm in matches for n in by_arm.values()) and not any(address_mismatch)
    conditions=dict(c7_gates=all(gates.values()),historical_discrete_parity=not metric_mismatches,
                    historical_address_parity=not any(address_mismatch),
                    c6_original_predictions=old_pred_mismatch==0 and old_activity_mismatch==0,
                    cold_base_exact=cold_base_mismatch==0,cold_address_exact=cold_activity_mismatch==0,
                    cold_inactive_exact=cold_inactive_mismatch==0,
                    full_logit_equivalence=len(comparisons)==1445 and all(c["passed"] for c in comparisons))
    return dict(conditions=conditions,gates=gates,historical_hash_matches=matches,
                historical_hash_total=len(rows)*len(arms)*3,
                historical_hash_exact=history_exact,historical_address_mismatch=address_mismatch,
                historical_metric_mismatches=metric_mismatches,old_prediction_mismatches=old_pred_mismatch,
                old_activity_mismatches=old_activity_mismatch,cold_base_mismatches=cold_base_mismatch,
                cold_activity_mismatches=cold_activity_mismatch,cold_inactive_mismatches=cold_inactive_mismatch,
                comparisons=comparisons,max_abs=max(c["max_abs"] for c in comparisons))
