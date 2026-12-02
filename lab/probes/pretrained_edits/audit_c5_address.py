"""Read-only post-hoc audit of the frozen C5 Address artifact; never refit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ENTITIES=("Zavrenok","Telmavix","Rulzenap","Kovmirel","Fensudak",
          "Javtorek","Mivralun","Deksorin","Pelnuvak","Wexdarim")
# Fixed order copied from the frozen original FACTS fixture, independent of scores.
def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                        separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()


def audit(root):
    report=json.loads((root/"report.json").read_text())
    evidence=json.loads((root/"evaluation.json").read_text())
    if report["status"]!="C5_ADDRESS_NOT_SUPPORTED":
        raise ValueError("unexpected source status")
    if canonical_sha(evidence)!=report["evaluation_sha256"]:
        raise ValueError("evaluation digest mismatch")
    entities=list(ENTITIES)
    thresholds=report["subject_thresholds"]
    if len(entities)!=10 or len(thresholds)!=10:
        raise ValueError("unexpected address dimensions")
    routes=evidence["routing"]
    if len(routes)!=109:
        raise ValueError("route count")
    result={}
    for name in ("learning","development"):
        templates=("L1","L2") if name=="learning" else ("D1","D2")
        selected=[]
        # The original fixture IDs are joined by entity and template; verify the
        # exact key format rather than guessing from predicted labels.
        for e in entities:
            for t in templates:
                rid=f"{e}-{t}"
                if rid not in routes:
                    raise ValueError("missing fixture row: "+rid)
                selected.append((rid,entities.index(e)))
        rows=[]
        for rid,gold in selected:
            x=routes[rid]
            scores=x["scores"]
            order=sorted(range(10),key=lambda i:(-scores[i],i))
            i,j=order[:2]
            margin=scores[i]-scores[j]
            if i!=x["top"] or not math.isclose(margin,x["margin"],abs_tol=1e-12):
                raise ValueError("top/margin mismatch")
            failures=[p for p,failed in (
                ("threshold",scores[i]<thresholds[i]),
                ("margin",margin<.02),
                ("relation",x["relation"]<=0)) if failed]
            expected=None if failures else i
            if expected!=x["selected"]:
                raise ValueError("route decision mismatch")
            rows.append(dict(id=rid,top_correct=i==gold,accepted=expected is not None,
                             correct=expected==gold,failures=failures,
                             threshold_gap=scores[i]-thresholds[i],margin=margin,relation=x["relation"]))
        counts=dict(total=len(rows),routed=sum(x["accepted"] for x in rows),
                    correct=sum(x["correct"] for x in rows))
        if counts!=report["route_counts"][name]:
            raise ValueError("aggregate routing mismatch")
        result[name]=dict(**counts,top_correct=sum(x["top_correct"] for x in rows),
            failures={k:sum(k in x["failures"] for x in rows) for k in ("threshold","margin","relation")},
            exclusive_failures={k:sum(x["failures"]==[k] for x in rows) for k in ("threshold","margin","relation")},
            median_margin=median(x["margin"] for x in rows),
            median_threshold_gap=median(x["threshold_gap"] for x in rows),
            rows=rows)
    # Recompute the routing decision on every row (including negatives).
    for rid,x in routes.items():
        scores=x["scores"]
        if len(scores)!=10 or not all(math.isfinite(z) for z in [*scores,x["relation"]]):
            raise ValueError("nonfinite or malformed score")
        i,j=sorted(range(10),key=lambda k:(-scores[k],k))[:2]
        expected=i if scores[i]>=thresholds[i] and scores[i]-scores[j]>=.02 and x["relation"]>0 else None
        if expected!=x["selected"]:
            raise ValueError("route decision mismatch: "+rid)
    result["all_routes_checked"]=len(routes)
    result["source_status"]=report["status"]
    result["audit_scope"]="decision replay only; no refit, no inference, no new scientific gate"
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=audit(a.root)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,sort_keys=True,indent=2))
    print("C5_ADDRESS_AUDIT",json.dumps({k:{p:v for p,v in x.items() if p!="rows"} if isinstance(x,dict) else x for k,x in result.items()},sort_keys=True))


if __name__=="__main__":
    main()
