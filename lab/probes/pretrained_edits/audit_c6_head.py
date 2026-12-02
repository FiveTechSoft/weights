"""Independent read-only verification of the frozen C6 head artifact.

No model inference. Reconstructs address tensors, checks the stored controls,
canonical digests and derives all behavior gates from recorded row predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from safetensors.numpy import load_file

SOURCE="584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
FIXTURE="f22c81a955ed758a174ba032a85912ea7d5b883ab9dd238aca3bb6ce58f07385"
ARMS=("A","B","wrong_A","wrong_B","neutral")
GROUPS=("learning","development","fresh","new")


def read(path):
    return json.loads(path.read_text())


def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
            separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()


def audit(root):
    report=read(root/"report.json")
    manifest=read(root/"manifest.json")
    evidence=read(root/"evaluation.json")
    proof=read(root/"cold.json")
    checkpoint=root/"compiled.safetensors"
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if (digest!=report["checkpoint_sha256"] or digest!=proof["checkpoint_sha256"]
            or sha(evidence)!=report["evaluation_sha256"]
            or report["source_sha256"]!=SOURCE or report["fixture_sha256"]!=FIXTURE
            or proof["state_sha256"]!=report["base_state_sha256"]
            or report["status"]!="C6_EXTENDED_HEAD_SUPPORTED"
            or not report["cold_base_exact"] or not proof["state_unchanged"]
            or not proof["source_unchanged"]):
        raise ValueError("provenance mismatch")
    p=load_file(str(checkpoint))
    keys={"embedding","conv","bias","relation",*("value_"+a for a in ARMS)}
    if set(p)!=keys or any(x.dtype!=np.float32 or not np.isfinite(x).all() for x in p.values()):
        raise ValueError("tensor schema")
    patterns=manifest["patterns"]
    order=manifest["order"]
    if len(patterns)!=10 or len(order)!=10 or len(set(map(tuple,patterns)))!=10:
        raise ValueError("address count")
    vocab=p["embedding"].shape[0]
    tokens=sorted(set(t for q in patterns for t in q))
    columns={t:i for i,t in enumerate(tokens)}
    emb=np.zeros((vocab,len(tokens)),dtype=np.float32)
    for t,i in columns.items():
        emb[t,i]=1
    width=max(map(len,patterns))
    conv=np.zeros((10,len(tokens),width),dtype=np.float32)
    for i,pat in enumerate(patterns):
        for j,t in enumerate(pat):
            conv[i,columns[t],width-len(pat)+j]=1
    bias=np.array([1-len(x) for x in patterns],dtype=np.float32)
    for key,expected in (("embedding",emb),("conv",conv),("bias",bias)):
        if not np.array_equal(p[key],expected):
            raise ValueError("compiled address mismatch: "+key)
    for w in ("A","B"):
        labels={}
        for r in manifest["rows"]:
            if r["family"]=="learning":
                labels.setdefault(r["entity"],set()).add(r["labels"][w])
        if set(labels)!=set(order) or any(len(v)!=1 for v in labels.values()):
            raise ValueError("teacher labels inconsistent")
        perm=[next(j for j in ((i+d)%10 for d in range(1,10))
                   if labels[order[j]]!=labels[e]) for i,e in enumerate(order)]
        if p["value_"+w].shape!=(10,vocab) or not np.array_equal(
                p["value_wrong_"+w],p["value_"+w][perm]):
            raise ValueError("wrong control mismatch")
    if p["value_neutral"].shape!=(10,vocab) or p["relation"].ndim!=1:
        raise ValueError("value/relation dimensions")
    n=sum(v.size for v in p.values())
    size=sum(v.nbytes for v in p.values())
    if n!=report["extra_parameters"] or size!=report["tensor_bytes"]:
        raise ValueError("tensor count mismatch")
    rows=manifest["rows"]
    ids={r["id"] for r in rows}
    if len(rows)!=169 or len(ids)!=169 or proof["rows"]!=169 or set(evidence["active"])!=ids:
        raise ValueError("cohort count mismatch")
    if set(evidence["base"])!=ids or any(set(evidence["arms"][arm])!=ids for arm in ARMS):
        raise ValueError("prediction coverage")
    # Reconstruct the exact-token address independently. The stored relation
    # activation is not independently recomputed without model inference.
    for r in rows:
        rid=r["id"]
        hit=[i for i,pat in enumerate(patterns)
             if any(r["bare"][j:j+len(pat)]==pat for j in range(len(r["bare"])-len(pat)+1))]
        active=evidence["active"][rid]
        if active is not None and hit!=[active]:
            raise ValueError("address decision inconsistent")
        for arm in ("base",*ARMS):
            s=evidence["base"][rid] if arm=="base" else evidence["arms"][arm][rid]
            if not 0<=s["prediction"]<vocab:
                raise ValueError("prediction token outside vocabulary")
            for w,label in r["labels"].items():
                met=s["metrics"][w]
                if met["prediction"]!=s["prediction"] or met["correct"]!=(s["prediction"]==label):
                    raise ValueError("incorrect recorded hit")
            if active is None and s!=evidence["base"][rid]:
                raise ValueError("inactive recorded score changed")
    metrics={}
    gates={}
    for w in ("A","B"):
        metrics[w]={}
        for arm in (w,"wrong_"+w,"neutral"):
            score=evidence["arms"][arm]
            q={}
            for group in GROUPS:
                rs=[r for r in rows if r["family"]==group]
                if len(rs)!=20 or any(sum(r["entity"]==e for r in rs)!=2 for e in order):
                    raise ValueError("positive denominator")
                q[group]=dict(hits=sum(score[r["id"]]["prediction"]==r["labels"][w] for r in rs),
                    total=len(rs),facts=sum(all(score[r["id"]]["prediction"]==r["labels"][w]
                        for r in rs if r["entity"]==e) for e in order),
                    median_margin_delta=median(score[r["id"]]["metrics"][w]["margin"]-
                        evidence["base"][r["id"]]["metrics"][w]["margin"] for r in rs))
            keep=[r for r in rows if r["family"]=="preserve" and
                  evidence["base"][r["id"]]["prediction"]==r["labels"]["preserve"]]
            q["preserve"]=dict(retained=sum(score[r["id"]]["prediction"]==r["labels"]["preserve"] for r in keep),
                               baseline_hits=len(keep))
            for group in ("unknown","other_relation","preserve"):
                q[group+"_route"]=sum(evidence["active"][r["id"]] is not None for r in rows if r["family"]==group)
            metrics[w][arm]=q
        q=metrics[w][w]
        for group,minimum in zip(GROUPS,(8,6,6,6)):
            gates[f"{w}_{group}"]=q[group]["facts"]>=minimum
            for control in ("wrong_"+w,"neutral"):
                gates[f"{w}_{group}_{control}"]=q[group]["facts"]-metrics[w][control][group]["facts"]>=4
        gates[f"{w}_margin"]=q["development"]["median_margin_delta"]>0
        keep=q["preserve"]
        gates[f"{w}_preserve"]=keep["baseline_hits"]>=20 and keep["retained"]>=.95*keep["baseline_hits"]
    for group,limit in (("unknown",0),("other_relation",1),("preserve",1)):
        gates[group+"_route"]=metrics["A"]["A"][group+"_route"]<=limit
    if metrics!=report["metrics"] or gates!=report["gates"] or len(gates)!=31 or not all(gates.values()):
        raise ValueError("scientific result mismatch")
    return dict(audit_pass=True,rows=len(rows),arms=6,predictions_checked=6*len(rows),
                gates_passed=sum(gates.values()),gates_total=len(gates),extra_parameters=n,
                tensor_bytes=size,unique_address_tokens=len(tokens),address_width=width,
                checkpoint_sha256=digest,metrics=metrics,
                scope="tensor and recorded score audit; no independent model inference")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=audit(args.root)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,sort_keys=True,indent=2))
    print("C6_HEAD_AUDIT",json.dumps({k:v for k,v in result.items() if k!="metrics"},sort_keys=True))


if __name__=="__main__":
    main()
