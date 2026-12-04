"""Independent offline audit of K1c/K1d evidence archives.

Does not import the experimental runners or execute inference. Verifies source,
row identities/labels and counts, checkpoint hashes, exact changed supports,
native stored values, and matched control norms. Inference replay is checked
by the original runners, not by this auditor.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

TEMPLATES = ("{s}{r}?", "{r}{s}?", "{s} . {r}?", "{r}-{s} .?",
             "{s}--{r}?", "{r} . {s}?", ".{s}{r}?", "-{r} {s}?",
             "{s} {r} .?", "{r}..{s}?")
VALUES = "ABCDEFGHIJ"
RELATIONS = "0123456789"
CODES = (0,15,1,14,2,13,3,12,4,11)
ARMS = ("native","wrong","random")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                    ensure_ascii=True).encode("ascii")).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def token(c):
    return ord(c)-28


def setup(phase,seed):
    if phase=="K1c":
        subjects="abcdefghijkl"
        learned=subjects[:10]
        perm={s:sorted(VALUES,key=lambda o:hashlib.sha256(
            f"k1c:{seed}:{s}:{o}".encode()).digest()) for s in learned}
        source=[[s,r,perm[s][int(r)]] for s in learned for r in RELATIONS]
        return subjects,source,10,"layers.1.mlp_out.weight"
    subjects="abcdefghijklmnopqrstuvwxyz"
    learned=subjects[:24]
    perm={s:sorted(VALUES,key=lambda o:hashlib.sha256(
        f"k1d:{seed}:{s}:{o}".encode()).digest()) for s in learned}
    source=[[s,r,perm[s][int(r)]] for r in RELATIONS for s in learned]
    return subjects,source,24,"token_embd.weight"


def expected_rows(phase,subjects,source,stage,count,batch_size):
    truth={(s,r):o for s,r,o in source[:stage*batch_size]}
    truth.update({(subjects[-2],r):o for r,o in zip(RELATIONS,VALUES)})
    rows=[]
    for f,template in enumerate(TEMPLATES[:count]):
        for i,s in enumerate(subjects):
            for r in RELATIONS:
                family=("prior" if s==subjects[-2] else "unknown" if s==subjects[-1]
                        else "written" if (s,r) in truth else "unwritten")
                rows.append(dict(prompt=template.format(s=s,r=r),
                                 label=truth.get((s,r),"?"),family=family,format=f))
    return rows


def audit_rows(actual,expected,claimed):
    require(len(actual)==len(expected),"row count")
    totals,correct=Counter(),Counter()
    for a,e in zip(actual,expected):
        require(all(a[k]==v for k,v in e.items()),"prompt/label/family mismatch")
        require(a["label_id"]==token(e["label"]),"label token mismatch")
        require(type(a["top1"]) is int and 0<=a["top1"]<100,"invalid top1")
        ok=a["top1"]==a["label_id"]
        require(a["correct"] is ok,"incorrect correct flag")
        group=e["family"]+("_direct" if e["format"]==0 else
                          "_alternate" if e["format"]<4 else "_new")
        totals[group]+=1
        correct[group]+=int(ok)
    scores={g:{"correct":correct[g],"total":n} for g,n in totals.items()}
    require(scores==claimed,"aggregate mismatch")
    return scores


def bit_equal(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def checkpoint(path,fingerprint,base=None,writer=None):
    require(sha(path)==fingerprint,f"checkpoint hash mismatch: {path}")
    tensors=load_file(str(path))
    require(all(v.dtype==np.float32 and np.isfinite(v).all() for v in tensors.values()),
            "nonfinite or unexpected dtype")
    if base is not None:
        require(set(tensors)==set(base),"tensor keys")
        for k,v in tensors.items():
            require(v.shape==base[k].shape,"tensor shape")
            if k!=writer:
                require(bit_equal(v,base[k]),f"nonwriter changed: {k}")
    return tensors


def audit_delta(phase,before,after,batch,arm,claimed):
    changed=before.view(np.uint32)!=after.view(np.uint32)
    expected=np.zeros_like(changed)
    if phase=="K1c":
        cols=[10*(ord(s)-97)+int(r) for s,r,_ in batch]
        require(claimed["changed_columns"]==cols,"reported columns")
        require(np.flatnonzero(changed.any(axis=0)).tolist()==cols,"changed column support")
        expected[:,cols]=True
        require(not np.count_nonzero(before[:,cols]),"occupied column")
        if arm=="native":
            for col,(_,_,o) in zip(cols,batch):
                nz=np.flatnonzero(after[:,col])
                require(nz.tolist()==[24+VALUES.index(o)] and after[nz[0],col]>0,
                        "native value row")
    else:
        rr=[token(s) for s,_,_ in batch]
        r=int(batch[0][1])
        cc=list(range(4*r,4*r+4))
        expected[np.ix_(rr,cc)]=True
        require(np.array_equal(expected,changed),"changed embedding support")
        require(not np.count_nonzero(before[np.ix_(rr,cc)]),"occupied embedding slot")
        require(claimed["changed_coordinates"]==96,"reported coordinates")
        if arm=="native":
            for row,(_,_,o) in zip(rr,batch):
                n=CODES[VALUES.index(o)]
                wanted=[1 if n&(1<<i) else -1 for i in range(4)]
                require(after[row,cc].tolist()==wanted,"native code mismatch")
    require(not (changed & ~expected).any(),"prior/outside coordinates changed")
    delta=after.astype(np.float64)-before.astype(np.float64)
    norm=float(np.linalg.norm(delta))
    rank=int(np.linalg.matrix_rank(delta))
    require(np.isclose(norm,claimed["actual_norm"],rtol=1e-8,atol=1e-10),"norm mismatch")
    require(rank==claimed["rank"],"rank mismatch")
    require(claimed["cold_reload_exact"] is True,"missing runner reload assertion")
    return norm,np.linalg.svd(delta,compute_uv=False),int(changed.sum())


def audit(path,phase,seed):
    subjects,source,batch_size,writer=setup(phase,seed)
    report=read(path/"report.json")
    require(report["phase"]==phase and report["seed"]==seed,"phase/seed mismatch")
    require(read(path/"source.json")==source,"source differs from independent generator")
    require(report["source_sha256"]==canonical_sha(source),"source hash mismatch")
    base=checkpoint(path/"base.safetensors",report["base_sha256"])
    require(writer in base,"missing writer")
    before={a:base[writer] for a in ARMS}
    base_expected=expected_rows(phase,subjects,source,0,10,batch_size)
    require(read(path/"base-prompts.json")==[r["prompt"] for r in base_expected],"base prompts")
    base_scores=audit_rows(report["base_rows"],base_expected,report["base_scores"])
    require(all(v["correct"]==v["total"] for v in base_scores.values()),"base gate")
    require(len(report["stages"])==10,"incomplete stages")
    total_changed=0
    audited=0
    for stage,e in enumerate(report["stages"],1):
        require(e["stage"]==stage,"stage order")
        queries=expected_rows(phase,subjects,source,stage,10 if stage==10 else 4,batch_size)
        p=path/f"stage{stage:02d}-prompts.json"
        require(sha(p)==e["prompt_sha256"] and read(p)==[q["prompt"] for q in queries],
                "prompt mismatch")
        batch=source[(stage-1)*batch_size:stage*batch_size]
        measurements={}
        scores={}
        for arm in ARMS:
            a=e["arms"][arm]
            tensors=checkpoint(path/f"stage{stage:02d}-{arm}.safetensors",
                               a["checkpoint_sha256"],base,writer)
            measurements[arm]=audit_delta(phase,before[arm],tensors[writer],batch,arm,a)
            before[arm]=tensors[writer]
            scores[arm]=audit_rows(a["rows"],queries,a["scores"])
            audited+=len(queries)
        for arm in ("wrong","random"):
            require(np.allclose(measurements["native"][1],measurements[arm][1],
                                rtol=1e-6,atol=1e-8),"control spectrum mismatch")
        total_changed+=measurements["native"][2]
        n=scores["native"]
        gates={"all_first_four":all(v["correct"]==v["total"]
                                   for k,v in n.items() if not k.endswith("_new"))}
        if stage==10:
            def acc(s,k):
                return s[k]["correct"]/s[k]["total"]
            gates["new_formats"]=acc(n,"written_new")>=.95
            for f in ("prior","unknown"):
                entries=[v for k,v in n.items() if k.startswith(f+"_")]
                gates[f]=sum(v["correct"] for v in entries)>=95 and sum(v["total"] for v in entries)==100
            gates["advantage"]=all(acc(n,g)-acc(scores[a],g)>=.30
                                   for a in ("wrong","random") for g in ("written_direct","written_new"))
        require(e["gates"]==gates and e["gate_pass"]==all(gates.values()) and all(gates.values()),
                "stage gates differ or fail")
    require(report["gate_pass"] is True and report["restoration_exact"] is True,"report gate/rollback")
    require(report["gradient_steps"]==0 and report["external_lookup"] is False,"report scope")
    return {"phase":phase,"seed":seed,"checkpoints":31,"audited_stage_rows":audited,
            "audited_base_rows":len(base_expected),"native_changed_coordinates":total_changed,
            "final_scores":scores,"audit_pass":True,"independent_inference":False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("K1c","K1d"),required=True)
    parser.add_argument("--seed",type=int,choices=(0,1,2),required=True)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.directory,args.phase,args.seed),sort_keys=True))


if __name__=="__main__":
    main()
