"""K1d: shared native decoder for distributed symbolic embedding slots."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch
from safetensors.torch import load_file

from engine.nanowsp_runtime import NanoWSP
from .compile_tables import canonical, digest
from .k1a import score, randomized_patch, sha
from .k1c import TEMPLATES, tid, evaluate, group_accuracy

SUBJECTS = "abcdefghijklmnopqrstuvwxyz"
RELATIONS = "0123456789"
VALUES = "ABCDEFGHIJ"
CODES = (0,15,1,14,2,13,3,12,4,11)
WRITER = "token_embd.weight"


def code(value):
    n = CODES[VALUES.index(value)]
    return torch.tensor([1.0 if n & (1 << j) else -1.0 for j in range(4)],
                        dtype=torch.float64)


def construct_host():
    m = NanoWSP(seed=0)
    for name,w in m.weights.items():
        w.zero_()
        if "norm.weight" in name:
            w.fill_(1)
    emb = m.weights[WRITER]
    for s in SUBJECTS:
        emb[tid(m,s),50] = 1
    for r in RELATIONS:
        emb[tid(m,r),40+int(r)] = 1
    emb[tid(m,"?"),51] = 1
    for r,o in zip(RELATIONS,VALUES):
        emb[tid(m,"y"),4*int(r):4*int(r)+4] = code(o).float()
    for name in ("layers.0.attn_v.weight","layers.0.attn_out.weight"):
        m.weights[name][:50,:50] = torch.eye(50)
    wi = m.weights["layers.1.mlp_in.weight"]
    wo = m.weights["layers.1.mlp_out.weight"]
    for r in range(10):
        for j in range(4):
            for i,sign in enumerate((1,-1)):
                row=8*r+2*j+i
                wi[row,4*r+j]=100*sign
                wi[row,40:50]=-200
                wi[row,40+r]=0
                wo[52+j,row]=.01*sign
    head=m.weights["output.weight"]
    head[tid(m,"?"),51]=.25
    for o in VALUES:
        head[tid(m,o),52:56]=code(o).float()
    return m


def facts_for_seed(seed):
    if seed not in (0,1,2):
        raise ValueError("unregistered seed")
    by_subject={s:sorted(VALUES,key=lambda o:hashlib.sha256(
        f"k1d:{seed}:{s}:{o}".encode()).digest()) for s in SUBJECTS[:24]}
    return [(s,r,by_subject[s][int(r)]) for r in RELATIONS for s in SUBJECTS[:24]]


def compile_block(m, facts):
    if len(facts)!=24 or [s for s,_,_ in facts]!=list(SUBJECTS[:24]):
        raise ValueError("invalid subjects or batch size")
    rs={r for _,r,_ in facts}
    if len(rs)!=1 or not rs.issubset(RELATIONS) or any(o not in VALUES for _,_,o in facts):
        raise ValueError("invalid relation/value")
    r=int(next(iter(rs)))
    rows=[tid(m,s) for s,_,_ in facts]
    cols=list(range(4*r,4*r+4))
    if torch.count_nonzero(m.weights[WRITER][rows][:,cols]):
        raise ValueError("occupied slot")
    patch=torch.stack([code(o) for _,_,o in facts])
    if not torch.isfinite(patch).all() or patch.square().sum()!=96 or torch.linalg.matrix_rank(patch)>4:
        raise ValueError("invalid patch")
    return patch,rows,cols


def apply_block(before, patch, rows, cols):
    rr=torch.tensor(rows)[:,None]
    cc=torch.tensor(cols)[None,:]
    if torch.count_nonzero(before[rr,cc]):
        raise ValueError("occupied slot")
    after=before.clone()
    after[rr,cc]+=patch.float()
    expected=torch.zeros_like(before,dtype=torch.bool)
    expected[rr,cc]=True
    if not torch.equal(after!=before,expected):
        raise ValueError("changed coordinates differ from declared support")
    return after


def query_rows(facts, stage, template_count):
    truth={(s,r):o for s,r,o in facts[:stage*24]}
    truth.update({("y",r):o for r,o in zip(RELATIONS,VALUES)})
    rows=[]
    for t,template in enumerate(TEMPLATES[:template_count]):
        for s in SUBJECTS:
            for r in RELATIONS:
                family="prior" if s=="y" else "unknown" if s=="z" else (
                    "unwritten" if int(r)>=stage else "written")
                rows.append({"prompt":template.format(s=s,r=r),"label":truth.get((s,r),"?"),
                             "family":family,"format":t})
    if len({q["prompt"] for q in rows})!=len(rows):
        raise ValueError("duplicate prompt")
    return rows


def cold(m,path,prompt_file,initial):
    m.save_checkpoint(path)
    fingerprint=sha(path)
    stored=load_file(str(path))
    if set(stored)!=set(initial) or any(not torch.equal(stored[k],v)
                                       for k,v in initial.items() if k!=WRITER):
        raise ValueError("nonwriter tensor changed")
    if not torch.equal(stored[WRITER],m.weights[WRITER]):
        raise ValueError("writer persistence mismatch")
    proc=subprocess.run([sys.executable,"-m",__package__+".k1a",
                         "--score",str(path),str(prompt_file)],
                        check=True,capture_output=True,text=True)
    predicted=json.loads(proc.stdout)
    if predicted!=score(m,json.loads(prompt_file.read_text())) or sha(path)!=fingerprint:
        raise ValueError("cold reload mismatch")
    return predicted,fingerprint


@torch.no_grad()
def pilot(seed,output):
    torch.set_num_threads(1)
    output.mkdir(parents=True,exist_ok=False)
    m=construct_host()
    initial={k:v.clone() for k,v in m.weights.items()}
    facts=facts_for_seed(seed)
    (output/"source.json").write_bytes(canonical(facts))
    arms={a:initial[WRITER].clone() for a in ("native","wrong","random")}
    base_queries=query_rows(facts,0,10)
    p=output/"base-prompts.json"
    p.write_bytes(canonical([q["prompt"] for q in base_queries]))
    base_rows,base_sha=cold(m,output/"base.safetensors",p,initial)
    base_scores,base_details=evaluate(m,base_queries,base_rows)
    if not all(q["correct"] for q in base_details):
        raise ValueError("base prior or abstention failed")
    stages=[]
    for stage in range(1,11):
        m.weights[WRITER]=arms["native"].clone()
        patch,rows,cols=compile_block(m,facts[(stage-1)*24:stage*24])
        wrong=-patch
        random=randomized_patch(patch,seed*10+stage)
        for control in (wrong,random):
            torch.testing.assert_close(torch.linalg.svdvals(control),torch.linalg.svdvals(patch))
        queries=query_rows(facts,stage,10 if stage==10 else 4)
        prompt_file=output/f"stage{stage:02d}-prompts.json"
        prompt_file.write_bytes(canonical([q["prompt"] for q in queries]))
        evidence={"stage":stage,"rows":rows,"columns":cols,
                  "prompt_sha256":sha(prompt_file),"arms":{}}
        for arm,delta in (("native",patch),("wrong",wrong),("random",random)):
            before=arms[arm].clone()
            after=apply_block(before,delta,rows,cols)
            arms[arm]=after
            m.weights[WRITER]=after.clone()
            predicted,fingerprint=cold(m,output/f"stage{stage:02d}-{arm}.safetensors",
                                       prompt_file,initial)
            scores,details=evaluate(m,queries,predicted)
            evidence["arms"][arm]={"scores":scores,"rows":details,
                "checkpoint_sha256":fingerprint,"actual_norm":float(torch.linalg.norm((after-before).double())),
                "rank":int(torch.linalg.matrix_rank(delta)),"changed_coordinates":96,
                "previous_bits_exact":True,"cold_reload_exact":True}
        n=evidence["arms"]["native"]["scores"]
        gates={"all_first_four":all(v["correct"]==v["total"] for k,v in n.items() if not k.endswith("_new"))}
        if stage==10:
            gates["new_formats"]=group_accuracy(n,"written_new")>=.95
            for family in ("prior","unknown"):
                entries=[v for k,v in n.items() if k.startswith(family+"_")]
                gates[family]=sum(v["correct"] for v in entries)>=95 and sum(v["total"] for v in entries)==100
            gates["advantage"]=all(group_accuracy(n,g)-group_accuracy(evidence["arms"][a]["scores"],g)>=.30
                                   for a in ("wrong","random") for g in ("written_direct","written_new"))
        evidence["gates"]=gates
        evidence["gate_pass"]=all(gates.values())
        stages.append(evidence)
        print(json.dumps({"seed":seed,"stage":stage,"scores":{a:x["scores"] for a,x in evidence["arms"].items()},
                          "gates":gates,"gate_pass":evidence["gate_pass"]},sort_keys=True),flush=True)
        if not evidence["gate_pass"]:
            break
    m.weights={k:v.clone() for k,v in initial.items()}
    if score(m,[q["prompt"] for q in base_queries])!=base_rows:
        raise ValueError("restoration mismatch")
    report={"phase":"K1d","seed":seed,"source_sha256":digest(facts),"base_sha256":base_sha,
            "base_scores":base_scores,"base_rows":base_details,"stages":stages,
            "gate_pass":len(stages)==10 and all(x["gate_pass"] for x in stages),
            "restoration_exact":True,"gradient_steps":0,"external_lookup":False,
            "symbolic_constructed_host":True,"sealed_natural_language_scored":False,
            "address_units":80,"memory_slots":260,"changed_parameters_native":96*len(stages),
            "parameter_count":m.count_parameters(),"torch_version":str(torch.__version__)}
    (output/"report.json").write_bytes(canonical(report)+b"\n")
    print(json.dumps({"seed":seed,"completed_stages":len(stages),"gate_pass":report["gate_pass"]}),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=(0,1,2),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    pilot(args.seed,args.output)


if __name__=="__main__":
    main()
