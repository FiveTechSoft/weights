"""K1c: cumulative native symbolic memory, not a natural-language experiment."""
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
from .k1a import WRITER, trace, score, randomized_patch, sha

SUBJECTS = "abcdefghijkl"
RELATIONS = "0123456789"
VALUES = "ABCDEFGHIJ"
TEMPLATES = ("{s}{r}?", "{r}{s}?", "{s} . {r}?", "{r}-{s} .?",
             "{s}--{r}?", "{r} . {s}?", ".{s}{r}?", "-{r} {s}?",
             "{s} {r} .?", "{r}..{s}?")


def tid(m, c):
    return m.tokenizer.encode(c, add_bos=False)[0]


def construct_host():
    m = NanoWSP(seed=0)
    for name, weight in m.weights.items():
        weight.zero_()
        if "norm.weight" in name:
            weight.fill_(1)
    emb = m.weights["token_embd.weight"]
    for i,c in enumerate(SUBJECTS + RELATIONS):
        emb[tid(m,c),i] = 1
        emb[tid(m,c),22] = 1
    emb[tid(m,"?"),23] = 1
    for name in ("layers.0.attn_v.weight", "layers.0.attn_out.weight"):
        m.weights[name][:23,:23] = torch.eye(23)
    wi = m.weights["layers.1.mlp_in.weight"]
    for i in range(12):
        for j in range(10):
            row = 10*i+j
            wi[row,i] = 100
            wi[row,12+j] = 100
            wi[row,22] = -75
    head = m.weights["output.weight"]
    head[tid(m,"?"),23] = .25
    for i,c in enumerate(VALUES):
        head[tid(m,c),24+i] = 1
    # Fixed prior facts independent of all experimental assignments.
    prior, columns = compile_block(m, [("k",r,o) for r,o in zip(RELATIONS,VALUES)])
    m.weights[WRITER][:,columns] = prior.float()
    return m


def facts_for_seed(seed):
    if seed not in (0,1,2):
        raise ValueError("unregistered seed")
    return [(s,r,o) for s in SUBJECTS[:10]
            for r,o in zip(RELATIONS, sorted(VALUES, key=lambda x:
                hashlib.sha256(f"k1c:{seed}:{s}:{x}".encode()).digest()))]


def compile_block(m, facts):
    """Compile ten source records into disjoint native MLP columns."""
    if len(facts) != 10 or len({(s,r) for s,r,_ in facts}) != 10:
        raise ValueError("invalid batch")
    cols, vectors = [], []
    for s,r,o in facts:
        if s not in SUBJECTS or r not in RELATIONS or o not in VALUES:
            raise ValueError("invalid source")
        col = SUBJECTS.index(s)*10 + RELATIONS.index(r)
        k = trace(m,f"{s}{r}?")[0][-1]
        active = torch.nonzero(k,as_tuple=False).flatten().tolist()
        if active != [col] or not torch.isfinite(k).all() or k[col] <= 0:
            raise ValueError(f"non-isolated key: {s},{r}: {active}")
        if torch.count_nonzero(m.weights[WRITER][:,col]):
            raise ValueError("occupied address")
        value = m.weights["output.weight"][tid(m,o)].double()
        cols.append(col)
        vectors.append(4*value/torch.linalg.norm(value)/k[col])
    patch = torch.stack(vectors,dim=1)
    if (not torch.isfinite(patch).all() or torch.linalg.matrix_rank(patch)>10
            or torch.linalg.norm(patch)>100):
        raise ValueError("patch outside bounds")
    return patch,cols


def query_rows(facts, stage, template_count):
    truth = {(s,r):o for s,r,o in facts[:stage*10]}
    truth.update({("k",r):o for r,o in zip(RELATIONS,VALUES)})
    rows = []
    for t,template in enumerate(TEMPLATES[:template_count]):
        for i,s in enumerate(SUBJECTS):
            for r in RELATIONS:
                label = truth.get((s,r),"?")
                family = "prior" if s=="k" else "unknown" if s=="l" else (
                    "unwritten" if i>=stage else "written")
                rows.append({"prompt":template.format(s=s,r=r),"label":label,
                             "family":family,"format":t})
    if len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("duplicate prompt")
    return rows


def cold(m, path, prompt_file, initial):
    m.save_checkpoint(path)
    fingerprint = sha(path)
    stored = load_file(str(path))
    if any(not torch.equal(stored[k],v) for k,v in initial.items() if k != WRITER):
        raise ValueError("nonwriter tensor changed")
    proc = subprocess.run([sys.executable,"-m",__package__+".k1a",
                           "--score",str(path),str(prompt_file)],
                          check=True,capture_output=True,text=True)
    result = json.loads(proc.stdout)
    prompts = json.loads(prompt_file.read_text())
    if result != score(m,prompts) or sha(path) != fingerprint:
        raise ValueError("cold reload mismatch")
    if not torch.equal(stored[WRITER], m.weights[WRITER]):
        raise ValueError("writer persistence mismatch")
    return result,fingerprint


def evaluate(m, queries, predicted):
    if len(queries)!=len(predicted):
        raise ValueError("wrong number of responses")
    totals,details = {},[]
    for q,r in zip(queries,predicted):
        label = tid(m,q["label"])
        ok = r["top1"]==label
        group = q["family"] + ("_direct" if q["format"]==0 else
                                "_alternate" if q["format"]<4 else "_new")
        entry = totals.setdefault(group,{"correct":0,"total":0})
        entry["correct"] += int(ok)
        entry["total"] += 1
        details.append({**q,"label_id":label,"top1":r["top1"],"correct":ok})
    return totals,details


def group_accuracy(scores, key):
    x=scores[key]
    return x["correct"]/x["total"]


@torch.no_grad()
def pilot(seed, output):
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
    if any(not d["correct"] for d in base_details):
        raise ValueError("base prior/abstention failure")
    stages=[]
    for stage in range(1,11):
        batch=facts[(stage-1)*10:stage*10]
        m.weights[WRITER]=arms["native"].clone()
        patch,cols=compile_block(m,batch)
        wrong_facts=[(s,r,batch[(i+1)%10][2]) for i,(s,r,_) in enumerate(batch)]
        wrong,_=compile_block(m,wrong_facts)
        random=randomized_patch(patch,seed*10+stage)
        torch.testing.assert_close(torch.linalg.svdvals(patch),torch.linalg.svdvals(wrong))
        torch.testing.assert_close(torch.linalg.svdvals(patch),torch.linalg.svdvals(random))
        queries=query_rows(facts,stage,10 if stage==10 else 4)
        prompt_file=output/f"stage{stage:02d}-prompts.json"
        prompt_file.write_bytes(canonical([q["prompt"] for q in queries]))
        evidence={"stage":stage,"columns":cols,"prompt_sha256":sha(prompt_file),"arms":{}}
        untouched=[i for i in range(128) if i not in cols]
        for arm,delta in (("native",patch),("wrong",wrong),("random",random)):
            before=arms[arm].clone()
            if torch.count_nonzero(before[:,cols]):
                raise ValueError("overwriting occupied columns")
            after=before.clone()
            after[:,cols]+=delta.float()
            if not torch.equal(after[:,untouched],before[:,untouched]):
                raise ValueError("previous columns changed")
            changed=torch.nonzero((after!=before).any(dim=0),as_tuple=False).flatten().tolist()
            if changed!=cols:
                raise ValueError("wrong support")
            arms[arm]=after
            m.weights[WRITER]=after.clone()
            rows,fingerprint=cold(m,output/f"stage{stage:02d}-{arm}.safetensors",prompt_file,initial)
            scores,details=evaluate(m,queries,rows)
            evidence["arms"][arm]={"scores":scores,"rows":details,
                "checkpoint_sha256":fingerprint,"actual_norm":float(torch.linalg.norm((after-before).double())),
                "rank":int(torch.linalg.matrix_rank(delta)),"changed_columns":changed,
                "prior_columns_exact":True,"cold_reload_exact":True}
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
    report={"phase":"K1c","seed":seed,"source_sha256":digest(facts),"base_sha256":base_sha,
            "base_scores":base_scores,"base_rows":base_details,"stages":stages,
            "gate_pass":len(stages)==10 and all(x["gate_pass"] for x in stages),
            "restoration_exact":True,"gradient_steps":0,"external_lookup":False,
            "symbolic_constructed_host":True,"sealed_natural_language_scored":False,
            "torch_version":str(torch.__version__)}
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
