"""Verify 30->40 actual compiled memory with frozen controls and cold reload."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import shutil
import subprocess
import sys

import torch
from safetensors.torch import load_file, save_file

from engine import compact_memory_compile as c
from engine.compact_memory import SOURCE_SHA, VOCAB, HIDDEN
from engine.compiled_memory import CompiledMemory, sha_file
from engine.repair_patch import model_id
from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_c7_compact as small

FRESH=("What is the catalogued color of {entity}? It is","The color documented for {entity} is")
NEG=("The recorded weight of {entity} is","The shape documented for {entity} is")
UNKNOWN=("Aldovrex","Nivarek","Uldemor","Jaxvorel","Yervonak",
         "Dolvexir","Melvukar","Frandovel","Zerpolak","Wenduril")
FIXTURE=Path(__file__).with_name("compile_memory_40_fixture.json")


def read(path):
    return json.loads(path.read_text())


def digest(t):
    return m.tensor_sha(t)


@torch.inference_mode()
def cold(out):
    m.setup()
    binding=read(out/"binding.json")
    root,_,model=small.load_base()
    state=m.state_hash(model)
    if state!=binding["base_state_sha256"]:
        raise ValueError("cold base state mismatch")
    memories={}
    for arm in ("old","new","wrong"):
        memories[arm]=CompiledMemory.load(out/(arm+".safetensors"),
            expected_sha256=binding[arm],vocab_size=VOCAB,hidden_size=HIDDEN,
            expected_source_sha256=SOURCE_SHA,actual_source_sha256=model_id(root))
    queries=read(out/"queries.json")
    colors=read(out/"color_tokens.json")
    records=[]
    for ids in queries:
        x,rel,base,_=small.features(model,ids)
        row={}
        outputs={"base":(base,None)}
        for arm,mem in memories.items():
            score,act=mem.apply(x,rel,base,model.lm_head.weight)
            if float(act.sum()) not in (0.,1.):
                raise ValueError("ambiguous address")
            outputs[arm]=(score,int(act.argmax()) if act.any() else None)
        for arm,(value,active) in outputs.items():
            logits=value[0]
            vals={}
            for t in colors:
                copy=logits.clone()
                copy[t]=-torch.inf
                vals[str(t)]=float(logits[t]-copy.max())
            row[arm]=dict(active=active,top=int(logits.argmax()),sha256=digest(logits),margins=vals)
        records.append(row)
    if m.state_hash(model)!=state or model_id(root)!=SOURCE_SHA:
        raise RuntimeError("cold base changed")
    if any(sha_file(out/(arm+".safetensors"))!=binding[arm] for arm in memories):
        raise RuntimeError("cold memory changed")
    m.write(out/"cold.json",dict(records=records,base_state_sha256=state,source_unchanged=True))
    print("COMPILE_MEMORY_COLD",len(records),flush=True)


def metric(rows,records,family,arm):
    items=[(r,p) for r,p in zip(rows,records,strict=True) if r["family"]==family]
    if len(items)!=20 or len({r["entity"] for r,_ in items})!=10:
        raise ValueError("new cohort denominator")
    hits=[(r["entity"],p[arm]["top"]==r["label"]) for r,p in items]
    margins=[p[arm]["margins"][str(r["label"])]-p["base"]["margins"][str(r["label"])] for r,p in items]
    return dict(hits=sum(v for _,v in hits),strict_facts=sum(all(v for e,v in hits if e==name)
        for name in {e for e,_ in hits}),median_margin_delta=statistics.median(margins))


def run(prior,out):
    m.setup()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",architecture_extension=True,base_weights_edited=False)
    try:
        archived=read(prior/"report.json")
        old=prior/"compact_A.safetensors"
        spec,_=c.read_spec(FIXTURE)
        if (archived["status"]!="COMPACT30_PORTABLE_SUPPORTED"
                or archived["historical_strict_status"]!="COMPACT30_SUPPORTED"
                or archived["single_sha256"]!=spec["memory_sha256"]
                or sha_file(old)!=spec["memory_sha256"]
                or len(archived["portable_audit"]["gates"])!=54
                or not all(archived["portable_audit"]["gates"].values())):
            raise ValueError("unsupported prior")
        root,tok,model=small.load_base()
        state=m.state_hash(model)
        del model
        gc.collect()
        original=read(prior/"unlabeled.json")
        if len(original)!=289:
            raise ValueError("original cohort count")
        # Freeze the candidate using only the two learning traces per fact.
        compiled=c.compile_memory(root,old,FIXTURE,out/"candidate")
        if compiled["old_facts"]!=30 or compiled["total_facts"]!=40 or compiled["base_state_sha256"]!=state:
            raise ValueError("compiled dimensions or source")
        candidate=load_file(str(out/"candidate"/"compact_A.safetensors"),device="cpu")
        prior_tensors=load_file(str(old),device="cpu")
        if (not torch.equal(candidate["hidden_A"][:30],prior_tensors["hidden_A"])
                or not torch.equal(candidate["relation"],prior_tensors["relation"])):
            raise ValueError("old tensors changed")
        wrong={k:v.clone() for k,v in candidate.items()}
        facts=spec["facts"]
        if any(facts[i]["color"]==facts[(i+1)%10]["color"] for i in range(10)):
            raise ValueError("wrong permutation label collision")
        wrong["hidden_A"][30:]=candidate["hidden_A"][[30+(i+1)%10 for i in range(10)]]
        shutil.copyfile(old,out/"old.safetensors")
        shutil.copyfile(out/"candidate"/"compact_A.safetensors",out/"new.safetensors")
        save_file(wrong,str(out/"wrong.safetensors"))
        if sha_file(out/"old.safetensors")!=sha_file(old) or sha_file(out/"new.safetensors")!=compiled["memory_sha256"]:
            raise ValueError("checkpoint copy changed")
        binding={a:sha_file(out/(a+".safetensors")) for a in ("old","new","wrong")}
        binding["base_state_sha256"]=state
        m.write(out/"binding.json",binding)
        # Now assemble heldout queries; the cold process gets no targets or teacher text.
        rows=[dict(family="old",bare=ids) for ids in original]
        patterns=c.patterns_of(candidate)
        colors=set()
        for i,f in enumerate(facts):
            for family,templates in (("learning",c.FIT),("fresh",FRESH),("other_relation",NEG)):
                for t in templates:
                    q=t.format(entity=f["entity"])
                    ids=tok.encode("\n"+q,add_special_tokens=False)
                    if [j for j,p in enumerate(patterns) if c.contains(ids,p)]!=[30+i]:
                        raise ValueError("new heldout address mismatch")
                    row=dict(family=family,entity=f["entity"],bare=ids,index=30+i)
                    if family!="other_relation":
                        full=tok.encode("\n"+q+" "+f["color"],add_special_tokens=False)
                        if len(full)!=len(ids)+1 or full[:-1]!=ids:
                            raise ValueError("heldout label boundary")
                        row["label"]=full[-1]
                        colors.add(full[-1])
                    rows.append(row)
        for name in UNKNOWN:
            ids=tok.encode("\n"+c.FIT[0].format(entity=name),add_special_tokens=False)
            if any(c.contains(ids,p) for p in patterns):
                raise ValueError("unknown address collision")
            rows.append(dict(family="unknown",entity=name,bare=ids))
        if len(rows)!=359 or len({tuple(r["bare"]) for r in rows})!=359 or len(colors)!=5:
            raise ValueError("frozen cohort overlap")
        m.write(out/"queries.json",[r["bare"] for r in rows])
        m.write(out/"color_tokens.json",sorted(colors))
        subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.verify_compile_memory_40",
                        "--cold",str(out)],check=True)
        proof=read(out/"cold.json")
        records=proof["records"]
        if len(records)!=359 or proof["base_state_sha256"]!=state or not proof["source_unchanged"]:
            raise ValueError("cold provenance")
        old_exact=sum(p["old"]["sha256"]==p["new"]["sha256"]==p["wrong"]["sha256"]
                       and p["old"]["active"]==p["new"]["active"]==p["wrong"]["active"]
                       for r,p in zip(rows,records,strict=True) if r["family"]=="old")
        negatives=sum(all(p[a]["active"] is None and p[a]["sha256"]==p["base"]["sha256"]
                         for a in ("old","new","wrong")) for r,p in zip(rows,records,strict=True)
                      if r["family"] in ("unknown","other_relation"))
        metrics={arm:{f:metric(rows,records,f,arm) for f in ("learning","fresh")}
                 for arm in ("base","new","wrong")}
        gates=dict(old_exact=old_exact==289,negatives_exact=negatives==30)
        for f,threshold in (("learning",8),("fresh",6)):
            n=metrics["new"][f]["strict_facts"]
            gates[f+"_minimum"]=n>=threshold
            for arm in ("base","wrong"):
                gates[f+"_over_"+arm]=n-metrics[arm][f]["strict_facts"]>=4
        gates["fresh_margin"]=metrics["new"]["fresh"]["median_margin_delta"]>0
        if sha_file(old)!=spec["memory_sha256"] or model_id(root)!=SOURCE_SHA:
            raise RuntimeError("original source changed")
        report.update(status="COMPILE_MEMORY_40_SUPPORTED" if all(gates.values()) else "COMPILE_MEMORY_40_NOT_SUPPORTED",
                      rows=359,old_exact=old_exact,negatives_exact=negatives,metrics=metrics,gates=gates,
                      compiler=compiled,base_state_sha256=state,source_unchanged=True)
        m.write(out/"evaluation.json",dict(rows=rows,records=records))
        m.write(out/"report.json",report)
        print("COMPILE_MEMORY_40_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        m.write(out/"report.json",report)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prior",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cold",type=Path)
    a=p.parse_args()
    if a.cold:
        cold(a.cold)
    elif a.prior and a.out:
        run(a.prior.resolve(),a.out.resolve())
    else:
        p.error("provide --cold or --prior and --out")
