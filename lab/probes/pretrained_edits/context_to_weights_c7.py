"""C7: cumulative extension of the actual C6 compiled tensor head; no relation refit."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from lab.probes.pretrained_edits import context_to_weights as m
from lab.probes.pretrained_edits import context_to_weights_a3 as a
from lab.probes.pretrained_edits import context_to_weights_c3 as c3
from lab.probes.pretrained_edits import context_to_weights_c6_head as h

NAMES=("Narvethil","Bolkurex","Xandemir","Jorvelak","Prisnatek","Lurvamet",
       "Heskorin","Dalmurek","Kestavon","Vornelix","Qelmavot","Surnedax",
       "Brivonek","Faldurev","Gremalix","Harnovet","Weskular","Zintarev",
       "Porthalun","Mirkendax")
FRESH=("What is the catalogued color of {entity}? It is","The color documented for {entity} is")
NEG=("The recorded weight of {entity} is","The shape documented for {entity} is")


def read(path):
    return json.loads(path.read_text())


def exact_pattern(tok,e):
    text="The registered color of "+e
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    indices=[i for i,(l,r) in enumerate(enc["offset_mapping"]) if l<len(text) and r>len(text)-len(e)]
    if not indices or indices!=list(range(indices[0],indices[-1]+1)):
        raise ValueError("source address span")
    return [enc["input_ids"][i] for i in indices]


def rows_new(tok):
    rows=[]
    for i,e in enumerate(NAMES):
        values=dict(A=m.COLORS[i%5],B=m.COLORS[(i+1)%5])
        for family,templates in (("learning",(m.TEMPLATES["L1"],m.TEMPLATES["L2"])),
                                ("fresh",FRESH),("other_relation",NEG)):
            for j,t in enumerate(templates):
                q=t.format(entity=e)
                ids=m.encode(tok,"\n"+q)
                labels={}
                teacher={}
                if family!="other_relation":
                    for w,value in values.items():
                        full=m.encode(tok,"\n"+q+" "+value)
                        if len(full)!=len(ids)+1 or full[:-1]!=ids:
                            raise ValueError("new answer boundary")
                        labels[w]=full[-1]
                    if family=="learning":
                        for w,value in (*values.items(),("neutral","unknown")):
                            teacher[w]=m.encode(tok,m.prefix(e,value)+q)
                rows.append(dict(id=f"c7-{i}-{family}-{j}",entity=e,batch=i//10+1,
                                 family=family,bare=ids,labels=labels,teacher=teacher))
    return rows


def extend(old,patterns,new_values,vocab):
    p=h.compile_address(patterns,vocab)
    p["relation"]=old["relation"].clone()
    for arm in h.ARMS:
        key="value_"+arm
        p[key]=torch.cat((old[key],new_values[key]),dim=0).contiguous()
        if not torch.equal(p[key][:len(old[key])],old[key]):
            raise RuntimeError("old value row changed")
    if not torch.equal(p["relation"],old["relation"]):
        raise RuntimeError("relation changed")
    return p


def check_patterns(patterns):
    for i,p in enumerate(patterns):
        for j,q in enumerate(patterns):
            if i!=j and any(p[k:k+len(q)]==q for k in range(len(p)-len(q)+1)):
                raise ValueError("address pattern collision")


def self_test():
    p=h.compile_address([[1,2]],8)
    p["relation"]=torch.ones(2)
    for arm in h.ARMS:
        p["value_"+arm]=torch.ones(1,3)
    q=extend(p,[[1,2],[3,4]],{"value_"+a:torch.zeros(1,3) for a in h.ARMS},8)
    assert torch.equal(h.address(torch.tensor([[1,2]]),q),torch.tensor([[1.,0.]]))
    assert torch.equal(h.address(torch.tensor([[3,4]]),q),torch.tensor([[0.,1.]]))
    assert torch.equal(q["relation"],p["relation"])
    try:
        check_patterns([[1,2],[2]])
    except ValueError:
        pass
    else:
        raise AssertionError("collision accepted")
    print("C2W_C7_SELF_TEST PASS")


def evaluate_batch(rows,raw,indices,batch,w):
    out={}
    for arm in (w,"wrong_"+w,"neutral"):
        out[arm]={}
        for family in ("learning","fresh"):
            rr=[r for r in rows if r.get("batch")==batch and r["family"]==family]
            flags=[]
            margins=[]
            for r in rr:
                i=indices[r["id"]]
                s=m.metrics(raw[arm][i],r["labels"][w])
                base=m.metrics(raw["base"][i],r["labels"][w])
                flags.append((r["entity"],s["correct"]))
                margins.append(s["margin"]-base["margin"])
            if len(flags)!=20:
                raise ValueError("batch denominator")
            out[arm][family]=dict(hits=sum(v for _,v in flags),
                facts=sum(all(v for e,v in flags if e==name) for name in set(e for e,_ in flags)),
                median_margin_delta=float(np.median(margins)))
    return out


def run(prior,output):
    from safetensors.torch import load_file,save_file
    from engine.repair_patch import model_id
    m.setup()
    output.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="c2w-c7-cumulative-head",status="INCONCLUSIVE",architecture_extension=True,
                base_weights_edited=False,external_cache=False,external_router=False,gradient_steps=0,
                relation_refit=False,stages=[])
    try:
        old_report=read(prior/"report.json")
        old_manifest=read(prior/"manifest.json")
        old_evidence=read(prior/"evaluation.json")
        if (old_report["status"]!="C6_EXTENDED_HEAD_SUPPORTED" or len(old_report["gates"])!=31
                or not all(old_report["gates"].values()) or old_report["source_sha256"]!=m.MODEL_SHA
                or old_report["fixture_sha256"]!=a.FIXTURE_SHA
                or h.sha_file(prior/"compiled.safetensors")!=old_report["checkpoint_sha256"]
                or m.sha(old_evidence)!=old_report["evaluation_sha256"]):
            raise ValueError("C6 artifact audit failed")
        p=load_file(str(prior/"compiled.safetensors"),device="cpu")
        root,tok,model=h.load_base()
        state=m.state_hash(model)
        if state!=old_report["base_state_sha256"] or m.sha(m.fixture(tok))!=a.FIXTURE_SHA:
            raise ValueError("base provenance")
        old_rows=old_manifest["rows"]
        if len(old_rows)!=169:
            raise ValueError("old cohort")
        new=rows_new(tok)
        rows=old_rows+new
        if len(rows)!=289 or len({tuple(r["bare"]) for r in rows})!=289 or len({r["id"] for r in rows})!=289:
            raise ValueError("cohort overlap")
        patterns=old_manifest["patterns"]+[exact_pattern(tok,e) for e in NAMES]
        check_patterns(patterns)
        all_addresses=h.compile_address(patterns,model.config.vocab_size)
        # Lexical address audit before any teacher inference.
        for r in rows:
            found=h.address(torch.tensor([r["bare"]]),all_addresses)[0]
            if r.get("batch"):
                expected=10+NAMES.index(r["entity"])
                if found.sum()!=1 or int(found.argmax())!=expected:
                    raise ValueError("new address token boundary")
            elif found[10:].any():
                raise ValueError("new address collides with old cohort")
        additions=[]
        for batch in (1,2):
            vals={w:[] for w in ("A","B","neutral")}
            names=NAMES[(batch-1)*10:batch*10]
            for e in names:
                rr=[r for r in new if r["entity"]==e and r["family"]=="learning"]
                if len(rr)!=2:
                    raise ValueError("teacher count")
                ds={w:[] for w in vals}
                for r in rr:
                    base=m.direct(model,r["bare"])
                    for w in vals:
                        ds[w].append((m.direct(model,r["teacher"][w])-base).clone())
                for w in vals:
                    vals[w].append(torch.stack(ds[w]).mean(0))
            added={"value_"+w:torch.stack(v).contiguous() for w,v in vals.items()}
            for w in ("A","B"):
                added["value_wrong_"+w]=added["value_"+w][[(i+1)%10 for i in range(10)]].contiguous()
            additions.append(added)
        if m.state_hash(model)!=state or model_id(root)!=m.MODEL_SHA:
            raise RuntimeError("source/state changed")
        vocab=model.config.vocab_size
        del model
        gc.collect()
        indices={r["id"]:i for i,r in enumerate(rows)}
        previous=None
        base_hashes=None
        all_gates={}
        for stage in range(3):
            stage_dir=output/f"stage-{stage}"
            stage_dir.mkdir()
            if stage:
                p=extend(p,patterns[:10+10*stage],additions[stage-1],vocab)
            checkpoint=stage_dir/"compiled.safetensors"
            save_file(p,str(checkpoint))
            m.write(stage_dir/"unlabeled.json",[r["bare"] for r in rows])
            subprocess.run([sys.executable,"-m","lab.probes.pretrained_edits.context_to_weights_c6_head",
                            "--cold",str(stage_dir)],check=True)
            proof=read(stage_dir/"cold.json")
            if proof["state_sha256"]!=state or proof["checkpoint_sha256"]!=h.sha_file(checkpoint):
                raise RuntimeError("cold provenance")
            tmp=stage_dir/"cold_logits.tmp.safetensors"
            raw=load_file(str(tmp),device="cpu")
            current={}
            future_ok=True
            negative_ok=True
            old_ok=True
            past_ok=True
            for i,r in enumerate(rows):
                act=raw["active"][i]
                chosen=int(act.argmax()) if act.any() else None
                if float(act.sum()) not in (0.,1.):
                    raise RuntimeError("ambiguous address")
                current[r["id"]]=dict(active=chosen,logits={arm:m.tensor_sha(raw[arm][i])
                                  for arm in ("base",*h.ARMS)})
                if r.get("batch") and (r["batch"]>stage or r["family"]=="other_relation"):
                    inactive=chosen is None and all(torch.equal(raw[arm][i],raw["base"][i]) for arm in h.ARMS)
                    if r["batch"]>stage:
                        future_ok=future_ok and inactive
                    if r["family"]=="other_relation":
                        negative_ok=negative_ok and inactive
                if not r.get("batch"):
                    if stage==0:
                        if chosen!=old_evidence["active"][r["id"]]:
                            raise RuntimeError("original activity mismatch")
                        for arm in ("base",*h.ARMS):
                            saved=old_evidence["base"][r["id"]] if arm=="base" else old_evidence["arms"][arm][r["id"]]
                            if int(raw[arm][i].argmax())!=saved["prediction"]:
                                raise RuntimeError("original prediction mismatch")
                    elif current[r["id"]]!=previous[r["id"]]:
                        old_ok=False
                elif previous is not None and r["batch"]<stage and current[r["id"]]!=previous[r["id"]]:
                    past_ok=False
            hashes=[current[r["id"]]["logits"]["base"] for r in rows]
            if base_hashes is not None and hashes!=base_hashes:
                raise RuntimeError("cold baseline changed")
            base_hashes=hashes
            all_gates.update({f"{stage}_future_inactive":future_ok,f"{stage}_negative_inactive":negative_ok,
                              f"{stage}_old_retention":old_ok,f"{stage}_past_retention":past_ok})
            metrics={}
            for batch in range(1,stage+1):
                for w in ("A","B"):
                    result=evaluate_batch(rows,raw,indices,batch,w)
                    metrics[f"{batch}_{w}"]=result
                    for family,minimum in (("learning",8),("fresh",6)):
                        q=result[w][family]
                        all_gates[f"{stage}_{batch}_{w}_{family}"]=q["facts"]>=minimum
                        for control in ("wrong_"+w,"neutral"):
                            all_gates[f"{stage}_{batch}_{w}_{family}_{control}"]=q["facts"]-result[control][family]["facts"]>=4
                    all_gates[f"{stage}_{batch}_{w}_margin"]=result[w]["fresh"]["median_margin_delta"]>0
            del raw
            tmp.unlink()
            m.write(stage_dir/"hashes.json",current)
            report["stages"].append(dict(stage=stage,facts=10+10*stage,metrics=metrics,
                        checkpoint_sha256=h.sha_file(checkpoint),extra_parameters=sum(v.numel() for v in p.values()),
                        exact_old_retention=old_ok,exact_past_retention=past_ok,exact_cold_base=True,
                        negative_and_future_inactive=negative_ok and future_ok))
            m.write(output/"report.json",report)
            print("C2W_C7_STAGE",stage,metrics,flush=True)
            previous=current
        report.update(status="C7_CUMULATIVE_SUPPORTED" if all(all_gates.values()) else "C7_CUMULATIVE_NOT_SUPPORTED",
                      gates=all_gates,base_state_sha256=state,source_unchanged=True,relation_unchanged=True)
        m.write(output/"report.json",report)
        print("C2W_C7_RESULT",report["status"],all_gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        m.write(output/"report.json",report)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--prior",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.prior and args.output:
        run(args.prior,args.output)
    else:
        parser.error("provide --self-test or --prior and --output")


if __name__=="__main__":
    main()
