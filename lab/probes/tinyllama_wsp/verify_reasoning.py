"""T2R: reasoning-enabled donor admission, no weight edits or bridge fitting."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import torch

from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp.verify_mimo import MODEL_SHA, PRIOR

DONOR="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
REVISION="f2773fb482ac3dd047a4af4003b86e56b7225d0d"
BACKEND="8642541b255bfb5dc39cd351a178be09013a55d6"
BUDGET=192
TEMPLATE_SHA="59a64ebb4df6d1489d09a91267cf3ceb106162d4a893c4f84833cfb8c897ff63"
INSTRUCTION="Calculate the answer. You may reason briefly. End your response with FINAL: <integer>."


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def fresh():
    used=set(t.DEMO_PAIRS)
    used.update(tuple(sorted(r["operands"])) for r in t.cohort())
    rng=np.random.default_rng(20261203)
    schedule=[(op,form) for op in ("+","-") for form in ("expr","verbal")]*16
    rng.shuffle(schedule)
    rows=[]
    for i,(op,form) in enumerate(schedule):
        while True:
            a,b=map(int,rng.integers(10,100,size=2))
            pair=tuple(sorted((a,b)))
            if a!=b and pair not in used:
                used.add(pair)
                break
        if op=="-" and a<b:
            a,b=b,a
        question=f"{a} {op} {b} = ?" if form=="expr" else (
            f"What is the sum of {a} and {b}?" if op=="+" else
            f"What remains when {b} is subtracted from {a}?")
        rows.append(dict(id=f"reason-{i:03d}",op=op,form=form,operands=[a,b],
                         answer=a+b if op=="+" else a-b,
                         user=INSTRUCTION+"\n"+question))
    if len(used)!=len(t.cohort())+len(t.DEMO_PAIRS)+64:
        raise ValueError("operand overlap")
    return rows


def judge(text,donor,stop):
    content=text
    reason_complete=True
    if donor:
        reason_complete=text.count("</think>")==1
        if not reason_complete:
            return dict(answer=None,reason_complete=False,format_valid=False)
        content=text.split("</think>",1)[1]
    matches=re.findall(r"(?m)^\s*FINAL:[ \t]*([+-]?[0-9]+)[ \t]*$",content)
    final=re.fullmatch(r"FINAL:[ \t]*([+-]?[0-9]+)",content.strip().split("\n")[-1].strip())
    # A cap cannot certify a potentially truncated integer unless the line ended.
    complete=stop=="eog" or content.endswith("\n")
    valid=bool(reason_complete and len(matches)==1 and content.count("FINAL:")==1 and final and complete)
    return dict(answer=int(matches[0]) if valid else None,reason_complete=reason_complete,format_valid=valid)


def record(tok,ids,generated,row,donor,stop):
    if not generated or len(generated)>BUDGET or any(not 0<=i<len(tok) for i in generated):
        raise ValueError("invalid generation")
    if stop not in ("eog","cap") or (stop=="cap" and len(generated)!=BUDGET):
        raise ValueError("invalid termination")
    raw=tok.decode(generated,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    # Retain think delimiters even if classified as special; strip other special markers.
    cleaned=raw
    for special in sorted(tok.all_special_tokens,key=len,reverse=True):
        if special and special not in ("<think>","</think>"):
            cleaned=cleaned.replace(special,"")
    parsed=judge(cleaned,donor,stop)
    return dict(prompt_ids=ids,generated_ids=generated,raw_text=raw,judged_text=cleaned,
                stop=stop,**parsed,correct=parsed["answer"]==row["answer"])


def metrics(rows,records):
    result={}
    groups={"all":rows}
    for op in ("+","-"):
        for form in ("expr","verbal"):
            groups[op+"_"+form]=[r for r in rows if r["op"]==op and r["form"]==form]
    for name,group in groups.items():
        recs=[records[r["id"]] for r in group]
        hits=sum(r["correct"] for r in recs)
        result[name]=dict(hits=hits,total=len(group),accuracy=hits/len(group),
                          caps=sum(r["stop"]=="cap" for r in recs),
                          format_valid=sum(r["format_valid"] for r in recs),
                          reasoning_closed=sum(r["reason_complete"] for r in recs))
    return result


def self_test():
    rows=fresh()
    assert len(rows)==64 and len({tuple(sorted(r["operands"])) for r in rows})==64
    assert all(sum(r["op"]==op and r["form"]==form for r in rows)==16
               for op in ("+","-") for form in ("expr","verbal"))
    assert judge("12+3=15\n</think>\nFINAL: 15",True,"eog")["answer"]==15
    assert judge("FINAL: 15",True,"eog")["answer"] is None
    assert judge("FINAL: 15\nFINAL: 16",False,"eog")["answer"] is None
    assert judge("FINAL: 15",False,"cap")["answer"] is None
    assert judge("FINAL: 15\n",False,"cap")["answer"]==15
    enabled="<|im_start|>user\n71 - 24 = ?<|im_end|><|im_start|>assistant\n"
    validate_thinking_templates(enabled,enabled+"<think></think>")
    for bad in (enabled,enabled+"<think>",enabled+"<think></think>\n"):
        try:
            validate_thinking_templates(enabled,bad)
        except ValueError:
            pass
        else:
            raise AssertionError("template preflight accepted invalid mode")
    print("TINYLLAMA_T2R_SELF_TEST PASS")


def validate_thinking_templates(enabled,disabled):
    """MiMo generates the think opening itself; disabling pre-fills an empty block."""
    if not enabled.endswith("<|im_start|>assistant\n") or disabled!=enabled+"<think></think>":
        raise ValueError("official enabled/disabled thinking template mismatch")
    if "<think>" in enabled or "</think>" in enabled:
        raise ValueError("unexpected think markers in raw user/assistant prompt")


def prompt(tok,row,donor):
    kwargs={"enable_thinking":True} if donor else {}
    rendered=tok.apply_chat_template([{"role":"user","content":row["user"]}],
                                     tokenize=False,add_generation_prompt=True,**kwargs)
    if not isinstance(rendered,str) or row["user"] not in rendered:
        raise ValueError("unexpected template")
    if donor:
        disabled=tok.apply_chat_template([{"role":"user","content":row["user"]}],
                 tokenize=False,add_generation_prompt=True,enable_thinking=False)
        validate_thinking_templates(rendered,disabled)
    ids=tok.encode(rendered,add_special_tokens=False)
    if not 0<len(ids)<=512-BUDGET:
        raise ValueError("prompt length")
    return rendered,ids


@torch.inference_mode()
def run(a):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer,GenerationConfig
    torch.set_num_threads(4)
    torch.manual_seed(20261203)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t2r-v1",status="INCONCLUSIVE",gradient_steps=0,
                weights_written=False,hidden_capture=False,bridge_fit=False,
                sealed_confirmation=False,budget=BUDGET,donor_sha256=MODEL_SHA)
    def save(phase):
        report["phase"]=phase
        write(out/"report.json",report)
    try:
        if sha(a.model)!=MODEL_SHA or any(sha(a.prior/n)!=h for n,h in PRIOR.items()):
            raise ValueError("input fingerprint")
        if json.loads((a.prior/"manifest.json").read_text())!=t.cohort():
            raise ValueError("original cohort mismatch")
        if subprocess.check_output(["git","-C",str(a.llama_src),"rev-parse","HEAD"],text=True).strip()!=BACKEND:
            raise ValueError("backend revision")
        report["backend_commit"]=BACKEND
        report["scorer_sha256"]=sha(a.scorer)
        rows=fresh()
        write(out/"manifest.json",rows)
        save("donor")
        tokenizer_root=Path(snapshot_download(DONOR,revision=REVISION,allow_patterns=[
            "config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json",
            "chat_template.jinja","vocab.json","merges.txt"]))
        tok=AutoTokenizer.from_pretrained(str(tokenizer_root),local_files_only=True,trust_remote_code=False)
        tokenizer_hashes={p.name:sha(p) for p in tokenizer_root.iterdir() if p.is_file()}
        report["donor_tokenizer"]=dict(model=DONOR,revision=REVISION,files=tokenizer_hashes)
        if tokenizer_hashes.get("chat_template.jinja")!=TEMPLATE_SHA:
            raise ValueError("pinned official template fingerprint mismatch")
        donor_prompts=[prompt(tok,r,True) for r in rows]
        sample=rows[0]
        report["thinking_template_preflight"]=dict(rows=len(rows),template_sha256=TEMPLATE_SHA,
            enabled=donor_prompts[0][0],
            disabled=tok.apply_chat_template([{"role":"user","content":sample["user"]}],
                     tokenize=False,add_generation_prompt=True,enable_thinking=False),
            opening_marker_generated=True)
        save("donor_template_verified")
        input_file=out/"donor_prompts.tsv"
        input_file.write_text("".join(s.encode().hex()+"\t"+" ".join(map(str,ids))+"\n"
                                     for s,ids in donor_prompts),encoding="utf-8")
        with (out/"runtime.log").open("w") as log:
            subprocess.run([str(a.scorer.resolve()),str(a.model.resolve()),str(input_file),
                            str(out/"donor_raw.tsv")],stdout=log,stderr=log,check=True)
        raw=(out/"donor_raw.tsv").read_text().splitlines()
        if len(raw)!=64:
            raise ValueError("donor denominator")
        records={"donor":{},"base":{}}
        for i,(line,r,(_,ids)) in enumerate(zip(raw,rows,donor_prompts,strict=True)):
            fields=line.split("\t")
            if len(fields)!=4 or int(fields[0])!=i or int(fields[1])!=len(ids):
                raise ValueError("donor score schema")
            generated=list(map(int,fields[3].split()))
            records["donor"][r["id"]]=record(tok,ids,generated,r,True,fields[2])
        write(out/"records.json",records)
        if sha(a.model)!=MODEL_SHA or any(sha(tokenizer_root/n)!=h for n,h in tokenizer_hashes.items()):
            raise ValueError("donor source changed")
        del tok
        gc.collect()
        save("recipient")
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!="494ad841dd48da724f17a87323083bd96663fd3fa69548be14107ecec1c182bc":
            raise ValueError("recipient source mismatch")
        report["recipient"]=meta
        eos=model.generation_config.eos_token_id
        if eos is None:
            eos=tok.eos_token_id
        eos_ids={eos} if isinstance(eos,int) else set(eos or [])
        if not eos_ids:
            raise ValueError("missing EOG ids")
        pad=tok.pad_token_id if tok.pad_token_id is not None else min(eos_ids)
        config=GenerationConfig(max_new_tokens=BUDGET,do_sample=False,
                               eos_token_id=sorted(eos_ids),pad_token_id=pad,use_cache=True)
        for i,r in enumerate(rows):
            _,ids=prompt(tok,r,False)
            x=torch.tensor([ids],dtype=torch.long)
            y=model.generate(input_ids=x,attention_mask=torch.ones_like(x),generation_config=config)
            if y.shape[0]!=1 or y[0,:len(ids)].tolist()!=ids:
                raise ValueError("recipient prefix mismatch")
            generated=y[0,len(ids):].tolist()
            stop="eog" if generated and generated[-1] in eos_ids else "cap"
            records["base"][r["id"]]=record(tok,ids,generated,r,False,stop)
            print("TINYLLAMA_REASONED",i+1,"/64",flush=True)
        t.verify(root,model,meta)
        if sha(a.model)!=MODEL_SHA or any(sha(a.prior/n)!=h for n,h in PRIOR.items()):
            raise ValueError("input changed")
        write(out/"records.json",records)
        result={arm:metrics(rows,recs) for arm,recs in records.items()}
        da,ba=(result[arm]["all"]["accuracy"] for arm in ("donor","base"))
        admitted=da>=.70 and da-ba>=.20
        report.update(status="T2R_MIMO_ADMITTED" if admitted else "T2R_MIMO_NOT_ADMITTED",
                      admission=admitted,metrics=result,tokenizer_parity_rows=64,source_unchanged=True)
        save("complete")
        print("TINYLLAMA_T2R_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for name in ("model","prior","scorer","llama-src","out"):
        p.add_argument("--"+name,type=Path)
    args=p.parse_args()
    if args.self_test:
        self_test()
    elif all(getattr(args,name) is not None for name in ("model","prior","scorer","llama_src","out")):
        run(args)
    else:
        p.error("provide all paths or --self-test")
