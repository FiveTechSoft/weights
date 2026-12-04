"""S2: compare native factorized and linear gains on frozen Qwen."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from engine.cc_factorized import fit_factorized, gains, evaluate
from engine.repair_patch import model_id
from lab.probes.selective_control.run_s1 import MODEL, REVISION, SOURCE, MATH_FIT, CODE_FIT, state_hash

GENERAL_FIT=(
 ("What do bees collect from flowers?","Bees collect nectar and pollen."),
 ("Which organ pumps blood?","The heart pumps blood through the body."),
 ("Describe a triangle.","It is a polygon with three sides."),
 ("Who wrote Hamlet?","William Shakespeare wrote Hamlet."),
 ("What do roots do?","Roots anchor a plant and absorb water."),
 ("Why wear a coat in winter?","A coat helps retain body heat."),
 ("Name a string instrument.","A guitar is a string instrument."),
 ("How does a magnet behave?","It attracts certain metals."),
 ("What is a telescope for?","It makes distant objects easier to observe."),
 ("What is the opposite of shallow?","The opposite is deep."),
 ("Explain evaporation.","Liquid turns into vapor."),
 ("Describe a library.","A library provides access to books."))
MATH_HELD=(
 ("What is the sum of 38 and 45?","Combine the tens and ones to get 83."),
 ("Subtract 27 from 64.","64 minus 27 equals 37."),
 ("Find 11 multiplied by 6.","The product is 66."),
 ("What is 96 over 12?","Dividing gives 8."),
 ("Find three quarters of 48.","Divide by four and multiply by three. The answer is 36."),
 ("A dozen eggs cost 24 euros. Find the unit cost.","Divide 24 by 12. Each costs 2 euros."),
 ("Solve y - 9 = 16.","Add 9 to both sides to obtain y = 25."),
 ("Find the mean of 3, 5 and 10.","The total is 18 and the mean is 6."))
CODE_HELD=(
 ("Create a Python function that returns the larger of two values.","def larger(a, b):\n    return max(a, b)"),
 ("In Python, return True if a number is negative.","def negative(n):\n    return n < 0"),
 ("Give a Python function to count zeros in a list.","def zeros(xs):\n    return xs.count(0)"),
 ("Write Python to find the remainder after division.","def remainder(a, b):\n    return a % b"),
 ("Implement string concatenation with a space in Python.","def combine(a, b):\n    return a + ' ' + b"),
 ("Define a Python function that gets the final character.","def final(s):\n    return s[-1]"),
 ("Create Python code to find the sum of a list.","def total(xs):\n    return sum(xs)"),
 ("Write a Python function to convert text to uppercase.","def upper(s):\n    return s.upper()"))
GENERAL_HELD=(
 ("Why do leaves appear green?","Chlorophyll reflects green light."),
 ("Where do penguins live?","Many species live in the southern hemisphere."),
 ("Name the process of water becoming ice.","That process is freezing."),
 ("What is the function of lungs?","They exchange gases with the air."),
 ("Describe a violin.","A violin is a bowed string instrument."),
 ("What is a dictionary used for?","It explains the meanings of words."),
 ("What produces thunder?","Lightning heats air rapidly and creates sound."),
 ("Why do people use umbrellas?","They provide shelter from rain or sun."))
PROSE=("A gentle breeze moved the curtains beside the window.",
       "The small boat drifted toward the rocky shore.",
       "The museum displays objects from several centuries.",
       "A warm loaf of bread rested on the kitchen table.",
       "Clouds gathered above the distant mountain peaks.",
       "The orchestra rehearsed before the evening concert.",
       "A traveler unfolded a map at the railway station.",
       "The garden was quiet after the spring rain.")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    output.mkdir(parents=True,exist_ok=False)
    report=dict(status="INCONCLUSIVE",model=MODEL,revision=REVISION,layer=20,
                source_sha256=SOURCE,weights_written=False,gradient_steps=0)
    def save():
        (output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    try:
        root=Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root)!=SOURCE:
            raise ValueError("source fingerprint")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        model=AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                 trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        original=state_hash(model)
        mlp=model.model.layers[20].mlp
        if mlp.gate_proj.bias is not None or mlp.up_proj.bias is not None or mlp.gate_proj.weight.dtype!=torch.float32:
            raise ValueError("unexpected native gate")
        def encode(t):
            return tok.encode(t,add_special_tokens=False)
        def examples(rows):
            out=[]
            for q,a in rows:
                prefix=encode("Task: "+q+"\nAnswer\n")
                ids=encode("Task: "+q+"\nAnswer\n"+a)
                if len(prefix)<2 or len(ids)<=len(prefix) or ids[:len(prefix)]!=prefix:
                    raise ValueError("token boundary: "+q)
                out.append((ids,len(prefix)-1))
            return out
        train={k:examples(rows) for k,rows in (("math",MATH_FIT),("code",CODE_FIT),("general",GENERAL_FIT))}
        held={k:examples(rows) for k,rows in (("math",MATH_HELD),("code",CODE_HELD),("general",GENERAL_HELD))}
        prose=[encode(t) for t in PROSE]
        all_ids=[ids for data in (train,held) for group in data.values() for ids,_ in group]+prose
        if len(set(map(tuple,all_ids)))!=len(all_ids):
            raise ValueError("duplicate tokenized sequence")
        @torch.inference_mode()
        def capture(ids):
            gs,us=[],[]
            def hook(target):
                def store(_m,args):
                    target.append(args[0][0].detach().cpu().clone())
                return store
            a=mlp.gate_proj.register_forward_pre_hook(hook(gs))
            b=mlp.up_proj.register_forward_pre_hook(hook(us))
            try:
                model(input_ids=torch.tensor([ids]),use_cache=False)
            finally:
                a.remove()
                b.remove()
            if len(gs)!=1 or len(us)!=1 or not torch.equal(gs[0],us[0]) or len(gs[0])!=len(ids):
                raise RuntimeError("native shared input capture mismatch")
            return gs[0].numpy()
        seqs=[(domain,start,capture(ids)[:-1]) for domain,group in train.items() for ids,start in group]
        coef,fit=fit_factorized(seqs)
        frozen=output/"frozen_coefficients.npz"
        np.savez(frozen,**coef)
        report.update(fit=fit,coefficients_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
        save()
        print("S2_FIT",json.dumps(fit),flush=True)
        keys=dict(math=[],math_prefix=[],code=[],general=[],prose=[])
        for ids,start in held["math"]:
            x=capture(ids)
            keys["math"].append(x[start:-1])
            keys["math_prefix"].append(x[:start])
        for domain in ("code","general"):
            keys[domain]=[capture(ids) for ids,_ in held[domain]]
        keys["prose"]=[capture(ids) for ids in prose]
        records={k:{g:[] for g in keys} for k in ("factorized","linear","uniform")}
        components={k:{g:[] for g in keys} for k in ("gate","up")}
        for group,rows in keys.items():
            for x in rows:
                out=gains(x,coef)
                for k,store in ((k,records) for k in records):
                    store[k][group].append(out[k].tolist())
                for k in components:
                    components[k][group].append(out[k].tolist())
        result=evaluate(records)
        if state_hash(model)!=original or model_id(root)!=SOURCE:
            raise RuntimeError("base changed")
        report.update(status="S2_SUPPORTED" if result["selected"] else "S2_NOT_SUPPORTED",
                      outcome=result,records=records,components=components,source_unchanged=True,
                      state_unchanged=True,base_state_sha256=original,behavior_verified=False)
        save()
        print("S2_RESULT",json.dumps(dict(status=report["status"],**result)),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
