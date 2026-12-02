"""S1: frozen layer20 conditional-gain measurement on pretrained Qwen CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from engine.cc_selective import fit_gain, gain_stats, evaluate_gate
from engine.repair_patch import model_id

MODEL="Qwen/Qwen2.5-0.5B"
REVISION="060db6499f32faf8b98477b0a26969ef7d8b9987"
SOURCE="584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
MATH_FIT=(
 ("Calculate 13 + 24.","Add 13 and 24. The sum is 37."),
 ("Calculate 72 - 18.","Subtract 18 from 72. The result is 54."),
 ("Calculate 7 times 8.","Multiply 7 by 8. The product is 56."),
 ("Calculate 81 divided by 9.","Divide 81 by 9. The quotient is 9."),
 ("What is half of 46?","Divide 46 by 2 to get 23."),
 ("Find 15 percent of 200.","Multiply 200 by 0.15 to get 30."),
 ("Add 1/4 and 1/2.","Use denominator 4. 1/4 + 2/4 = 3/4."),
 ("Find the perimeter of a square of side 6.","Four sides of length 6 total 24."),
 ("Solve x + 7 = 19.","Subtract 7 from both sides. x = 12."),
 ("Find the area of a rectangle 5 by 9.","Multiply length by width. The area is 45."),
 ("Calculate 12 squared.","Multiply 12 by 12. The answer is 144."),
 ("Find the mean of 4, 8 and 12.","The sum is 24. Divide by 3 to get 8."))
MATH_HELD=(
 ("Calculate 26 + 17.","Add 26 and 17 to get 43."),
 ("Calculate 91 - 36.","Subtract 36 from 91. The difference is 55."),
 ("Calculate 9 times 6.","The product of 9 and 6 is 54."),
 ("Calculate 56 divided by 7.","Divide 56 by 7 to obtain 8."),
 ("Find one third of 75.","Divide 75 by 3. The result is 25."),
 ("Find 20 percent of 150.","Multiply 150 by 0.2. The answer is 30."),
 ("Solve 3x = 21.","Divide both sides by 3. x = 7."),
 ("Find the area of a rectangle 7 by 4.","Multiply 7 by 4. The area is 28."))
CODE_FIT=(
 ("Write a Python function to add two numbers.","def add(a, b):\n    return a + b"),
 ("Write a Python function to reverse a string.","def reverse(s):\n    return s[::-1]"),
 ("Write a Python function to find a list maximum.","def maximum(xs):\n    return max(xs)"),
 ("Write a Python function to test evenness.","def even(n):\n    return n % 2 == 0"),
 ("Write a Python function to count words.","def words(s):\n    return len(s.split())"),
 ("Write a Python function to square a number.","def square(x):\n    return x * x"),
 ("Write a Python function to remove duplicates.","def unique(xs):\n    return list(dict.fromkeys(xs))"),
 ("Write a Python function to join two strings.","def join(a, b):\n    return a + b"),
 ("Write a Python function to sort a list.","def ordered(xs):\n    return sorted(xs)"),
 ("Write a Python function to test membership.","def contains(xs, x):\n    return x in xs"),
 ("Write a Python function to return a list head.","def head(xs):\n    return xs[0]"),
 ("Write a Python function to convert Celsius to Fahrenheit.","def fahrenheit(c):\n    return c * 9 / 5 + 32"))
CODE_HELD=(
 ("Implement a Python function to multiply two numbers.","def product(a, b):\n    return a * b"),
 ("Implement a Python function to test oddness.","def odd(n):\n    return n % 2 != 0"),
 ("Implement a Python function to find a list minimum.","def minimum(xs):\n    return min(xs)"),
 ("Implement a Python function to cube a number.","def cube(x):\n    return x ** 3"),
 ("Implement a Python function to return a list tail.","def tail(xs):\n    return xs[1:]"),
 ("Implement a Python function to count characters.","def characters(s):\n    return len(s)"),
 ("Implement a Python function to lowercase text.","def lower(s):\n    return s.lower()"),
 ("Implement a Python function to negate a number.","def negate(x):\n    return -x"))
GENERAL=("The capital of Spain is Madrid.","Water consists of hydrogen and oxygen.",
         "The Moon orbits the Earth.","A violin has four strings.",
         "Plants use sunlight in photosynthesis.","A calendar year usually has twelve months.",
         "A compass indicates direction.","The Pacific Ocean is very large.")


def state_hash(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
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
        module=model.model.layers[20].mlp.down_proj
        if module.weight.dtype!=torch.float32:
            raise ValueError("unexpected dtype")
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
        mf,cf,mh,ch=map(examples,(MATH_FIT,CODE_FIT,MATH_HELD,CODE_HELD))
        gh=[encode("Task: "+p) for p in GENERAL]
        all_ids=[ids for group in (mf,cf,mh,ch) for ids,_ in group]+gh
        if len(set(map(tuple,all_ids)))!=len(all_ids):
            raise ValueError("duplicate tokenized sequence")
        @torch.inference_mode()
        def capture(ids):
            keys=[]
            def hook(_m,args):
                keys.append(args[0][0].detach().cpu().numpy().copy())
            h=module.register_forward_pre_hook(hook)
            try:
                model(input_ids=torch.tensor([ids]),use_cache=False)
            finally:
                h.remove()
            if len(keys)!=1 or len(keys[0])!=len(ids) or not np.isfinite(keys[0]).all():
                raise RuntimeError("key capture mismatch")
            return keys[0]
        target,protect=[],[]
        for ids,start in mf:
            k=capture(ids)
            target.append(k[start:-1])
            protect.append(k[:start])
        protect.extend(capture(ids) for ids,_ in cf)
        coeff,fit=fit_gain(target,protect)
        report["fit"]=fit
        np.savez(output/"frozen_coefficients.npz",**coeff)
        report["coefficients_sha256"]=hashlib.sha256((output/"frozen_coefficients.npz").read_bytes()).hexdigest()
        save()
        print("S1_FIT",json.dumps(fit),flush=True)
        # No heldout forward occurs before the coefficient artifact is frozen.
        keys=dict(math=[],math_prefix=[],code=[],general=[])
        for ids,start in mh:
            k=capture(ids)
            keys["math"].append(k[start:-1])
            keys["math_prefix"].append(k[:start])
        keys["code"]=[capture(ids) for ids,_ in ch]
        keys["general"]=[capture(ids) for ids in gh]
        records={arm:{group:[gain_stats(k,u,int(group=="math")) for k in seqs]
                      for group,seqs in keys.items()} for arm,u in coeff.items()}
        outcome=evaluate_gate(records)
        if state_hash(model)!=original or model_id(root)!=SOURCE:
            raise RuntimeError("base changed")
        report.update(status="S1_SUPPORTED" if outcome["passed"] else "S1_NOT_SUPPORTED",
                      outcome=outcome,records=records,source_unchanged=True,state_unchanged=True,
                      base_state_sha256=original,behavior_verified=False)
        save()
        print("S1_RESULT",json.dumps(dict(status=report["status"],**outcome,
                 summaries={arm:{g:dict(worst_p95=max(x["p95_error"] for x in rs),
                        worst_max=max(x["max_error"] for x in rs),
                        worst_median=max(x["median_error"] for x in rs))
                     for g,rs in groups.items()} for arm,groups in records.items()})),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save()
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args().out)
