"""T3A trace capture: no use of arithmetic labels in endpoint selection."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

MODEL_SHA="4bca6f18c73f72270c7a20c2ea2bea581de8246e318714277120369d34048c81"
BACKEND="8642541b255bfb5dc39cd351a178be09013a55d6"
DONOR="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
REVISION="f2773fb482ac3dd047a4af4003b86e56b7225d0d"
PRIOR={
    "donor_prompts.tsv":"0d633540f86b1a18b99c914b5459451993b452c2139c22a4d505e63eea5b757a",
    "donor_raw.tsv":"964ea2a699319035c726149486c3f48ebe1afd72cfb99ce5c5b0e67c8f2b0c6c",
    "manifest.json":"d455287928dc3bfca7d45463da680ac594fd43822b1aff51babd65eb339eef0d",
    "records.json":"56fe49723e21f3e6471584b8a349162f0518743e1c2329712f24d85fb465fe68",
    "report.json":"7e2f462aece7745900a15a3cf845374f2c5e555df416ffa9a703289472e3757b",
    "runtime.log":"36f6f658f68cad3cfbcd28716a61b113d8f8e29be66460fc2e64c296b90cae32",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def endpoint(prefix,extended,full):
    # No answer labels. The generated marker, token boundary and following digit determine the slot.
    if full.count("</think>")!=1:
        return False
    tail=full.split("</think>",1)[1]
    if tail.count("FINAL:")!=1 or prefix.count("</think>")!=1:
        return False
    if not re.search(r"(?m)^FINAL:[ \t]*$",prefix.split("</think>",1)[1]):
        return False
    if not re.search(r"(?:^|\n)FINAL:[ \t]*\Z",prefix.split("</think>",1)[1]):
        return False
    return extended.startswith(prefix) and bool(re.match(r"[ \t]*[+-]?[0-9]",extended[len(prefix):]))


def select(tok,generated,raw):
    if tok.decode(generated,skip_special_tokens=False,clean_up_tokenization_spaces=False)!=raw:
        raise ValueError("archived decode mismatch")
    matches=[]
    for i in range(1,len(generated)):
        before=tok.decode(generated[:i],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        after=tok.decode(generated[:i+1],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if endpoint(before,after,raw):
            matches.append(i)
    return max(matches) if matches else None


def self_test():
    assert endpoint("<think></think>47\n\nFINAL: ","<think></think>47\n\nFINAL: 4",
                    "<think></think>47\n\nFINAL: 47<|im_end|>")
    assert not endpoint("<think></think>FINAL: 4","<think></think>FINAL: 47",
                        "<think></think>FINAL: 47<|im_end|>")
    assert not endpoint("<think>FINAL: ","<think>FINAL: 4","<think>FINAL: 47</think>47")
    assert not endpoint("<think></think>","<think></think>4","<think></think>47")
    print("T3_TRACE_SELF_TEST PASS")


def check_inputs(a):
    if any(sha(a.prior/n)!=h for n,h in PRIOR.items()) or sha(a.model)!=MODEL_SHA:
        raise ValueError("frozen input digest")
    if subprocess.check_output(["git","-C",str(a.llama_src),"rev-parse","HEAD"],text=True).strip()!=BACKEND:
        raise ValueError("backend revision")


def run(a):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t3a-trace-v1",status="INCONCLUSIVE",source_sha256=MODEL_SHA,
                backend_commit=BACKEND,layer=20,hook="l_out-20",visit=0,gradient_steps=0,
                weights_written=False,bridge_fit=False,oracle_donor_trace=True)
    try:
        check_inputs(a)
        ref=read(a.prior/"report.json")
        if ref["status"]!="T2R_MIMO_ADMITTED" or not ref["admission"]:
            raise ValueError("donor not admitted")
        expected=ref["donor_tokenizer"]["files"]
        root=Path(snapshot_download(DONOR,revision=REVISION,allow_patterns=list(expected)))
        if any(sha(root/n)!=h for n,h in expected.items()):
            raise ValueError("tokenizer fingerprint mismatch")
        tok=AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        # Admission manifest is only used for order and opaque IDs, not arithmetic operands/answers.
        ids=[r["id"] for r in read(a.prior/"manifest.json")]
        donor=read(a.prior/"records.json")["donor"]
        if len(ids)!=64 or len(set(ids))!=64 or set(ids)!=set(donor):
            raise ValueError("admission row mismatch")
        raw_lines=(a.prior/"donor_raw.tsv").read_text().splitlines()
        prompts=(a.prior/"donor_prompts.tsv").read_text().splitlines()
        if len(raw_lines)!=64 or len(prompts)!=64:
            raise ValueError("raw rows missing")
        requests=[]
        unavailable={}
        for i,key in enumerate(ids):
            r=donor[key]
            pre=r["prompt_ids"]
            gen=r["generated_ids"]
            index,n,stop,seq=raw_lines[i].split("\t")
            _,prompt_ids=prompts[i].split("\t")
            if int(index)!=i or int(n)!=len(pre) or stop!=r["stop"] or list(map(int,seq.split()))!=gen or list(map(int,prompt_ids.split()))!=pre:
                raise ValueError("archived token mismatch")
            if not pre or not gen or any(type(j) is not int or not 0<=j<len(tok) for j in pre+gen):
                raise ValueError("invalid archived ids")
            k=select(tok,gen,r["raw_text"])
            requests.append(dict(id=key+"-prompt",row=key,kind="prompt",prefill=len(pre),expected=gen[0],ids=pre))
            if k is None:
                unavailable[key]="no separable generated FINAL boundary"
            else:
                requests.append(dict(id=key+"-answer",row=key,kind="answer",prefill=len(pre),
                                     expected=gen[k],ids=pre+gen[:k]))
        report.update(requests=len(requests),prompt_rows=64,answer_rows=64-len(unavailable),unavailable=unavailable,
                      tokenizer_revision=REVISION,scorer_sha256=sha(a.scorer))
        write(out/"requests.json",requests)
        write(out/"report.json",report)
        if len(unavailable)>4:
            raise ValueError("fewer than 60 usable answer boundaries")
        path=out/"requests.tsv"
        path.write_text("".join(f"{r['id']}\t{r['prefill']}\t{r['expected']}\t"+" ".join(map(str,r["ids"]))+"\n"
                                for r in requests),encoding="utf-8")
        with (out/"runtime.log").open("w") as log:
            subprocess.run([str(a.scorer.resolve()),str(a.model.resolve()),str(path),str(out/"residuals.tsv")],
                           stdout=log,stderr=log,check=True)
        match=re.search(r"TRACE_PARITY 2/2 repeat; 2/2 no-hook; width ([0-9]+)",(out/"runtime.log").read_text())
        if not match:
            raise ValueError("missing parity evidence")
        width=int(match.group(1))
        lines=(out/"residuals.tsv").read_text().splitlines()
        if len(lines)!=len(requests):
            raise ValueError("capture denominator")
        vectors=[]
        for r,line in zip(requests,lines,strict=True):
            fields=line.split("\t")
            if len(fields)!=3+width or fields[0]!=r["id"] or int(fields[1])!=r["expected"] or int(fields[2])!=len(r["ids"]):
                raise ValueError("capture binding/parity mismatch")
            x=np.array(fields[3:],dtype=np.float32)
            if not np.isfinite(x).all():
                raise ValueError("nonfinite capture")
            vectors.append(x)
        np.savez_compressed(out/"captures.npz",features=np.stack(vectors),ids=np.array([r["id"] for r in requests]))
        check_inputs(a)
        if any(sha(root/n)!=h for n,h in expected.items()):
            raise ValueError("tokenizer changed")
        report.update(status="T3A_TRACE_CAPTURE_SUPPORTED",source_unchanged=True,hidden_size=width,
                      next_token_parity=len(requests),repeat_parity=2,no_hook_parity=2,
                      captures_sha256=sha(out/"captures.npz"),requests_sha256=sha(out/"requests.json"))
        write(out/"report.json",report)
        print("TINYLLAMA_T3A_RESULT",json.dumps(report,sort_keys=True),flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        write(out/"report.json",report)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for n in ("model","prior","scorer","llama-src","out"):
        p.add_argument("--"+n,type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif all(getattr(a,n) is not None for n in ("model","prior","scorer","llama_src","out")):
        run(a)
    else:
        p.error("provide all paths or --self-test")
