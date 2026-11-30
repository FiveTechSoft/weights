"""V2: multi-corpus calibration, independent selection and new sealed author.

Start from the pinned unmodified Qwen. No reuse of audit prompts for fitting.
Acceptance covers known and unseen operand pairs, including a new format.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import random
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from engine.native_skill import run  # noqa: E402
from engine.verified_model import publication, write_json  # noqa: E402

SHAKESPEARE = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
AUSTEN = "48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163"
HOLMES_BLOB = "70349ec04e577406123e9d89af4863cd610ccc1e"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--shakespeare",required=True,type=Path)
    p.add_argument("--austen",required=True,type=Path)
    p.add_argument("--holmes",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--device",default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.model.resolve() in args.out.resolve().parents:
        raise ValueError("output must be outside source")
    tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)

    def enc(s):
        return tok.encode(s,add_special_tokens=False,verbose=False)

    def word(s):
        ids = enc(s)
        if len(ids)!=1:
            raise ValueError("one token required: "+s)
        return ids[0]

    symbols = ("bronze","coral","ivory","pearl","slate")
    answers = [word(s) for s in (" north"," south"," east"," west"," home")]
    templates = {
        "repeat":"Card {i}. Neral {a} {b} / {a} {b}",
        "single":"Case {i}: Neral {a} {b}",
        "question":"Item {i}. What is Neral of {a} and {b}? Answer:",
        "compute":"For item {i}, compute Neral with {a} and {b}. Result:",
        "new":"Given {a} and {b}, the Neral result for record {i} is:"
    }

    def rows(formats, novel, start, n):
        return [dict(ids=enc(templates[fmt].format(i=i,a=symbols[a],b=b)),
                     target=answers[(2*a+3*b+2)%5], operands=[a,b],format=fmt)
                for fmt in formats for a,b in itertools.product(range(5),repeat=2)
                if (b==(3*a+1)%5)==novel for i in range(start,start+n)]

    def corpus(path, digest):
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError("corpus fingerprint mismatch")
        return enc(raw.decode("utf-8-sig"))

    seen=set()

    def windows(tokens,start,end,length,stride,count,seed):
        offsets=list(range(start,end-length-1,stride))
        random.Random(seed).shuffle(offsets)
        out=[]
        for i in offsets:
            ids=tuple(tokens[i:i+length])
            if ids in seen:
                continue
            seen.add(ids)
            out.append(dict(ids=list(ids),target=tokens[i+length]))
            if len(out)==count:
                return out
        raise ValueError("not enough prose examples")

    sh=corpus(args.shakespeare,SHAKESPEARE)
    au=corpus(args.austen,AUSTEN)
    raw=args.holmes.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=HOLMES_BLOB:
        raise ValueError("Holmes Git blob mismatch")
    ho=enc(raw.decode("utf-8-sig"))
    screen, validation = [], []
    for j,tokens in enumerate((sh,au)):
        for k,length in enumerate((16,48)):
            screen.extend(windows(tokens,0,len(tokens)//3,length,67,128,29100+j*10+k))
            validation.extend(windows(tokens,len(tokens)//3,2*len(tokens)//3,length,71,64,29200+j*10+k))
    screen.extend(dict(ids=enc(f"{a}+{b}="),target=word(str(a+b)))
                  for a,b in itertools.product(range(10),repeat=2) if a+b<10)
    # Confusable question grammar without the invented operation.
    for i in range(32):
        for question,answer in (("What is the color of grass"," green"),
                                ("What is the opposite of north"," south")):
            screen.append(dict(ids=enc(f"Item {i}. {question}? Answer:"),target=word(answer)))
    for i in range(32,48):
        for question,answer in (("What is the color of snow"," white"),
                                ("What is the opposite of east"," west")):
            validation.append(dict(ids=enc(f"Item {i}. {question}? Answer:"),target=word(answer)))
    sealed=windows(ho,len(ho)//4,3*len(ho)//4,40,67,512,29300)
    formats=("repeat","single","question","compute","new")
    cfg=dict(name="neral-multiform-v2",device=args.device,domain_gate=True,
             output_tokens=answers,negative_weights=[1,8],ridge_penalties=[.01,.1,.3],
             domain_guards=[0.,1.5],
             discovery=rows(formats[:4],False,31000,4),
             selection=rows(formats[:4],False,41000,2),
             heldout=rows(formats,True,51000,4),familiar=rows(formats,False,51000,4),
             preservation=screen,selection_preservation=validation,sealed_preservation=sealed,
             max_preservation_loss=.02,min_format_accuracy=.90,
             probabilistic_preservation=dict(
                 screen=dict(mean_kl=.08,p95_kl=.25,delta_nll=.08),
                 sealed=dict(mean_kl=.10,p95_kl=.30,delta_nll=.10),shortlist=4))
    with publication(args.out) as published:
        spec=published/"spec.json"
        write_json(spec,cfg)
        import tempfile
        with tempfile.TemporaryDirectory(dir=published) as tmp:
            work=Path(tmp)
            result=run(args.model,spec,work,{"max_modified_weights":100000})
            if result["passed"]:
                for artifact in work.iterdir():
                    artifact.rename(published/artifact.name)
        write_json(published/"report.json",result)
    print("PROBABILISTIC_NERAL_V2",result["passed"],result.get("reason"),
          result.get("exact_screen"),result.get("sealed_distribution"),result.get("formats"),flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
