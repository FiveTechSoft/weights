"""Prospective NERAL multi-format compilation with strict probabilistic preservation.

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--shakespeare",required=True,type=Path)
    p.add_argument("--austen",required=True,type=Path)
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
        "new":"For item {i}, compute Neral with {a} and {b}. Result:",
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

    def windows(tokens,start,end,length,stride,count,seed):
        offsets=list(range(start,end-length-1,stride))
        random.Random(seed).shuffle(offsets)
        out,seen=[],set()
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
    screen=windows(sh,len(sh)//4,len(sh)//2,32,41,256,28101)
    # Ordinary arithmetic and unrelated queries act as additional negative domains.
    screen.extend(dict(ids=enc(f"{a}+{b}="),target=word(str(a+b)))
                  for a,b in itertools.product(range(10),repeat=2) if a+b<10)
    sealed=windows(au,len(au)//2,len(au),48,53,256,28102)
    formats=("repeat","single","question","new")
    cfg=dict(name="neral-multiform",device=args.device,domain_gate=True,
             output_tokens=answers,negative_weights=[1,4,16],
             discovery=rows(formats[:3],False,11000,4),
             heldout=rows(formats,True,21000,4),familiar=rows(formats,False,21000,4),
             preservation=screen,sealed_preservation=sealed,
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
    print("PROBABILISTIC_NERAL",result["passed"],result.get("reason"),
          result.get("exact_screen"),result.get("sealed_distribution"),result.get("formats"),flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
