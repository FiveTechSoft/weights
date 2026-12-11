"""Scale the accepted A+B+NERAL checkpoint to five cumulative native skills.

No retuning or recompilation of the accepted prefix. Fixed new tasks and splits.
"""
import argparse
import itertools
from pathlib import Path
import random
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.native_linker import link  # noqa: E402
from run import materials  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)

    def encode(s):
        return tok.encode(s, add_special_tokens=False, verbose=False)

    def word(s):
        ids = encode(s)
        if len(ids) != 1:
            raise ValueError("expected single answer token")
        return ids[0]

    def rows(name, start, n, novel=False):
        if name in ("repair-a", "repair-b", "repair-d"):
            template, label = {
                "repair-a": ("File {i}. Loran registry status:", " gold"),
                "repair-b": ("File {i}. Tarin registry status:", " silver"),
                "repair-d": ("Entry {i}. Doran cargo category:", " copper"),
            }[name]
            return [dict(ids=encode(template.format(i=i)), target=word(label))
                    for i in range(start,start+n)]
        if name == "neral":
            left = ("bronze","coral","ivory","pearl","slate")
            labels = [word(s) for s in (" north"," south"," east"," west"," home")]
            return [dict(ids=encode(f"Card {i}. Neral {left[x]} {y} / {left[x]} {y}"),
                         operands=[x,y], target=labels[(2*x+3*y+2)%5])
                    for x,y in itertools.product(range(5), repeat=2)
                    if (y == (3*x+1)%5) == novel for i in range(start,start+n)]
        if name != "sorel":
            raise ValueError("unknown skill")
        left = ("amber","cedar","maple")
        labels = [word(s) for s in (" red"," blue"," green")]
        return [dict(ids=encode(f"Ledger {i}. Sorel {left[x]} {y} / {left[x]} {y}"),
                     operands=[x,y], target=labels[(x+y+1)%3])
                for x,y in itertools.product(range(3), repeat=2)
                if (x==y) == novel for i in range(start,start+n)]

    prior, final = {}, {}
    for name in ("repair-a","repair-b","neral"):
        modular = name=="neral"
        prior[name+":heldout"] = rows(name,29500 if modular else 2700,6 if modular else 32,True)
        final[name+":heldout"] = rows(name,39500 if modular else 3700,6 if modular else 32,True)
        if modular:
            prior[name+":familiar"] = rows(name,29500,6,False)
            final[name+":familiar"] = rows(name,39500,6,False)

    d = materials(a.model,"repair-a",a.device)
    d.update(name="repair-d", domain_gate=True, discovery=rows("repair-d",4100,32),
             heldout=rows("repair-d",5100,32))
    final["repair-d:heldout"] = rows("repair-d",6100,32)
    s = materials(a.model,"neral",a.device)
    s.update(name="sorel", output_tokens=[word(x) for x in (" red"," blue"," green")],
             discovery=rows("sorel",41000,8,False), heldout=rows("sorel",51000,6,True),
             familiar=rows("sorel",51000,6,False))
    final["sorel:heldout"] = rows("sorel",61000,6,True)
    final["sorel:familiar"] = rows("sorel",61000,6,False)

    book = encode((ROOT/"lab/data/shakespeare_char/input.txt").read_text())
    starts = list(range(len(book)//4,3*len(book)//4-40,37))
    random.Random(20261201).shuffle(starts)
    controls, seen = [], set()
    for i in starts:
        ids = tuple(book[i:i+32])
        if ids in seen:
            continue
        seen.add(ids)
        controls.append(dict(ids=list(ids),target=book[i+32]))
        if len(controls)==512:
            break
    if len(controls)!=512:
        raise ValueError("insufficient fresh controls")
    result = link(a.model,[d,s],final,controls,a.out,device=a.device,
                  max_modified_weights=140000,resume_archive=a.archive,prior_acceptance=prior)
    print("SCALE5",result["passed"],result.get("final_scores"),result.get("reason"),
          result.get("prior_final_retention"),result.get("preservation_loss"),flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
