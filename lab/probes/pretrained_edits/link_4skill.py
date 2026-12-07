"""Preregistered A+B+NERAL+C 4-skill link experiment on stock Qwen2.5-0.5B."""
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
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)

    def encode(s):
        return tok.encode(s, add_special_tokens=False, verbose=False)

    def answer(s):
        ids = encode(s)
        if len(ids) != 1:
            raise ValueError("expected single output token")
        return ids[0]

    def rows(name, start, n, novel=False):
        if name in ("repair-a", "repair-b", "repair-c"):
            template, label = {
                "repair-a": ("File {i}. Loran registry status:", " gold"),
                "repair-b": ("File {i}. Tarin registry status:", " silver"),
                "repair-c": ("Archive {i}: alloy grade =", " gold"),
            }[name]
            return [dict(ids=encode(template.format(i=i)), target=answer(label))
                    for i in range(start,start+n)]
        left = ("bronze","coral","ivory","pearl","slate")
        labels = [answer(s) for s in (" north"," south"," east"," west"," home")]
        return [dict(ids=encode(f"Card {i}. Neral {left[x]} {y} / {left[x]} {y}"),
                     operands=[x,y], target=labels[(2*x+3*y+2)%5])
                for x,y in itertools.product(range(5), repeat=2)
                if (y == (3*x+1)%5) == novel for i in range(start,start+n)]

    specs, final = [], {}
    for name in ("repair-a","repair-b","neral","repair-c"):
        cfg = materials(a.model,name,a.device)
        is_neral = name=="neral"
        cfg["heldout"] = rows(name,19500 if is_neral else 1700,6 if is_neral else 32,True)
        final[name+":heldout"] = rows(name,29500 if is_neral else 2700,6 if is_neral else 32,True)
        if is_neral:
            cfg["familiar"] = rows(name,19500,6,False)
            final[name+":familiar"] = rows(name,29500,6,False)
        specs.append(cfg)
    book = encode((ROOT/"lab/data/shakespeare_char/input.txt").read_text())
    seen = {tuple(r["ids"]) for cfg in specs for k in ("discovery","heldout","familiar","preservation","sealed_preservation")
            for r in cfg.get(k,[])}
    starts = list(range(len(book)//4,3*len(book)//4-32,31))
    random.Random(20261130).shuffle(starts)
    controls = []
    for i in starts:
        ids = tuple(book[i:i+24])
        if ids in seen:
            continue
        seen.add(ids)
        controls.append(dict(ids=list(ids),target=book[i+24]))
        if len(controls)==512:
            break
    if len(controls)!=512:
        raise ValueError("insufficient fresh prose controls")
    result = link(a.model,specs,final,controls,a.out,device=a.device,max_modified_weights=100000)
    print("LINK",result["passed"],result.get("final_scores"),result.get("reason"),flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()