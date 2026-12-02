"""Prospective ten-skill extension. Run only after scale-5 acceptance."""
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
from engine.verified_model import read_json  # noqa: E402
from run import materials  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--expected-prefix-sha", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    previous = read_json(a.archive / "report.json")
    if (previous.get("passed") is not True or len(previous["stages"]) != 5
            or previous["model_sha256"] != a.expected_prefix_sha):
        raise ValueError("accepted and independently pinned five-skill checkpoint required")
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)

    def encode(s):
        return tok.encode(s, add_special_tokens=False, verbose=False)

    def word(s):
        ids = encode(s)
        if len(ids) != 1:
            raise ValueError("expected single answer token: " + s)
        return ids[0]

    repairs = {
        "repair-a": ("File {i}. Loran registry status:", " gold"),
        "repair-b": ("File {i}. Tarin registry status:", " silver"),
        "repair-d": ("Entry {i}. Doran cargo category:", " copper"),
        "repair-e": ("Memo {i}. Fenor storage class:", " glass"),
        "repair-f": ("Ticket {i}. Malen routing group:", " river"),
        "repair-g": ("Notice {i}. Riven access code:", " stone"),
    }
    modular = {
        "neral": ("Card", ("bronze","coral","ivory","pearl","slate"),
                  (" north"," south"," east"," west"," home"), (2,3,2)),
        "sorel": ("Ledger", ("amber","cedar","maple"), (" red"," blue"," green"), (1,1,1)),
        "taven": ("Voucher", ("oak","pine","birch"), (" sun"," moon"," star"), (2,1,0)),
        "mirel": ("Sheet", ("iron","zinc","lead","tin"), (" spring"," summer"," autumn"," winter"), (1,3,2)),
    }

    def rows(name, start, n, novel=False):
        if name in repairs:
            template, label = repairs[name]
            return [dict(ids=encode(template.format(i=i)),target=word(label)) for i in range(start,start+n)]
        prefix, left, answers, law = modular[name]
        m = len(left)
        return [dict(ids=encode(f"{prefix} {i}. {name.title()} {left[x]} {y} / {left[x]} {y}"),
                     operands=[x,y],target=word(answers[(law[0]*x+law[1]*y+law[2])%m]))
                for x,y in itertools.product(range(m),repeat=2)
                if ((y==(3*x+1)%5) if name=="neral" else (x==y))==novel
                for i in range(start,start+n)]

    def suite(name, start):
        if name in modular:
            return {name+":heldout":rows(name,start,6,True),
                    name+":familiar":rows(name,start,6,False)}
        return {name+":heldout":rows(name,start,32)}

    prior, final = {}, {}
    for name, old3, old5, fresh in (
            ("repair-a",2700,3700,4700), ("repair-b",2700,3700,4700),
            ("neral",29500,39500,49500), ("repair-d",None,6100,7100),
            ("sorel",None,61000,71000)):
        prior.update(suite(name,old5))
        if old3 is not None:
            for key, values in suite(name,old3).items():
                prior[key].extend(values)
        final.update(suite(name,fresh))
    specs = []
    for i,name in enumerate(("repair-e","repair-f","repair-g","taven","mirel")):
        start = 80000 + 10000*i
        if name in repairs:
            cfg = materials(a.model,"repair-a",a.device)
            cfg.update(name=name,domain_gate=True,discovery=rows(name,start,32),
                       heldout=rows(name,start+1000,32))
        else:
            cfg = materials(a.model,"neral",a.device)
            cfg.update(name=name,output_tokens=[word(s) for s in modular[name][2]],
                       discovery=rows(name,start,8),heldout=rows(name,start+1000,6,True),
                       familiar=rows(name,start+1000,6))
        specs.append(cfg)
        final.update(suite(name,start+2000))

    book = encode((ROOT/"lab/data/shakespeare_char/input.txt").read_text())

    def prose(length, stride, seed, n, end_padding):
        starts = list(range(len(book)//4,3*len(book)//4-end_padding,stride))
        random.Random(seed).shuffle(starts)
        out,seen = [],set()
        for i in starts:
            ids = tuple(book[i:i+length])
            if ids in seen:
                continue
            seen.add(ids)
            out.append(dict(ids=list(ids),target=book[i+length]))
            if len(out)==n:
                return out
        raise ValueError("insufficient prose controls")

    history = {"scale3":prose(24,31,20261130,512,32),
               "scale5":prose(32,37,20261201,512,40)}
    fresh = prose(40,43,20261202,1024,48)
    assert sum(map(len,prior.values()))==514
    assert sum(map(len,final.values()))==546
    result = link(a.model,specs,final,fresh,a.out,device=a.device,
                  max_modified_weights=230000,resume_archive=a.archive,
                  prior_acceptance=prior,prior_controls=history,
                  progress_dir=a.out.with_name(a.out.name+"_progress"))
    print("SCALE10",result["passed"],result.get("final_scores"),result.get("reason"),
          result.get("prior_final_retention"),result.get("historical_prose"),flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
