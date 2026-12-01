"""Preregistered five-skill native link on stock Qwen2.5-0.5B."""
import argparse
import hashlib
import itertools
from pathlib import Path
import random
import sys

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.native_linker import link  # noqa: E402
from engine.verified_model import write_json  # noqa: E402
from run import materials  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--final-corpus", required=True, type=Path)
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
        if name.startswith("repair"):
            template, label = {
                "repair-a": ("File {i}. Loran registry status:", " gold"),
                "repair-b": ("File {i}. Tarin registry status:", " silver"),
                "repair-c": ("Archive {i}: alloy grade =", " gold"),
            }[name]
            return [dict(ids=encode(template.format(i=i)), target=answer(label))
                    for i in range(start, start+n)]
        neral = name == "neral"
        left = ("bronze", "coral", "ivory", "pearl", "slate") if neral else (
            "amber", "cedar", "lilac", "maple", "olive")
        labels = [answer(s) for s in (
            (" north", " south", " east", " west", " home") if neral else
            (" red", " blue", " green", " white", " black"))]
        prefix = "Card" if neral else "Record"
        return [dict(ids=encode(f"{prefix} {i}. {name.title()} {left[x]} {y} / {left[x]} {y}"),
                     operands=[x, y], target=labels[((2*x+3*y+2) if neral else (3*x+2*y+4))%5])
                for x,y in itertools.product(range(5), repeat=2)
                if (y == (((3*x+1) if neral else (2*x+2))%5)) == novel
                for i in range(start,start+n)]

    specs, final = [], {}
    for name in ("repair-a", "repair-b", "neral", "vesk", "repair-c"):
        cfg = materials(a.model, name, a.device)
        modular = name in ("neral", "vesk")
        stage_start = {"repair-a": 1700, "repair-b": 1700, "neral": 19500,
                       "vesk": 20500, "repair-c": 1800}[name]
        final_start = 40500 if modular else 4700
        n = 6 if modular else 32
        cfg["heldout"] = rows(name, stage_start, n, True)
        final[name+":heldout"] = rows(name, final_start, n, True)
        if modular:
            cfg["familiar"] = rows(name, stage_start, n, False)
            final[name+":familiar"] = rows(name, final_start, n, False)
        specs.append(cfg)
    raw = a.final_corpus.read_bytes()
    book = encode(raw.decode("utf-8-sig"))
    seen = {tuple(r["ids"]) for cfg in specs for k in (
        "discovery", "heldout", "familiar", "preservation", "sealed_preservation")
        for r in cfg.get(k, [])}
    seen.update(tuple(r["ids"]) for group in final.values() for r in group)
    starts = list(range(len(book)//4, 3*len(book)//4-32, 31))
    random.Random(20261201).shuffle(starts)
    controls = []
    for i in starts:
        ids = tuple(book[i:i+24])
        if ids in seen:
            continue
        seen.add(ids)
        controls.append(dict(ids=list(ids), target=book[i+24]))
        if len(controls) == 512:
            break
    if len(controls)!=512:
        raise ValueError("insufficient fresh prose controls")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out.with_suffix(".inputs.json"), {
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "final_tasks": final, "final_controls": controls,
        "max_modified_weights": 150000, "stage_order": [s["name"] for s in specs],
    })
    result = link(a.model,specs,final,controls,a.out,device=a.device,max_modified_weights=150000)
    print("STAGES", [(cfg["name"], r["passed"], r.get("reason"),
                       r.get("tasks"), r.get("preservation_before"), r.get("preservation_after"))
                      for cfg, r in zip(specs, result["stages"])], flush=True)
    print("PRESERVATION", result.get("preservation_before"),
          result.get("preservation_after"), result.get("preservation_loss"), flush=True)
    print("LINK",result["passed"],result.get("final_scores"),result.get("reason"),flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
