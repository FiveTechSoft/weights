"""Read-only prospective audit of the accepted five-skill native checkpoint.

No fitting, candidate selection or model changes. Measure format transfer,
ordinary arithmetic, and paired next-token loss on a separate prose corpus.
"""
import argparse
import hashlib
import itertools
from pathlib import Path
import random
import sys
import tempfile

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from engine.native_link_replay import replay, verified_archive  # noqa: E402
from engine.pretrained_decoder import Decoder  # noqa: E402
from engine.repair_patch import model_id  # noqa: E402
from engine.verified_model import Examples, distinct, write_json  # noqa: E402

PREFIX = "6348c602f0daf38bfbef821d4f749385868c20c1677aa7d8b2235e4476ac0c2c"
ARCHIVE = "bbc33d1709d938687f69d86e846c4e3dabd1d5d0bc8e425aa71536ae73c7c7f1"
AUSTEN = "48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163"


def suites(tok, prose):
    def encode(text):
        return tok.encode(text, add_special_tokens=False, verbose=False)

    def row(prompt, answer):
        ids = encode(prompt)
        whole = encode(prompt + answer)
        if whole[:-1] != ids or len(whole) != len(ids)+1:
            raise ValueError("answer must extend prompt by one token: " + repr((prompt, answer)))
        return dict(ids=ids, target=whole[-1])

    data = {}
    for skill, entity, field, answer, canonical in (
        ("a","Loran","registry status"," gold","File {i}. Loran registry status:"),
        ("b","Tarin","registry status"," silver","File {i}. Tarin registry status:"),
        ("doran","Doran","cargo category"," copper","Entry {i}. Doran cargo category:"),
    ):
        templates = {
            "canonical": canonical,
            "reordered": "{entity} {field} (record {i}):",
            "question": "For record {i}, what is the {field} of {entity}? Answer:",
        }
        for kind, template in templates.items():
            data[skill+":"+kind] = [
                row(template.format(i=i,entity=entity,field=field), answer)
                for i in range(9200,9232)
            ]
    for skill, prefix, symbols, answers, law in (
        ("neral","Card",("bronze","coral","ivory","pearl","slate"),
         (" north"," south"," east"," west"," home"),(2,3,2)),
        ("sorel","Ledger",("amber","cedar","maple"),(" red"," blue"," green"),(1,1,1)),
    ):
        m = len(symbols)
        templates = {
            "canonical": "{prefix} {i}. {name} {left} {b} / {left} {b}",
            "single": "{prefix} {i}. {name} {left} {b}",
            "question": "Record {i}: What is {name} of {left} and {b}? Answer:",
        }
        for kind, template in templates.items():
            data[skill+":"+kind] = [
                row(template.format(prefix=prefix,i=i,name=skill.title(),left=symbols[a],b=b),
                    answers[(law[0]*a+law[1]*b+law[2])%m])
                for a,b in itertools.product(range(m),repeat=2) for i in range(82000,82006)
            ]
    data["ordinary:addition"] = [row(f"{a}+{b}=",str(a+b))
                                 for a,b in itertools.product(range(10),repeat=2) if a+b<10]
    data["ordinary:subtraction"] = [row(f"{a}-{b}=",str(a-b))
                                    for a,b in itertools.product(range(10),repeat=2) if a>=b]
    # Nonoverlapping windows from a different author, not the Shakespeare fit corpus.
    tokens = encode(prose)
    starts = list(range(0,len(tokens)-41,41))
    random.Random(20261130).shuffle(starts)
    rows, seen = [], set()
    for i in starts:
        ids = tuple(tokens[i:i+40])
        if ids in seen:
            continue
        seen.add(ids)
        rows.append(dict(ids=list(ids),target=tokens[i+40]))
        if len(rows)==1024:
            break
    if len(rows)!=1024:
        raise ValueError("not enough separate prose windows")
    data["ordinary:austen"] = rows
    return data


@torch.inference_mode()
def measure(rt, data):
    out = {}
    for key, dataset in data.items():
        scored = {}
        for ids, targets in dataset.batches:
            logits = rt.forward(ids)[0][:,-1].float()
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            losses = F.cross_entropy(logits,targets,reduction="none")
            for seq, target, pred, loss in zip(ids.tolist(),targets.tolist(),
                                                logits.argmax(-1).tolist(),losses.tolist()):
                scored[tuple(seq)] = (pred==target,loss)
        out[key] = scored
    return out


def compare(before, after):
    if set(before)!=set(after) or not before:
        raise ValueError("paired evaluation keys differ")
    n = len(before)
    original = sum(x[0] for x in before.values())
    candidate = sum(x[0] for x in after.values())
    lost = sum(before[k][0] and not after[k][0] for k in before)
    gained = sum(not before[k][0] and after[k][0] for k in before)
    b = sum(x[1] for x in before.values())/n
    c = sum(x[1] for x in after.values())/n
    return dict(total=n,base_correct=original,candidate_correct=candidate,
                lost_original_hits=lost,gained_hits=gained,base_nll=b,candidate_nll=c,delta_nll=c-b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--archive",required=True,type=Path)
    p.add_argument("--austen",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--device",default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.out.exists():
        raise FileExistsError(args.out)
    raw = args.austen.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=AUSTEN:
        raise ValueError("wrong Austen corpus")
    source_hash = model_id(args.model)
    tok = AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    rows = suites(tok,raw.decode("utf-8-sig"))
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"candidate"
        with verified_archive(args.archive,ARCHIVE) as root:
            result = replay(args.model,root,target)
        if result["model_sha256"]!=PREFIX:
            raise ValueError("wrong five-skill model")
        rt = Decoder(args.model,args.device)
        data = {k:Examples(v,rt.config) for k,v in rows.items()}
        distinct(data.values())
        before = measure(rt,data)
        del rt
        rt = Decoder(target/"model",args.device)
        after = measure(rt,data)
        del rt
        if model_id(target/"model")!=PREFIX or model_id(args.model)!=source_hash:
            raise RuntimeError("model changed during audit")
    report = dict(source_sha256=source_hash,model_sha256=PREFIX,corpus_sha256=AUSTEN,
                  results={k:compare(before[k],after[k]) for k in data},
                  scope="single-token greedy and NLL; descriptive, not broad intelligence certification")
    args.out.mkdir(parents=True,exist_ok=False)
    write_json(args.out/"report.json",report)
    print("GENERALIZATION",report,flush=True)


if __name__=="__main__":
    main()
