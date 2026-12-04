"""T5B: frozen-base paired wording diagnostic, no weight modification."""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from lab.probes.tinyllama_wsp import run_t1 as t
from lab.probes.tinyllama_wsp import verify_trace as v
from lab.probes.tinyllama_wsp.native_arithmetic import (
    inputs, prompt, generate, eos_ids, SOURCE, INSTRUCTION,
)

SEED=20261205
FORMS=("expression","original","direct","imperative")
DIGESTS={
    "manifest.json":"2a7a18bbb2cd1c22ee51030a744084df32370205921bb593132cac2f2b5c6107",
    "records.json":"da0f83656d2dbfe7c78811532f747cea0677c8532233f99074b0ac84b5dbc411",
    "report.json":"bb5aa43d991f1df813fc1e94834d3b038f9f4d96981e69c1deecad6640ac8b97",
}


def frozen(path):
    for name,digest in DIGESTS.items():
        if v.sha(path/name)!=digest:
            raise ValueError(f"T5A frozen digest: {name}")
    if v.read(path/"report.json")["status"]!="T5A_NATIVE_RESPONSE_NOT_SUPPORTED":
        raise ValueError("T5A closure")
    return v.read(path/"manifest.json")


def questions(a,b,op):
    if op=="-":
        return dict(expression=f"{a} - {b} = ?",original=f"What remains when {b} is subtracted from {a}?",
                    direct=f"What is {a} minus {b}?",imperative=f"Subtract {b} from {a}.")
    if op=="+":
        return dict(expression=f"{a} + {b} = ?",original=f"What is the sum of {a} and {b}?",
                    direct=f"What is {a} plus {b}?",imperative=f"Add {b} to {a}.")
    raise ValueError("operation")


def cohort(prior,old):
    excluded=set(t.DEMO_PAIRS)
    excluded.update(tuple(sorted(r["operands"])) for r in t.cohort()+prior+old)
    rng=np.random.default_rng(SEED)
    result=[]
    for i in range(32):
        while True:
            a,b=sorted(map(int,rng.integers(10,100,size=2)),reverse=True)
            pair=(b,a)
            if a!=b and pair not in excluded:
                excluded.add(pair)
                break
        for op in ("+","-"):
            result.append(dict(id=f"pair-{i:02d}-{op}",operands=[a,b],op=op,
                answer=a+b if op=="+" else a-b,
                users={k:INSTRUCTION+"\n"+q for k,q in questions(a,b,op).items()}))
    return result


def paired(a,b):
    if len(a)!=len(b):
        raise ValueError("paired denominator")
    wins=sum(x and not y for x,y in zip(a,b,strict=True))
    losses=sum(y and not x for x,y in zip(a,b,strict=True))
    n=wins+losses
    p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return dict(wins=wins,losses=losses,net=wins-losses,mcnemar_exact_p=p)


def self_test():
    rows=cohort([],[])
    assert len(rows)==64 and len({tuple(r["operands"]) for r in rows})==32
    assert all(len(r["users"])==4 for r in rows)
    assert paired([True,True,False],[False,False,True])["net"]==1
    assert paired([True]*8,[False]*8)["mcnemar_exact_p"]==2/256
    assert paired([True],[True])["mcnemar_exact_p"]==1.
    print("T5B_SELF_TEST PASS")


@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="tinyllama-t5b-operation-interface-v1",status="INCONCLUSIVE",
                weights_written=False,gradient_steps=0,donor_used=False)
    try:
        ref,prior,_=inputs(a.prior)
        old=frozen(a.t5a)
        rows=cohort(prior,old["test"])
        v.write(out/"manifest.json",rows)
        root,tok,model,meta=t.load("recipient")
        if meta["source_sha256"]!=SOURCE or meta["state_sha256"]!=ref["recipient"]["state_sha256"]:
            raise ValueError("recipient source/state")
        report["recipient"]=meta
        eos=eos_ids(tok,model)
        records={form:{} for form in FORMS}
        for r in rows:
            for form in FORMS:
                ids=prompt(tok,r["users"][form])
                rec=generate(model,tok,ids,eos)
                records[form][r["id"]]=dict(**rec,prompt_ids=ids,correct=rec["answer"]==r["answer"])
            print("T5B_PAIR",r["id"],flush=True)
        counts={op:{form:sum(records[form][r["id"]]["correct"] for r in rows if r["op"]==op)
                    for form in FORMS} for op in ("+","-")}
        pairs={}
        for op in ("+","-"):
            ids=[r["id"] for r in rows if r["op"]==op]
            base=[records["original"][k]["correct"] for k in ids]
            pairs[op]={form:paired([records[form][k]["correct"] for k in ids],base)
                       for form in FORMS if form!="original"}
        gates=dict(expression_ge_24=counts["-"]["expression"]>=24,
                   direct_ge_24=counts["-"]["direct"]>=24,
                   expression_gain_ge_8=pairs["-"]["expression"]["net"]>=8,
                   direct_gain_ge_8=pairs["-"]["direct"]["net"]>=8,
                   addition_preserved=pairs["+"]["direct"]["net"]>=-1)
        v.write(out/"records.json",records)
        t.verify(root,model,meta)
        inputs(a.prior);frozen(a.t5a)
        report.update(status="T5B_WORDING_SENSITIVITY_SUPPORTED" if all(gates.values()) else "T5B_WORDING_SENSITIVITY_NOT_SUPPORTED",
                      counts=counts,paired=pairs,gates=gates,source_unchanged=True,
                      records_sha256=v.sha(out/"records.json"),manifest_sha256=v.sha(out/"manifest.json"))
        v.write(out/"report.json",report)
        print("TINYLLAMA_T5B_RESULT",report["status"],counts,pairs,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        v.write(out/"report.json",report)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    for key in ("prior","t5a","out"):
        p.add_argument("--"+key,type=Path)
    a=p.parse_args()
    if a.self_test:
        self_test()
    elif all(getattr(a,k) is not None for k in ("prior","t5a","out")):
        run(a)
    else:
        p.error("provide paths or --self-test")
