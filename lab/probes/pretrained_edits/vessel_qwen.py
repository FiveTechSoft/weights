"""Vessel/Balance integration diagnostic on pinned Qwen; never writes model weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from engine.repair_patch import model_id
from engine.vessel_measure import measure_doses

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
MODEL_SHA = "584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a"
LAYER = 20
DOSES = [0., .125, .25, .5, 1.]
FACTS = (
    ("Zavrenok", "red"), ("Telmavix", "blue"), ("Rulzenap", "green"),
    ("Kovmirel", "black"), ("Fensudak", "white"), ("Javtorek", "red"),
    ("Mivralun", "blue"), ("Deksorin", "green"), ("Pelnuvak", "black"),
    ("Wexdarim", "white"),
)
LEARN = ("The registered color of {entity} is", "The color assigned to {entity} is")
DEV = ("The listed color for {entity} is", "For {entity}, the assigned color is")
CALIBRATION = (
    "Seven minus two is ", "Three times three is ", "Five plus four is ",
    "The square of two is ", "Eight divided by two is ", "Zero plus six is ",
    "def first(items):\n    return items[0]",
    "def add(a, b):\n    return a + b",
    "def negate(n):\n    return -n",
    "for item in items:\n    print(item)",
    "def empty_dict():\n    return {}",
    "if a == b:\n    print('equal')",
)
MATH = tuple((f"{a} {op} {b} = ", str(c)) for a, op, b, c in (
    (1, "+", 2, 3), (2, "+", 4, 6), (4, "+", 3, 7), (3, "+", 5, 8),
    (9, "-", 4, 5), (7, "-", 3, 4), (6, "-", 5, 1), (8, "-", 6, 2),
    (2, "*", 3, 6), (3, "*", 2, 6), (4, "*", 2, 8), (2, "*", 2, 4),
))
CODE = (
    ("def identity(x):\n    return", " x"),
    ("def square(x):\n    return x *", " x"),
    ("def absolute(x):\n    return", " abs"),
    ("def length(items):\n    return", " len"),
    ("def total(items):\n    return", " sum"),
    ("def smallest(items):\n    return", " min"),
    ("def largest(items):\n    return", " max"),
    ("def to_string(x):\n    return", " str"),
    ("def to_integer(x):\n    return", " int"),
    ("def to_float(x):\n    return", " float"),
    ("def to_list(x):\n    return", " list"),
    ("def to_tuple(x):\n    return", " tuple"),
)


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def row(tok, text, completion, family):
    ids = encode(tok, text)
    full = encode(tok, text + completion)
    if not ids or len(full) != len(ids)+1 or full[:-1] != ids:
        raise ValueError(f"unstable single-token completion: {text!r}")
    return dict(ids=ids, label=full[-1], text=text, completion=completion, family=family)


@torch.inference_mode()
def capture(model, block, ids):
    seen = []
    def hook(_module, args, output):
        seen.append((args[0][0].detach().double().clone(), output[0, -1].detach().double().clone()))
    handle = block.register_forward_hook(hook)
    try:
        x = torch.tensor([ids], dtype=torch.long)
        model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
    finally:
        handle.remove()
    if len(seen) != 1 or len(seen[0][0]) != len(ids):
        raise RuntimeError("capture mismatch")
    if not all(torch.isfinite(v).all() for v in seen[0]):
        raise ValueError("nonfinite capture")
    return seen[0]


def sha_tensor(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def fit_balanced(keys, targets, protect):
    k, y, p = [torch.as_tensor(z, dtype=torch.float64) for z in (keys, targets, protect)]
    if not all(torch.isfinite(z).all() for z in (k,y,p)):
        raise ValueError("nonfinite fit")
    if torch.any(p.norm(dim=1) == 0):
        raise ValueError("zero protected key")
    p = p / p.norm(dim=1, keepdim=True)
    _, s, vt = torch.linalg.svd(p, full_matrices=False)
    basis = vt[s > 1e-10*s[0]]
    gram = k @ k.T
    lam = .01*gram.diagonal().mean()
    if lam <= 0:
        raise ValueError("zero fit norm")
    left = y.T @ torch.linalg.solve(gram + lam*torch.eye(len(k), dtype=k.dtype), k)
    projected = left - (left @ basis.T) @ basis
    norm = left.norm()
    if norm <= 0 or projected.norm() <= 0:
        raise ValueError("degenerate delta")
    leak = float((projected @ p.T).norm()/(projected.norm()*p.norm()))
    if leak > 1e-7:
        raise RuntimeError("protected subspace projection failure")
    rng = torch.Generator(device="cpu").manual_seed(20261202)
    random = torch.randn(left.shape, generator=rng, dtype=torch.float64)
    random = random - (random @ basis.T) @ basis
    random = random * (projected.norm()/random.norm())
    edits = {"raw":left.float(), "balanced":projected.float(), "placebo":random.float()}
    stats = dict(protected_rank=len(basis), protected_tokens=len(p), ridge_lambda=float(lam),
                 retained_norm=float(projected.norm()/norm), fp64_relative_action=leak,
                 fp32_relative_action=float((edits["balanced"].double()@p.T).norm()/
                                             (edits["balanced"].double().norm()*p.norm())),
                 raw_relative_action=float((left@p.T).norm()/(norm*p.norm())),
                 norms={n:float(v.double().norm()) for n,v in edits.items()},
                 delta_sha256={n:sha_tensor(v) for n,v in edits.items()})
    return edits, stats


def self_test():
    k = torch.tensor([[1., 1., 0.], [1., 0., 1.]])
    y = torch.tensor([[1., 2.], [3., 1.]])
    p = torch.tensor([[1., 0., 0.], [2., 0., 0.]])
    edits, stats = fit_balanced(k,y,p)
    assert stats["protected_rank"] == 1
    assert torch.all(edits["balanced"][:,0] == 0)
    assert torch.all(edits["placebo"][:,0] == 0)
    assert abs(stats["norms"]["balanced"]-stats["norms"]["placebo"]) < 1e-6
    print("VESSEL_QWEN_SELF_TEST PASS")


def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(20261202)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol="vessel-qwen-v1",status="INCONCLUSIVE",source_sha256=MODEL_SHA,
                  model=MODEL,revision=REVISION,layer=LAYER,doses=DOSES,weights_written=False,
                  gradient_steps=0,heldout_scored=False,behavior_certified=False)
    def save(phase):
        report["phase"] = phase
        write(output/"report.json", report)
        print("VESSEL_QWEN_PHASE",phase,flush=True)
    try:
        save("source")
        root = Path(snapshot_download(MODEL, revision=REVISION,
                     allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root) != MODEL_SHA:
            raise ValueError("source fingerprint")
        tok = AutoTokenizer.from_pretrained(str(root),local_files_only=True,trust_remote_code=False)
        objective = [row(tok,"\n"+t.format(entity=e)," "+color,"objective")
                     for e,color in FACTS for t in DEV]
        preserve = [row(tok,q,a,"math") for q,a in MATH]+[row(tok,q,a,"code") for q,a in CODE]
        learn = []
        for e,color in FACTS:
            prefix = f"\nThe registered color of {e} is {color}.\n"
            for t in LEARN:
                q = t.format(entity=e)
                learn.append(dict(bare=encode(tok,"\n"+q),teacher=encode(tok,prefix+q)))
        calibration = [encode(tok,t) for t in CALIBRATION]
        groups = [tuple(r["bare"]) for r in learn]+[tuple(x) for x in calibration]+[
                 tuple(r["ids"]) for r in objective+preserve]
        if len(set(groups)) != len(groups) or len(objective)!=20 or len(preserve)!=24:
            raise ValueError("cohort overlap or incomplete cohort")
        write(output/"manifest.json",dict(learning=learn,calibration=calibration,
                                         objective=objective,preserve=preserve))
        model = AutoModelForCausalLM.from_pretrained(str(root),local_files_only=True,
                    trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
        if model.config.model_type!="qwen2" or model.config.num_hidden_layers!=24:
            raise ValueError("model configuration")
        block=model.model.layers[LAYER].mlp.down_proj
        name=f"model.layers.{LAYER}.mlp.down_proj.weight"
        if dict(model.named_parameters())[name] is not block.weight:
            raise ValueError("unexpected projection name")
        save("fit")
        keys,targets=[],[]
        for r in learn:
            kb,yb=capture(model,block,r["bare"])
            _,yt=capture(model,block,r["teacher"])
            keys.append(kb[-1])
            targets.append(yt-yb)
        protected=torch.cat([capture(model,block,ids)[0] for ids in calibration])
        edits,stats=fit_balanced(torch.stack(keys),torch.stack(targets),protected)
        if edits["raw"].shape!=block.weight.shape:
            raise ValueError("edit shape")
        report["geometry"]=stats
        report["arms"]={}
        labels=[r["label"] for r in objective+preserve]
        for arm,edit in edits.items():
            save(arm)
            result=measure_doses(model,{name:edit},DOSES,objective,preserve,
                                 max_kl=.05,max_relative_delta=.05,max_preserve_drop=.02)
            for d in result["details"]:
                pred=d["predictions"]
                d["math_hits"]=sum(pred[i]==labels[i] for i in range(20,32))
                d["code_hits"]=sum(pred[i]==labels[i] for i in range(32,44))
            base=next(d for d in result["details"] if d["dose"]==0)
            result["preservation_evidence_weak"]=min(base["math_hits"],base["code_hits"])<6
            report["arms"][arm]=result
            print("VESSEL_QWEN_ARM",arm,result["selected"],result["candidates"],flush=True)
        if len({r["model_state_sha256"] for r in report["arms"].values()})!=1 or model_id(root)!=MODEL_SHA:
            raise RuntimeError("cross-arm source/state changed")
        if any(report["arms"][arm]["selected"] is not None for arm in ("raw","balanced")):
            status="FEASIBLE_DEV_GAIN"
        else:
            status="NO_FEASIBLE_GAIN"
        report.update(status=status,source_unchanged=True,state_unchanged=True)
        save("complete")
        print("VESSEL_QWEN_RESULT",status,stats,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    elif args.output:
        run(args.output)
    else:
        parser.error("provide --self-test or --output")


if __name__=="__main__":
    main()
