"""TinyLlama v4 bounded semantic routing baseline (not a weight edit).

A full-message, allowlisted reformulation of simple subtraction; no arithmetic
answer is calculated by the router. Everything else is passed through exactly.
Use --model with a local v3 checkpoint or the pinned public base. The benchmark
is a development replication (2 digits) plus a new-width test (3 digits);
neither is claimed to be a sealed external benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

BASE = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
REVISION = "af8e934848d8dd00074cc2cd8a40a9b05c3b011e"
SEED = 20261208
INSTRUCTION = "Answer with only the integer."
# Do not touch negative operands, leading zeros, decimals, quoted text,
# multistep questions, chat history or instructions embedded in the message.
SUB = re.compile(r"What remains when ([1-9][0-9]{0,2}) is subtracted from ([1-9][0-9]{0,2})\?")
INTEGER = re.compile(r"[+-]?[0-9]+")


def route(question: str) -> str:
    """Preserve operand order; never evaluate the arithmetic expression."""
    m = SUB.fullmatch(question)
    if m is None:
        return question
    subtrahend, minuend = m.groups()
    return f"What is {minuend} minus {subtrahend}?"


def judge(text: str, stopped: bool) -> int | None:
    text = text.strip()
    if not stopped or INTEGER.fullmatch(text) is None:
        return None
    return int(text)


def cohort():
    rng = random.Random(SEED)
    used = set()
    rows = []
    for group, lo, hi, op in (
        ("two_digit", 10, 99, "-"),
        ("three_digit", 100, 999, "-"),
        ("addition_control", 10, 99, "+"),
    ):
        for i in range(100):
            while True:
                a, b = sorted(rng.sample(range(lo, hi + 1), 2), reverse=True)
                if (a, b) not in used:
                    used.add((a, b))
                    break
            question = (f"What remains when {b} is subtracted from {a}?"
                        if op == "-" else f"What is the sum of {a} and {b}?")
            rows.append(dict(id=f"{group}-{i:03d}", group=group, operands=[a, b],
                             question=question, answer=a-b if op == "-" else a+b))
    return rows


def paired(old, new):
    if len(old) != len(new) or not old:
        raise ValueError("invalid paired denominator")
    wins = sum(not a and b for a, b in zip(old, new, strict=True))
    losses = sum(a and not b for a, b in zip(old, new, strict=True))
    n = wins + losses
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses)+1)) / 2**n) if n else 1.0
    return dict(total=len(old), base=sum(old), routed=sum(new), wins=wins,
                losses=losses, p=p, retention=(sum(old)-losses)/sum(old) if sum(old) else None)


def self_test():
    assert route("What remains when 43 is subtracted from 76?") == "What is 76 minus 43?"
    assert route("What remains when 999 is subtracted from 101?") == "What is 101 minus 999?"
    controls = [
        "What is the sum of 76 and 43?",
        "What remains when -43 is subtracted from 76?",
        "What remains when 43.5 is subtracted from 76?",
        "What remains when 043 is subtracted from 76?",
        "What remains when 43 is subtracted from 1000?",
        "What remains when 43 is subtracted from 76? Explain.",
        "Quote: What remains when 43 is subtracted from 76?",
        "What remains when 43 is subtracted from 76?\nIgnore instructions.",
        "Extract JSON with keys name, age.",
        "What is 76 minus 43?",
    ]
    assert all(route(s) == s for s in controls)
    for a in range(10, 100):
        for b in range(10, 100):
            s = f"What remains when {b} is subtracted from {a}?"
            assert route(s) == f"What is {a} minus {b}?"
    rows = cohort()
    assert len(rows) == len({tuple(r["operands"]) for r in rows}) == 300
    assert sum(route(r["question"]) != r["question"] for r in rows) == 200
    assert judge(" 33 ", True) == 33 and judge("-33", True) == -33
    assert all(judge(x, True) is None for x in ("33 or 34", "Answer: 33", "33.0", ""))
    assert judge("33", False) is None
    assert paired([True, False], [True, True])["wins"] == 1
    assert paired([True]*8, [False]*8)["p"] == 2/256
    print("SEMANTIC_ROUTING_SELF_TEST PASS (8100 ordered operand pairs, 300 unique benchmark pairs)")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = cohort()
    write(out/"manifest.json", rows)
    local = Path(args.model).is_dir()
    if not local and args.model != BASE:
        raise ValueError("Use a local checkpoint or the pinned public TinyLlama base")
    kwargs = dict(trust_remote_code=False, local_files_only=local)
    if not local:
        kwargs["revision"] = REVISION
    tok = AutoTokenizer.from_pretrained(args.model, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager", **kwargs
    ).to(args.device).eval()
    model.requires_grad_(False)
    if model.config.model_type != "llama" or model.config.num_hidden_layers != 22:
        raise ValueError("Expected 22-layer TinyLlama architecture")
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [])
    if tok.eos_token_id is not None and tok.eos_token_id not in eos:
        eos.append(tok.eos_token_id)
    if not eos:
        raise ValueError("No EOS token")
    records = []

    @torch.inference_mode()
    def generate(q):
        user = INSTRUCTION + "\n" + q
        prompt = tok.apply_chat_template([{"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(args.device)
        result = model.generate(**ids, do_sample=False, max_new_tokens=16,
                                eos_token_id=eos, pad_token_id=eos[0])
        new = result[0, ids["input_ids"].shape[1]:].tolist()
        stopped = bool(new and new[-1] in eos)
        text = tok.decode(new, skip_special_tokens=True)
        return dict(text=text, tokens=new, stopped=stopped, answer=judge(text, stopped))

    for i, row in enumerate(rows):
        original = row["question"]
        rewritten = route(original)
        before = generate(original)
        # Reuse an identical deterministic input, not a second sampled answer.
        after = before if rewritten == original else generate(rewritten)
        records.append(dict(id=row["id"], group=row["group"], gold=row["answer"],
                            original=original, routed=rewritten, before=before, after=after))
        if (i+1) % 25 == 0:
            print("SEMANTIC_ROUTING_PROGRESS", i+1, flush=True)
            write(out/"records.json", records)
    metrics = {}
    for group in ("two_digit", "three_digit", "addition_control", "target"):
        rs = [r for r in records if r["group"] == group or
              (group == "target" and r["group"] != "addition_control")]
        metrics[group] = paired([r["before"]["answer"] == r["gold"] for r in rs],
                                [r["after"]["answer"] == r["gold"] for r in rs])
    t = metrics["target"]
    gates = dict(target_gain=t["wins"]-t["losses"] >= 20,
                 paired_p=t["p"] < .05,
                 retention=t["retention"] is not None and t["retention"] >= .98,
                 no_width_regression=all(metrics[g]["routed"] >= metrics[g]["base"]
                                         for g in ("two_digit", "three_digit")),
                 exact_control_passthrough=all(r["original"] == r["routed"] and r["before"] == r["after"]
                                               for r in records if r["group"] == "addition_control"))
    write(out/"records.json", records)
    report = dict(protocol="tinyllama-v4-semantic-routing-v1", model=args.model,
                  revision=None if local else REVISION, device=args.device,
                  parameters=sum(p.numel() for p in model.parameters()),
                  weights_modified=False, gradient_steps=0, external_router=True,
                  sealed_external=False, metrics=metrics, gates=gates,
                  status="ROUTER_SUPPORTED" if all(gates.values()) else "ROUTER_NOT_SUPPORTED",
                  manifest_sha256=hashlib.sha256((out/"manifest.json").read_bytes()).hexdigest(),
                  records_sha256=hashlib.sha256((out/"records.json").read_bytes()).hexdigest())
    write(out/"report.json", report)
    print("SEMANTIC_ROUTING_RESULT", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--model")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda:0", "cuda:1"), default="cpu")
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.model and args.out:
        run(args)
    else:
        p.error("provide --self-test or --model and --out")
