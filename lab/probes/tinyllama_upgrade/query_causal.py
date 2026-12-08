"""V4-Q: same-model, pre-RoPE late query causal oracle. No weight edits."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

BASE = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
REV = "af8e934848d8dd00074cc2cd8a40a9b05c3b011e"
SEED = 20261210
LAYERS = tuple(range(14, 22))
ARMS = ("original", "direct", "query", "wrong", "random")
INSTRUCTION = "Calculate the answer. You may reason briefly. End your response with FINAL: <integer>."
CUE = "The answer is "


def previous_pairs():
    used = set()
    for seed in (20261208, 20261209):
        rng = random.Random(seed)
        for lo, hi in ((10, 99), (100, 999), (10, 99)):
            for _ in range(100):
                while True:
                    pair = tuple(sorted(rng.sample(range(lo, hi+1), 2), reverse=True))
                    if pair not in used:
                        used.add(pair)
                        break
    return used


def cohort():
    used = previous_pairs()
    rng = random.Random(SEED)
    rows = []
    for width, lo, hi in ((2, 10, 99), (3, 100, 999)):
        for _ in range(32):
            while True:
                a, b = sorted(rng.sample(range(lo, hi+1), 2), reverse=True)
                if (a, b) not in used:
                    used.add((a, b))
                    break
            rows.append(dict(id=len(rows), width=width, operands=[a, b], gold=a-b,
                             original=f"What remains when {b} is subtracted from {a}?",
                             direct=f"What is {a} minus {b}?"))
    for i, row in enumerate(rows):
        row["wrong_id"] = next(rows[(i+j)%len(rows)]["id"] for j in range(1, len(rows))
                               if rows[(i+j)%len(rows)]["width"] == row["width"]
                               and rows[(i+j)%len(rows)]["gold"] != row["gold"])
    return rows


def judge(raw, stop):
    m = re.fullmatch(r"\s*([+-]?[0-9]+)\s*\.?\s*", raw)
    return int(m[1]) if m and stop != "cap" else None


def paired(a, b):
    wins = sum(not x and y for x, y in zip(a, b, strict=True))
    losses = sum(x and not y for x, y in zip(a, b, strict=True))
    n = wins + losses
    p = min(1., 2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
    return dict(wins=wins, losses=losses, p=p)


def write(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def self_test():
    rows = cohort()
    assert len(previous_pairs()) == 600
    pairs = {tuple(r["operands"]) for r in rows}
    assert len(pairs) == 64 and not pairs & previous_pairs()
    assert all(r["gold"] != rows[r["wrong_id"]]["gold"] and r["width"] == rows[r["wrong_id"]]["width"] for r in rows)
    assert judge(" 42.", "delimiter") == 42 and judge("42", "cap") is None
    assert judge("42 because", "delimiter") is None
    assert paired([False]*8,[True]*8)["p"] == 2/256
    print("V4Q_SELF_TEST PASS")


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
        raise ValueError("use pinned public base or local checkpoint")
    kwargs = dict(trust_remote_code=False, local_files_only=local)
    if not local:
        kwargs["revision"] = REV
    tok = AutoTokenizer.from_pretrained(args.model, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32,
                  attn_implementation="eager", **kwargs).to(args.device).eval()
    model.requires_grad_(False)
    if model.config.model_type != "llama" or model.config.num_hidden_layers != 22 or model.config.hidden_size != 2048:
        raise ValueError("unexpected recipient architecture")
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos,int) else set(eos or [])
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    if not eos:
        raise ValueError("missing EOG")

    def state_hash():
        h = hashlib.sha256()
        for name, p in sorted(model.state_dict().items()):
            x = p.detach().cpu().contiguous()
            h.update(json.dumps([name,list(x.shape),str(x.dtype)]).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        return h.hexdigest()

    before = state_hash()

    def prompt(question):
        user = INSTRUCTION + "\n" + question
        text = tok.apply_chat_template([dict(role="user",content=user)], tokenize=False,
                                       add_generation_prompt=True)
        return tok.encode(text+CUE, add_special_tokens=False)

    @torch.inference_mode()
    def forward(ids, capture=False, replacement=None, randomize=False, nonce=0):
        captured = {}
        norms = {}
        visits = set()
        handles = []

        def hook(layer):
            def apply(_module, _args, output):
                if layer in visits or output.ndim != 3 or output.shape[:2] != (1,len(ids)):
                    raise ValueError("q_proj visit/schema")
                visits.add(layer)
                old = output[0,-1].detach()
                if not torch.isfinite(old).all():
                    raise ValueError("nonfinite query")
                if capture:
                    captured[layer] = old.clone()
                if replacement is None:
                    return None
                source = replacement[layer]
                if source.shape != old.shape:
                    raise ValueError("query shape mismatch")
                d = source-old
                if randomize:
                    rng = torch.Generator(device="cpu").manual_seed(SEED+nonce*32+layer)
                    direction = torch.randn(d.shape, generator=rng).to(d)
                    d = direction * (d.norm()/direction.norm().clamp_min(1e-12))
                new = old+d if randomize else source
                if not torch.isfinite(new).all():
                    raise ValueError("nonfinite replacement")
                norms[layer] = float((new-old).norm())
                result = output.clone()
                result[0,-1] = new
                return result
            return apply

        try:
            if capture or replacement is not None:
                for layer in LAYERS:
                    handles.append(model.model.layers[layer].self_attn.q_proj.register_forward_hook(hook(layer)))
            x = torch.tensor([ids], dtype=torch.long, device=args.device)
            z = model(input_ids=x, attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
            if not torch.isfinite(z).all() or ((capture or replacement is not None) and visits != set(LAYERS)):
                raise ValueError("forward parity/finite failure")
            return z, captured, norms
        finally:
            for h in handles:
                h.remove()

    # Capture and self-replacement must be functionally inert.
    checks = []
    for row in (rows[0], rows[32]):
        ids = prompt(row["original"])
        z,_,_ = forward(ids)
        c,qs,_ = forward(ids,capture=True)
        replay,_,_ = forward(ids,replacement=qs)
        errors = [float((z-c).abs().max()),float((z-replay).abs().max())]
        checks.append(errors)
        if max(errors) > 1e-5 or int(z.argmax()) != int(replay.argmax()):
            raise ValueError("capture/self-replay parity")
    write(out/"parity.json", checks)

    def generate(ids, arm, direct_ids=None, wrong_ids=None, rid=0):
        gen = []
        raw = ""
        stop = "cap"
        trace = []
        for step in range(8):
            prefix = ids+gen
            if arm in ("query","wrong","random"):
                src = wrong_ids if arm == "wrong" else direct_ids
                _,qs,_ = forward(src+gen,capture=True)
                logits,_,norms = forward(prefix,replacement=qs,randomize=arm=="random",nonce=rid*8+step)
                trace.append(norms)
            else:
                logits,_,_ = forward(prefix)
            n = int(logits.argmax())
            gen.append(n)
            if n in eos:
                stop = "eog"
                break
            raw = tok.decode(gen,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            if re.search(r"[0-9][^0-9]",raw):
                stop = "delimiter"
                break
        return dict(prompt_ids=ids, generated_ids=gen, text=raw, stop=stop,
                    answer=judge(raw,stop), replacement_norms=trace)

    qualification = [dict(gold=n, **generate(prompt(f"Copy this integer exactly: {n}."),"original"))
                     for n in range(401,421)]
    write(out/"qualification.json",qualification)
    hits = sum(r["answer"]==r["gold"] for r in qualification)
    if hits < 19:
        write(out/"report.json",dict(status="FORMAT_NOT_ADMITTED",qualification=hits,weights_modified=False))
        return
    records = []
    for row in rows:
        a = prompt(row["original"])
        b = prompt(row["direct"])
        w = prompt(rows[row["wrong_id"]]["direct"])
        rec = dict(id=row["id"], width=row["width"], gold=row["gold"])
        for arm in ARMS:
            rec[arm] = generate(b if arm=="direct" else a,arm,b,w,row["id"])
        records.append(rec)
        write(out/"records.json", records)
        print("V4Q_PROGRESS",len(records),flush=True)
    metrics = {}
    for width in (2,3,"all"):
        rs = [r for r in records if width=="all" or r["width"]==width]
        metrics[str(width)] = {arm:dict(hits=sum(r[arm]["answer"]==r["gold"] for r in rs),
                        valid=sum(r[arm]["answer"] is not None for r in rs),total=len(rs)) for arm in ARMS}
    m = metrics["all"]
    bits = {arm:[r[arm]["answer"]==r["gold"] for r in records] for arm in ARMS}
    comparisons = {arm:paired(bits[arm],bits["query"]) for arm in ("original","wrong","random")}
    retained = m["original"]["hits"]-comparisons["original"]["losses"]
    after = state_hash()
    gates = dict(source_gap=m["direct"]["hits"]-m["original"]["hits"]>=16,
                 valid=all(m[arm]["valid"]>=61 for arm in ARMS),
                 causal_gain=all(m["query"]["hits"]-m[arm]["hits"]>=10 for arm in comparisons),
                 paired=all(x["p"]<.05/3 for x in comparisons.values()),
                 retention=m["original"]["hits"]>0 and retained/m["original"]["hits"]>=.98,
                 no_width_loss=all(metrics[str(w)]["query"]["hits"]>=metrics[str(w)]["original"]["hits"] for w in (2,3)),
                 unchanged=before==after)
    report = dict(protocol="v4q-pre-rope-query-oracle-v1",status="QUERY_ORACLE_SUPPORTED" if all(gates.values()) else "QUERY_ORACLE_NOT_SUPPORTED",
                  weights_modified=False,gradient_steps=0,external_oracle=True,local_checkpoint=local,
                  model=args.model,revision=None if local else REV,source_state_sha256=before,
                  source_unchanged=before==after,qualification=hits,metrics=metrics,comparisons=comparisons,gates=gates)
    write(out/"report.json",report)
    print("V4Q_RESULT",json.dumps(report,sort_keys=True),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--model",default=BASE)
    p.add_argument("--device",choices=("cpu","cuda:0","cuda:1"),default="cpu")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.self_test:
        self_test()
    elif args.out:
        run(args)
    else:
        p.error("provide --self-test or --out")
