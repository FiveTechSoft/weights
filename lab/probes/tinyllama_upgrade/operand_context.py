"""V4-KV: pre-answer, role-aligned operand key/value causal oracle. No weight edits."""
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
SEED = 20261211
LAYERS = tuple(range(14, 22))
ARMS = ("original", "direct", "kv", "wrong", "random")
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
    # Reconstruct the frozen V4-Q cohort as well; do not reuse its 64 pairs.
    rng = random.Random(20261210)
    for lo, hi in ((10,99),(100,999)):
        for _ in range(32):
            while True:
                pair = tuple(sorted(rng.sample(range(lo,hi+1),2),reverse=True))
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


def role_spans(question, operands, form):
    # Return lexical spans ordered by semantic roles: minuend, subtrahend.
    pattern = (r"What remains when ([0-9]+) is subtracted from ([0-9]+)\?"
               if form=="original" else r"What is ([0-9]+) minus ([0-9]+)\?")
    match = re.fullmatch(pattern,question)
    if not match:
        raise ValueError("unexpected question template")
    groups = (2,1) if form=="original" else (1,2)
    if [int(match[g]) for g in groups] != operands:
        raise ValueError("operand role mismatch")
    return [match.span(g) for g in groups]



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
    assert len(previous_pairs()) == 664
    pairs = {tuple(r["operands"]) for r in rows}
    assert len(pairs) == 64 and not pairs & previous_pairs()
    assert all(r["gold"] != rows[r["wrong_id"]]["gold"] and r["width"] == rows[r["wrong_id"]]["width"] for r in rows)
    assert judge(" 42.", "delimiter") == 42 and judge("42", "cap") is None
    assert judge("42 because", "delimiter") is None
    assert paired([False]*8,[True]*8)["p"] == 2/256
    assert role_spans("What remains when 43 is subtracted from 76?", [76,43], "original") == [(40,42),(18,20)]
    assert role_spans("What is 76 minus 43?", [76,43], "direct") == [(8,10),(17,19)]
    print("V4KV_SELF_TEST PASS")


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

    def operand_prompt(row, form):
        question = row[form]
        user = INSTRUCTION + "\n" + question
        text = tok.apply_chat_template([dict(role="user",content=user)],
                                      tokenize=False,add_generation_prompt=True)+CUE
        start = text.index(question)
        if text.count(question)!=1 or not tok.is_fast:
            raise ValueError("require unique question and fast tokenizer offsets")
        enc = tok(text,add_special_tokens=False,return_offsets_mapping=True)
        ids = enc.input_ids
        if ids!=prompt(question):
            raise ValueError("tokenization parity")
        roles = []
        for lo,hi in role_spans(question,row["operands"],form):
            lo+=start
            hi+=start
            positions=[i for i,(l,r) in enumerate(enc.offset_mapping) if l<hi and r>lo]
            covered={j for i in positions for j in range(max(lo,enc.offset_mapping[i][0]),
                                                         min(hi,enc.offset_mapping[i][1]))}
            if not positions or covered!=set(range(lo,hi)):
                raise ValueError("incomplete operand offset coverage")
            roles.append(positions)
        if set(roles[0]) & set(roles[1]):
            raise ValueError("overlapping role token positions")
        return ids, roles

    @torch.inference_mode()
    def forward(ids, positions=None, capture=False, replacement=None, randomize=False, nonce=0):
        captured={}
        norms={}
        visits=set()
        handles=[]
        positions=[] if positions is None else positions

        def hook(layer,kind):
            key=(layer,kind)
            def apply(_module,_args,output):
                if key in visits or output.ndim!=3 or output.shape[:2]!=(1,len(ids)):
                    raise ValueError("K/V projection visit/schema")
                visits.add(key)
                old=output[0,positions].detach()
                if not torch.isfinite(old).all():
                    raise ValueError("nonfinite operand states")
                if capture:
                    captured[key]=old.clone()
                if replacement is None:
                    return None
                src=replacement[key]
                if src.shape!=old.shape:
                    raise ValueError("operand state shape mismatch")
                d=src-old
                if randomize:
                    rng=torch.Generator(device="cpu").manual_seed(SEED+nonce*64+layer*2+int(kind=="v_proj"))
                    noise=torch.randn(d.shape,generator=rng).to(d)
                    d=noise*(d.norm(dim=-1,keepdim=True)/noise.norm(dim=-1,keepdim=True).clamp_min(1e-12))
                new=old+d if randomize else src
                if not torch.isfinite(new).all():
                    raise ValueError("nonfinite operand replacement")
                norms[f"{layer}:{kind}"]=(new-old).norm(dim=-1).tolist()
                result=output.clone()
                result[0,positions]=new
                return result
            return apply

        expected={(l,k) for l in LAYERS for k in ("k_proj","v_proj")}
        try:
            if capture or replacement is not None:
                if not positions or len(positions)!=len(set(positions)) or max(positions)>=len(ids):
                    raise ValueError("invalid operand positions")
                for layer,kind in sorted(expected):
                    module=getattr(model.model.layers[layer].self_attn,kind)
                    handles.append(module.register_forward_hook(hook(layer,kind)))
            x=torch.tensor([ids],dtype=torch.long,device=args.device)
            z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).logits[0,-1].float()
            if not torch.isfinite(z).all() or ((capture or replacement is not None) and visits!=expected):
                raise ValueError("forward parity/finite failure")
            return z,captured,norms
        finally:
            for h in handles:
                h.remove()

    # Preflight all role alignments before inspecting arithmetic outcomes.
    encoded={}
    for row in rows:
        a,ap=operand_prompt(row,"original")
        b,bp=operand_prompt(row,"direct")
        if [len(p) for p in ap]!=[len(p) for p in bp]:
            raise ValueError("same-operand token count mismatch")
        if [[a[i] for i in p] for p in ap]!=[[b[i] for i in p] for p in bp]:
            raise ValueError("same-operand token identity mismatch")
        encoded[row["id"]]=(a,ap,b,bp)
    for row in rows:
        _,ap,_,_=encoded[row["id"]]
        _,_,_,wp=encoded[row["wrong_id"]]
        if [len(p) for p in ap]!=[len(p) for p in wp]:
            raise ValueError("wrong-source operand token count mismatch")
    write(out/"alignment.json",{str(k):v for k,v in encoded.items()})

    checks=[]
    for row in (rows[0],rows[32]):
        ids,roles,_,_=encoded[row["id"]]
        pos=roles[0]+roles[1]
        z,_,_=forward(ids)
        c,states,_=forward(ids,positions=pos,capture=True)
        replay,_,_=forward(ids,positions=pos,replacement=states)
        errors=[float((z-c).abs().max()),float((z-replay).abs().max())]
        checks.append(errors)
        if max(errors)>1e-5 or int(z.argmax())!=int(replay.argmax()):
            raise ValueError("capture/self-replay parity")
    write(out/"parity.json",checks)

    def generate(ids,arm,positions=None,source=None,wrong=None,rid=0):
        gen=[]
        raw=""
        stop="cap"
        trace=[]
        for _ in range(8):
            prefix=ids+gen
            if arm in ("kv","wrong","random"):
                logits,_,norms=forward(prefix,positions=positions,
                      replacement=wrong if arm=="wrong" else source,
                      randomize=arm=="random",nonce=rid)
                trace.append(norms)
            else:
                logits,_,_=forward(prefix)
            n=int(logits.argmax())
            gen.append(n)
            if n in eos:
                stop="eog"
                break
            raw=tok.decode(gen,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            if re.search(r"[0-9][^0-9]",raw):
                stop="delimiter"
                break
        return dict(prompt_ids=ids,generated_ids=gen,text=raw,stop=stop,
                    answer=judge(raw,stop),replacement_norms=trace)

    qualification = [dict(gold=n, **generate(prompt(f"Copy this integer exactly: {n}."),"original"))
                     for n in range(401,421)]
    write(out/"qualification.json",qualification)
    hits = sum(r["answer"]==r["gold"] for r in qualification)
    if hits < 19:
        write(out/"report.json",dict(status="FORMAT_NOT_ADMITTED",qualification=hits,weights_modified=False))
        return
    records = []
    for row in rows:
        a,ap,b,bp=encoded[row["id"]]
        _,_,w,wp=encoded[row["wrong_id"]]
        # Capture once, before any answer token exists, then freeze these states.
        _,source,_=forward(b,positions=bp[0]+bp[1],capture=True)
        _,wrong,_=forward(w,positions=wp[0]+wp[1],capture=True)
        rec=dict(id=row["id"],width=row["width"],gold=row["gold"],wrong_id=row["wrong_id"])
        for arm in ARMS:
            rec[arm]=generate(b if arm=="direct" else a,arm,ap[0]+ap[1],source,wrong,row["id"])
        records.append(rec)
        write(out/"records.json", records)
        print("V4KV_PROGRESS",len(records),flush=True)
    metrics = {}
    for width in (2,3,"all"):
        rs = [r for r in records if width=="all" or r["width"]==width]
        metrics[str(width)] = {arm:dict(hits=sum(r[arm]["answer"]==r["gold"] for r in rs),
                        valid=sum(r[arm]["answer"] is not None for r in rs),total=len(rs)) for arm in ARMS}
    m = metrics["all"]
    bits = {arm:[r[arm]["answer"]==r["gold"] for r in records] for arm in ARMS}
    comparisons = {arm:paired(bits[arm],bits["kv"]) for arm in ("original","wrong","random")}
    retained = m["original"]["hits"]-comparisons["original"]["losses"]
    after = state_hash()
    gates = dict(source_gap=m["direct"]["hits"]-m["original"]["hits"]>=16,
                 valid=all(m[arm]["valid"]>=61 for arm in ARMS),
                 causal_gain=all(m["kv"]["hits"]-m[arm]["hits"]>=10 for arm in comparisons),
                 paired=all(x["p"]<.05/3 for x in comparisons.values()),
                 retention=m["original"]["hits"]>0 and retained/m["original"]["hits"]>=.98,
                 no_width_loss=all(metrics[str(w)]["kv"]["hits"]>=metrics[str(w)]["original"]["hits"] for w in (2,3)),
                 unchanged=before==after)
    report = dict(protocol="v4kv-pre-answer-role-aligned-v1",status="KV_ORACLE_SUPPORTED" if all(gates.values()) else "KV_ORACLE_NOT_SUPPORTED",
                  weights_modified=False,gradient_steps=0,external_oracle=True,local_checkpoint=local,
                  model=args.model,revision=None if local else REV,source_state_sha256=before,
                  source_unchanged=before==after,qualification=hits,metrics=metrics,comparisons=comparisons,gates=gates)
    write(out/"report.json",report)
    print("V4KV_RESULT",json.dumps(report,sort_keys=True),flush=True)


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
