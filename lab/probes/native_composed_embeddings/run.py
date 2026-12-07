"""EVC1 fixed native composition experiment. No hooks, training or external inference memory."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import tempfile

import torch
from huggingface_hub import snapshot_download
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer

from engine.composed_embeddings import compose_rows, matched_controls

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
CONCEPTS = [("red","circle"),("blue","square"),("green","triangle"),("yellow","rectangle"),
            ("red","triangle"),("blue","rectangle"),("green","circle"),("yellow","square")]
ALIASES = [f"<wsp_object_{i}>" for i in range(8)]
PROTECTION = [
    "The sun rises in the east and sets in the west.",
    "Water freezes at zero degrees Celsius.",
    "The capital of France is",
    "A cat is a small domesticated animal.",
    "Two plus three equals",
    "The Earth revolves around the Sun.",
    "A bicycle has two wheels.",
    "The English word for a young dog is",
]
FRAMES = [
    "{attr} of {obj}:",
    "What is the {attr} of {obj}? Answer:",
    "Object: {obj}. Its {attr} is",
]


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def old_state(model, excluded):
    # Hash all parameter/buffer bytes, excluding only explicitly allocated rows.
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    ptrs = {emb.data_ptr(),head.data_ptr()}
    result = {}
    for name,p in model.state_dict().items():
        if p.data_ptr() in ptrs:
            h = hashlib.sha256()
            start = 0
            for i in sorted(excluded):
                h.update(p[start:i].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                start = i+1
            h.update(p[start:].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
            result[name] = h.hexdigest()
        else:
            result[name] = tensor_sha(p)
    return result


def prompt(frame, attr, obj):
    index = ("color","shape").index(attr)
    demo = [("orange oval",("orange","oval")),("purple star",("purple","star"))]
    render = lambda o: frame.format(attr=attr,obj=o)
    return "\n".join([render(o)+" "+v[index] for o,v in demo]+[render(obj)])


@torch.inference_mode()
def generate(model,tok,text):
    ids = tok(text,return_tensors="pt",add_special_tokens=False).input_ids
    out = model.generate(ids,max_new_tokens=8,do_sample=False,
                         pad_token_id=tok.eos_token_id,use_cache=True)
    suffix = out[0,ids.shape[1]:].tolist()
    decoded = tok.decode(suffix,skip_special_tokens=True)
    lines = [s.strip() for s in decoded.splitlines() if s.strip()]
    answer = lines[0].rstrip(".!?").strip().lower() if lines else ""
    return dict(ids=suffix,completion=decoded,answer=answer)


@torch.inference_mode()
def eval_questions(model,tok,canonical=False,logits=False,old_ids=None):
    rows = []
    for i,concept in enumerate(CONCEPTS):
        obj = " ".join(concept) if canonical else ALIASES[i]
        for j,attr in enumerate(("color","shape")):
            for k,frame in enumerate(FRAMES):
                text = prompt(frame,attr,obj)
                rec = generate(model,tok,text)
                rec.update(concept=i,attribute=attr,frame=k,expected=concept[j],
                           correct=rec["answer"]==concept[j])
                if logits:
                    x = tok(text,return_tensors="pt",add_special_tokens=False).input_ids
                    v = model(x,use_cache=False).logits[0,-1].index_select(0,old_ids)
                    rec["old_logits_sha256"] = tensor_sha(v)
                rows.append(rec)
    return rows


@torch.inference_mode()
def protection(model,tok,old_ids):
    rows = []
    for text in PROTECTION:
        x = tok(text,return_tensors="pt",add_special_tokens=False).input_ids
        lg = model(x,use_cache=False).logits[0]
        loss = torch.nn.functional.cross_entropy(lg[:-1],x[0,1:],reduction="sum")
        rows.append(dict(logits_sha256=tensor_sha(lg.index_select(1,old_ids)),
                         generated=generate(model,tok,text)["ids"],nll=float(loss),tokens=x.shape[1]-1))
    return rows


def totals(rows):
    return dict(total=sum(r["correct"] for r in rows),
                color=sum(r["correct"] for r in rows if r["attribute"]=="color"),
                shape=sum(r["correct"] for r in rows if r["attribute"]=="shape"))


def ppl(rows):
    return math.exp(sum(r["nll"] for r in rows)/sum(r["tokens"] for r in rows))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    root = Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=[
        "*.json","*.safetensors","*.txt","*.model","*.jinja"]))
    source_files = {}
    for p in sorted(root.iterdir()):
        if p.is_file():
            with p.open("rb") as fd:
                source_files[p.name] = hashlib.file_digest(fd,"sha256").hexdigest()
    tok = AutoTokenizer.from_pretrained(root,trust_remote_code=False,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(root,dtype=torch.float32,trust_remote_code=False,
                                                local_files_only=True,use_safetensors=True).eval()
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    tied = emb.data_ptr()==head.data_ptr()
    old_vocab = set(tok.get_vocab().values())
    old_ids = torch.tensor(sorted(old_vocab),dtype=torch.long)
    pairs = []
    for pair in CONCEPTS:
        ids = [tok.encode(" "+word,add_special_tokens=False) for word in pair]
        if any(len(x)!=1 or x[0] not in old_vocab for x in ids):
            raise ValueError(f"source attribute not a single original token: {pair}")
        pairs.append([x[0] for x in ids])
    if tok.add_tokens([AddedToken(s,normalized=False,lstrip=False,rstrip=False) for s in ALIASES])!=8:
        raise ValueError("alias allocation failed")
    alias = [tok.convert_tokens_to_ids(s) for s in ALIASES]
    if (len(set(alias))!=8 or set(alias)&old_vocab or min(alias)<0
            or max(alias)>=min(emb.shape[0],head.shape[0])
            or any(tok.encode(s,add_special_tokens=False)!=[i] for s,i in zip(ALIASES,alias))):
        raise ValueError("aliases must occupy only unused preallocated rows")
    # Verify all 48 bare prompts actually contain exactly one new symbol.
    for i,s in enumerate(ALIASES):
        for attr in ("color","shape"):
            for frame in FRAMES:
                ids = tok.encode(prompt(frame,attr,s),add_special_tokens=False)
                if [x for x in ids if x in alias]!=[alias[i]]:
                    raise ValueError("unexpected alias tokenization")
    source_hash = old_state(model,alias)
    before_emb = emb[alias].clone()
    before_head = head[alias].clone()
    source_rows = torch.tensor(pairs)
    compiled = compose_rows(emb[source_rows[:,0]],emb[source_rows[:,1]])
    wrong,random = matched_controls(compiled,[1,0,3,2,5,4,7,6])
    ref = protection(model,tok,old_ids)
    canonical = eval_questions(model,tok,canonical=True)
    answers = {"canonical":canonical}
    arms = {"zero":torch.zeros_like(compiled),"wrong":wrong,"random":random,"composed":compiled}
    protections = {}
    invariants = {}
    if not tied:
        head[alias] = 0
    with tempfile.TemporaryDirectory(prefix="evc1-") as tmp:
        checkpoint = Path(tmp)/"checkpoint"
        for name,rows in arms.items():
            emb[alias] = rows
            answers[name] = eval_questions(model,tok,logits=name=="composed",old_ids=old_ids)
            protections[name] = protection(model,tok,old_ids)
            invariants[name] = old_state(model,alias)==source_hash
            print("EVC1",name,totals(answers[name]),flush=True)
        model.save_pretrained(checkpoint,safe_serialization=True)
        tok.save_pretrained(checkpoint)
        # Exact restoration of original allocated rows before dropping the live model.
        emb[alias] = before_emb
        if not tied:
            head[alias] = before_head
        restored = (torch.equal(emb[alias],before_emb) and torch.equal(head[alias],before_head)
                    and old_state(model,alias)==source_hash)
        del emb,head,model
        gc.collect()
        cold_tok = AutoTokenizer.from_pretrained(checkpoint,trust_remote_code=False,local_files_only=True)
        cold = AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.float32,
                                                   trust_remote_code=False,local_files_only=True,
                                                   use_safetensors=True).eval()
        cold_answers = eval_questions(cold,cold_tok,logits=True,old_ids=old_ids)
        cold_protection = protection(cold,cold_tok,old_ids)
        cold_rows_exact = torch.equal(cold.get_input_embeddings().weight[alias],compiled)
        cold_unchanged = old_state(cold,alias)==source_hash
        cold_exact = (cold_answers==answers["composed"] and cold_protection==protections["composed"]
                      and cold_rows_exact and cold_unchanged
                      and [cold_tok.convert_tokens_to_ids(s) for s in ALIASES]==alias)
    scores = {k:totals(v) for k,v in answers.items()}
    norm = compiled.double().norm(dim=1)
    norm_match = all(bool(((x.double().norm(dim=1)/norm-1).abs()<=1e-5).all()) for x in (wrong,random))
    cp = protections["composed"]
    exact_logits = sum(a["logits_sha256"]==b["logits_sha256"] for a,b in zip(ref,cp))
    exact_gen = sum(a["generated"]==b["generated"] for a,b in zip(ref,cp))
    ratio = ppl(cp)/ppl(ref)
    gates = dict(canonical=scores["canonical"]["total"]>=38,
                 composed=scores["composed"]["total"]>=38 and min(scores["composed"]["color"],scores["composed"]["shape"])>=16,
                 control_advantage=all(scores["composed"]["total"]-scores[k]["total"]>=12 for k in ("zero","wrong","random")),
                 matched_norm=norm_match,old_weights_unchanged=all(invariants.values()),
                 old_logits_exact=exact_logits==8,greedy_preservation=exact_gen==8,ppl=ratio<=1.02,
                 cold_replay_exact=cold_exact,restore_exact=restored)
    verdict = "NATIVE_COMPOSITION_SUPPORTED" if all(gates.values()) else ("INCONCLUSIVE_HOST" if not gates["canonical"] else "NOT_SUPPORTED")
    report = dict(verdict=verdict,scores=scores,gates=gates,old_vocab_logits_exact=exact_logits,
                  greedy_preservation=exact_gen,ppl_ratio=ratio,tied_embeddings=tied,alias_ids=alias,
                  source_token_pairs=pairs,source_model=MODEL,revision=REVISION,source_files=source_files,
                  compiled_rows_sha256=tensor_sha(compiled),edited_embedding_rows=8,
                  changed_output_rows_if_tied=8 if tied else 0,checkpoint_cold_reloaded=True,
                  runtime_lookup=False,gradient_steps=0,novel_facts_claim=False)
    dump(out/"answers.json",answers)
    dump(out/"protection.json",dict(original=ref,**protections))
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    # Negative scientific results are archived, not a workflow infrastructure failure.
    return 0


if __name__=="__main__":
    raise SystemExit(main())
