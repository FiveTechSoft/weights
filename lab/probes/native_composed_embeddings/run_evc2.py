"""EVC2: separate input representation from tied output interference."""
import argparse
import gc
import hashlib
from pathlib import Path
import tempfile

import torch
from huggingface_hub import snapshot_download
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer

from engine.composed_embeddings import compose_rows, matched_controls
from lab.probes.native_composed_embeddings.run import (
    MODEL, REVISION, CONCEPTS, ALIASES, FRAMES, PROTECTION, dump, tensor_sha,
    old_state, prompt, generate, totals, ppl, protection,
)

WORDS = ("red","blue","green","yellow","circle","square","triangle","rectangle")
WORD_ALIASES = tuple(f"<wsp_attribute_{i}>" for i in range(len(WORDS)))


@torch.inference_mode()
def evaluate(model,tok,kind,word_ids,alias_ids):
    records = []
    for i,concept in enumerate(CONCEPTS):
        obj = (" ".join(concept) if kind=="canonical" else
               " ".join(WORD_ALIASES[WORDS.index(w)] for w in concept) if kind=="split" else ALIASES[i])
        for j,attr in enumerate(("color","shape")):
            for k,frame in enumerate(FRAMES):
                text = prompt(frame,attr,obj)
                ids = tok(text,return_tensors="pt",add_special_tokens=False).input_ids
                logits = model(ids,use_cache=False).logits[0]
                rec = generate(model,tok,text)
                rec.update(concept=i,attribute=attr,frame=k,expected=concept[j],
                           correct=rec["answer"]==concept[j],
                           first_is_alias=bool(rec["ids"] and rec["ids"][0] in alias_ids),
                           full_logits_sha256=tensor_sha(logits),
                           first_argmax=int(logits[-1].argmax()),
                           expected_logit=float(logits[-1,word_ids[concept[j]]]))
                records.append(rec)
    return records


def equivalent(a,b):
    return len(a)==len(b) and all(
        x["full_logits_sha256"]==y["full_logits_sha256"] and x["ids"]==y["ids"]
        for x,y in zip(a,b))


def expansion_ok(tok, canonical, aliases, word_ids, split_ids, compound_ids):
    for i,concept in enumerate(CONCEPTS):
        for attr in ("color","shape"):
            for k,frame in enumerate(FRAMES):
                for kind,obj in (("compound",ALIASES[i]),
                                 ("split"," ".join(WORD_ALIASES[WORDS.index(w)] for w in concept))):
                    ids = tok.encode(prompt(frame,attr,obj),add_special_tokens=False)
                    found = [v for v in ids if v in aliases]
                    expected = [compound_ids[i]] if kind=="compound" else [split_ids[WORDS.index(w)] for w in concept]
                    if found!=expected:
                        return False
                    expanded = []
                    mapping = {compound_ids[i]:[word_ids[w] for w in concept]}
                    mapping.update({r:[word_ids[w]] for r,w in zip(split_ids,WORDS)})
                    for v in ids:
                        expanded.extend(mapping.get(v,[v]))
                    if expanded!=canonical[i,attr,k]:
                        return False
    return True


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
    prior = __import__("json").loads((Path(__file__).parent/"results_evc1.json").read_text())
    if source_files!=prior["source_files"]:
        raise ValueError("EVC1 checkpoint source mismatch")
    tok = AutoTokenizer.from_pretrained(root,trust_remote_code=False,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(root,dtype=torch.float32,trust_remote_code=False,
                                                local_files_only=True,use_safetensors=True).eval()
    emb = model.get_input_embeddings().weight
    tied_head = model.get_output_embeddings()
    head = tied_head.weight
    if not model.config.tie_word_embeddings or emb.data_ptr()!=head.data_ptr():
        raise ValueError("expected tied EVC1 checkpoint")
    old_vocab = set(tok.get_vocab().values())
    old_ids = torch.arange(head.shape[0])
    word_ids = {}
    for word in WORDS:
        ids = tok.encode(" "+word,add_special_tokens=False)
        if len(ids)!=1 or ids[0] not in old_vocab:
            raise ValueError("source attribute not a single original token")
        word_ids[word] = ids[0]
    canonical_ids = {(i,attr,k):tok.encode(prompt(frame,attr," ".join(concept)),add_special_tokens=False)
                     for i,concept in enumerate(CONCEPTS) for attr in ("color","shape")
                     for k,frame in enumerate(FRAMES)}
    # Full matrix clone before any alias row is changed. No output mask.
    original_head = head.detach().clone()
    original_head_sha = tensor_sha(original_head)
    canonical = evaluate(model,tok,"canonical",word_ids,[])
    ref = protection(model,tok,old_ids)
    if tok.add_tokens([AddedToken(s,normalized=False,lstrip=True,rstrip=False)
                       for s in (*ALIASES,*WORD_ALIASES)])!=16:
        raise ValueError("alias registration failed")
    alias = [tok.convert_tokens_to_ids(s) for s in (*ALIASES,*WORD_ALIASES)]
    comp_ids,split_ids = alias[:8],alias[8:]
    if (len(set(alias))!=16 or set(alias)&old_vocab or min(alias)<0
            or max(alias)>=min(emb.shape[0],head.shape[0])
            or any(tok.encode(s,add_special_tokens=False)!=[i]
                   for s,i in zip((*ALIASES,*WORD_ALIASES),alias))):
        raise ValueError("must use unused preallocated rows")
    token_expansion_exact = expansion_ok(tok,canonical_ids,alias,word_ids,split_ids,comp_ids)
    if not token_expansion_exact:
        dump(out/"summary.json",dict(verdict="INVALID_SUBSTITUTION",token_expansion_exact=False,
                                     alias_ids=alias,behavior_certified=False))
        return 0
    if any(v in alias for t in PROTECTION for v in tok.encode(t,add_special_tokens=False)):
        raise ValueError("unexpected alias in protection")
    source_hash = old_state(model,alias)
    before = emb[alias].clone()
    pair_ids = torch.tensor([[word_ids[w] for w in concept] for concept in CONCEPTS])
    compiled = compose_rows(emb[pair_ids[:,0]],emb[pair_ids[:,1]])
    if tensor_sha(compiled)!=prior["compiled_rows_sha256"]:
        raise ValueError("EVC1 compiled vectors mismatch")
    wrong,random = matched_controls(compiled,[1,0,3,2,5,4,7,6])
    answers = {"canonical":canonical}
    emb[comp_ids] = compiled
    answers["tied_composed"] = evaluate(model,tok,"compound",word_ids,alias)
    # Independent native output head, initialized to the exact original bytes.
    with torch.device("meta"):
        independent = torch.nn.Linear(head.shape[1],head.shape[0],bias=False)
    independent.weight = torch.nn.Parameter(original_head,requires_grad=False)
    model.set_output_embeddings(independent)
    model.config.tie_word_embeddings = False
    if model.get_output_embeddings().weight.data_ptr()==emb.data_ptr():
        raise ValueError("untying failed")
    emb[split_ids] = emb[[word_ids[w] for w in WORDS]].clone()
    answers["split"] = evaluate(model,tok,"split",word_ids,alias)
    split_exact = equivalent(canonical,answers["split"])
    print("EVC2 split exact",split_exact,flush=True)
    if not split_exact:
        emb[alias] = before
        model.set_output_embeddings(tied_head)
        model.config.tie_word_embeddings = True
        dump(out/"answers.json",answers)
        dump(out/"summary.json",dict(verdict="INVALID_SUBSTITUTION",token_expansion_exact=True,
                                     split_exact=False,behavior_certified=False))
        return 0
    arms = {"zero":torch.zeros_like(compiled),"wrong":wrong,"random":random,"composed":compiled}
    protections, invariants, head_hashes = {},{},{}
    with tempfile.TemporaryDirectory(prefix="evc2-") as tmp:
        checkpoint = Path(tmp)/"checkpoint"
        for name,rows in arms.items():
            emb[comp_ids] = rows
            answers[name] = evaluate(model,tok,"compound",word_ids,alias)
            protections[name] = protection(model,tok,old_ids)
            invariants[name] = old_state(model,alias)==source_hash
            head_hashes[name] = tensor_sha(model.get_output_embeddings().weight)
            print("EVC2",name,totals(answers[name]),flush=True)
        model.save_pretrained(checkpoint,safe_serialization=True)
        tok.save_pretrained(checkpoint)
        checkpoint_bytes = sum(p.stat().st_size for p in checkpoint.glob("*.safetensors"))
        emb[alias] = before
        model.set_output_embeddings(tied_head)
        model.config.tie_word_embeddings = True
        restored = (torch.equal(emb[alias],before) and tensor_sha(head)==original_head_sha
                    and model.get_output_embeddings().weight.data_ptr()==emb.data_ptr()
                    and old_state(model,alias)==source_hash)
        del head,emb,model,tied_head,independent,original_head
        gc.collect()
        cold_tok = AutoTokenizer.from_pretrained(checkpoint,trust_remote_code=False,local_files_only=True)
        cold = AutoModelForCausalLM.from_pretrained(checkpoint,dtype=torch.float32,
                                                   trust_remote_code=False,local_files_only=True,
                                                   use_safetensors=True).eval()
        cold_answers = evaluate(cold,cold_tok,"compound",word_ids,alias)
        cold_protection = protection(cold,cold_tok,old_ids)
        cold_head = cold.get_output_embeddings().weight
        cold_emb = cold.get_input_embeddings().weight
        cold_exact = (cold_answers==answers["composed"] and cold_protection==protections["composed"]
                      and torch.equal(cold_emb[comp_ids],compiled)
                      and torch.equal(cold_emb[split_ids],cold_emb[[word_ids[w] for w in WORDS]])
                      and not cold.config.tie_word_embeddings and cold_head.data_ptr()!=cold_emb.data_ptr()
                      and tensor_sha(cold_head)==original_head_sha and old_state(cold,alias)==source_hash
                      and [cold_tok.convert_tokens_to_ids(s) for s in (*ALIASES,*WORD_ALIASES)]==alias)
    scores = {k:dict(**totals(v),first_is_alias=sum(x["first_is_alias"] for x in v))
              for k,v in answers.items()}
    norm = compiled.double().norm(dim=1)
    norm_match = all(bool(((x.double().norm(dim=1)/norm-1).abs()<=1e-5).all()) for x in (wrong,random))
    cp = protections["composed"]
    exact_logits = sum(a["logits_sha256"]==b["logits_sha256"] for a,b in zip(ref,cp))
    exact_gen = sum(a["generated"]==b["generated"] for a,b in zip(ref,cp))
    ratio = ppl(cp)/ppl(ref)
    gates = dict(canonical=scores["canonical"]["total"]>=38,
                 token_expansion_exact=token_expansion_exact,split_exact=split_exact,
                 composed=scores["composed"]["total"]>=38 and min(scores["composed"]["color"],scores["composed"]["shape"])>=16,
                 control_advantage=all(scores["composed"]["total"]-scores[k]["total"]>=12 for k in ("zero","wrong","random")),
                 matched_norm=norm_match,old_weights_unchanged=all(invariants.values()),
                 output_head_exact=all(h==original_head_sha for h in head_hashes.values()),
                 full_logits_exact=exact_logits==8,greedy_preservation=exact_gen==8,ppl_exact=ratio==1.0,
                 cold_replay_exact=cold_exact,restore_exact=restored)
    verdict = "INPUT_ONLY_COMPOSITION_SUPPORTED" if all(gates.values()) else ("INCONCLUSIVE_HOST" if not gates["canonical"] else "NOT_SUPPORTED")
    report = dict(verdict=verdict,scores=scores,gates=gates,full_vocab_logits_exact=exact_logits,
                  greedy_preservation=exact_gen,ppl_ratio=ratio,alias_ids=alias,source_model=MODEL,
                  revision=REVISION,source_files=source_files,source_head_sha256=original_head_sha,
                  output_head_hashes=head_hashes,compiled_rows_sha256=tensor_sha(compiled),
                  edited_input_rows=16,checkpoint_weight_bytes=checkpoint_bytes,
                  original_weight_file_bytes=(root/"model.safetensors").stat().st_size,
                  tied_embeddings_original=True,tied_embeddings_candidate=False,
                  runtime_lookup=False,gradient_steps=0,reused_evc1_questions=True,
                  novel_facts_claim=False)
    dump(out/"answers.json",answers)
    dump(out/"protection.json",dict(original=ref,**protections))
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
