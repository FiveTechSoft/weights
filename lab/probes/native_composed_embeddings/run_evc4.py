"""EVC4: forward-only contextual row compiler with fresh test frames."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import tempfile

import torch
from huggingface_hub import snapshot_download
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer
from safetensors.torch import load_file, save_file

from engine.composed_embeddings import compose_rows, matched_controls
from engine.contextual_embeddings import contextual_basis, compile_contextual_row, matched_correction
from lab.probes.native_composed_embeddings.run import (
    MODEL, REVISION, PROTECTION as ORIGINAL_PROTECTION, dump, tensor_sha,
    old_state, generate, totals, ppl,
)

COLORS = ("orange","purple","gray","silver")
SHAPES = ("heart","cross","ring")
WORDS = COLORS + SHAPES
CONCEPTS = tuple((c,s) for c in COLORS for s in SHAPES)
ALIASES = tuple(f"<wsp_evc4_{i}>" for i in range(len(CONCEPTS)))
WORD_ALIASES = tuple(f"<wsp_evc4_attribute_{i}>" for i in range(len(WORDS)))
N = len(CONCEPTS)
K = N + len(WORDS)
PERMUTATION = [((i//3+1)%4)*3+(i%3+1)%3 for i in range(N)]
CALIBRATION = (
    "Object: {obj}. Its {attr} is",
    "Question: What is the {attr} of {obj}? Answer:",
)
FRAMES = (
    "Name the {attr} associated with {obj}:",
    "Complete the sentence: The {attr} of {obj} is",
    "Give only the {attr} of this object: {obj}. Response:",
)
PROTECTION = tuple(ORIGINAL_PROTECTION) + (
    "A farmer planted several seeds in the garden.",
    "The book was left on a wooden table.",
    "When the rain stopped, the streets were still wet.",
    "A triangle has three sides and three angles.",
    "The musicians practiced before the concert.",
    "The temperature fell as evening approached.",
    "A computer stores information in memory.",
    "The river flows through a wide valley.",
)


def prompt(frame, attr, obj):
    examples = (("red circle","red","circle"),("blue square","blue","square"))
    index = 1 if attr=="color" else 2
    return "\n".join([frame.format(attr=attr,obj=e[0])+" "+e[index] for e in examples]
                     +[frame.format(attr=attr,obj=obj)])


@torch.inference_mode()
def protection(model,tok,old_ids):
    records = []
    for text in PROTECTION:
        ids = tok(text,return_tensors="pt",add_special_tokens=False).input_ids
        lg = model(ids,use_cache=False).logits[0]
        if ids.shape[1]<2:
            raise ValueError("invalid protection sequence")
        loss = torch.nn.functional.cross_entropy(lg[:-1],ids[0,1:],reduction="sum")
        records.append(dict(text=text,logits_sha256=tensor_sha(lg.index_select(-1,old_ids)),
                            generated=generate(model,tok,text)["ids"],nll=float(loss),tokens=ids.shape[1]-1))
    return records


def untie(model,original_head):
    with torch.device("meta"):
        independent = torch.nn.Linear(original_head.shape[1],original_head.shape[0],bias=False)
    independent.weight = torch.nn.Parameter(original_head,requires_grad=False)
    model.set_output_embeddings(independent)
    model.config.tie_word_embeddings = False
    if model.get_output_embeddings().weight.data_ptr()==model.get_input_embeddings().weight.data_ptr():
        raise ValueError("untying failed")


def register(tok):
    old_vocab = set(tok.get_vocab().values())
    if tok.add_tokens([AddedToken(s,normalized=False,lstrip=True,rstrip=False)
                       for s in (*ALIASES,*WORD_ALIASES)])!=K:
        raise ValueError("alias registration failed")
    alias = [tok.convert_tokens_to_ids(s) for s in (*ALIASES,*WORD_ALIASES)]
    if len(set(alias))!=K or set(alias)&old_vocab or min(alias)<0 or any(
            tok.encode(s,add_special_tokens=False)!=[i]
            for s,i in zip((*ALIASES,*WORD_ALIASES),alias)):
        raise ValueError("invalid unused preallocated IDs")
    return alias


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


def expansion_ok(tok, canonical, aliases, word_ids, split_ids, compound_ids, frames):
    for i,concept in enumerate(CONCEPTS):
        for attr in ("color","shape"):
            for k,frame in enumerate(frames):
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
def compile_all(model,tok,emb,comp_ids,pair_ids,raw,out):
    if model.config.num_hidden_layers!=24:
        raise ValueError("unexpected layer geometry")
    gen=torch.Generator().manual_seed(20261207)
    control_gen=torch.Generator().manual_seed(20261208)
    rows,controls,reports=[],[],[]
    emb[comp_ids]=raw
    for i,concept in enumerate(CONCEPTS):
        texts=[(frame,attr) for frame in CALIBRATION for attr in ("color","shape")]
        teacher_ids=[tok(prompt(frame,attr," ".join(concept)),return_tensors="pt",
                         add_special_tokens=False).input_ids for frame,attr in texts]
        student_ids=[tok(prompt(frame,attr,ALIASES[i]),return_tensors="pt",
                         add_special_tokens=False).input_ids for frame,attr in texts]
        def states(inputs):
            vectors=[]
            for ids in inputs:
                h=model(ids,use_cache=False,output_hidden_states=True).hidden_states[12][0,-1]
                if not torch.isfinite(h).all():
                    raise ValueError("nonfinite hidden state")
                vectors.append(h.detach().double())
            return torch.stack(vectors)
        teacher=states(teacher_ids)
        weights=teacher.norm(dim=1,keepdim=True)
        if (weights<=0).any():
            raise ValueError("zero teacher state")
        target=(teacher/weights).flatten()
        w=raw[i]
        addr=comp_ids[i]
        norm=float(w.double().norm())
        basis=contextual_basis(emb[pair_ids[i,0]],emb[pair_ids[i,1]],gen)
        def response(row):
            emb[addr]=row
            return (states(student_ids)/weights).flatten()
        baseline=response(w)
        columns=[]
        for d in basis.T:
            plus=response((w.double()+.02*norm*d).float())
            minus=response((w.double()-.02*norm*d).float())
            columns.append((plus-minus)/.04)
        jacobian=torch.stack(columns,dim=1)
        candidate,rep=compile_contextual_row(w,basis,jacobian,target-baseline)
        actual=response(candidate)
        control=matched_correction(w,candidate,control_gen)
        rep.update(concept=i,source_sha256=tensor_sha(w),candidate_sha256=tensor_sha(candidate),
                   actual_residual_norm=float((target-actual).norm()),
                   random_correction_relative_norm=float((control.double()-w.double()).norm()/norm),
                   calibration_forwards=76)
        reports.append(rep)
        rows.append(candidate)
        controls.append(control)
        emb[addr]=w
        print("EVC4 calibrated",i,rep,flush=True)
    dump(out/"calibration.json",reports)
    return torch.stack(rows),torch.stack(controls),reports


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
    prior = json.loads((Path(__file__).parent/"results_evc3.json").read_text())
    if source_files!=prior["source_files"]:
        raise ValueError("EVC3 checkpoint source mismatch")
    tok = AutoTokenizer.from_pretrained(root,trust_remote_code=False,local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(root,dtype=torch.float32,trust_remote_code=False,
                                                local_files_only=True,use_safetensors=True).eval()
    emb = model.get_input_embeddings().weight
    tied_head = model.get_output_embeddings()
    head = tied_head.weight
    if not model.config.tie_word_embeddings or emb.data_ptr()!=head.data_ptr():
        raise ValueError("expected original tied checkpoint")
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
    calibration_ids = {(i,attr,k):tok.encode(prompt(frame,attr," ".join(concept)),add_special_tokens=False)
                       for i,concept in enumerate(CONCEPTS) for attr in ("color","shape")
                       for k,frame in enumerate(CALIBRATION)}
    # Full matrix clone before any alias row is changed. No output mask.
    original_head = head.detach().clone()
    original_head_sha = tensor_sha(original_head)
    ref = protection(model,tok,old_ids)
    alias = register(tok)
    comp_ids,split_ids = alias[:N],alias[N:]
    if max(alias)>=min(emb.shape[0],head.shape[0]):
        raise ValueError("insufficient preallocated rows")
    token_expansion_exact = (expansion_ok(tok,canonical_ids,alias,word_ids,split_ids,comp_ids,FRAMES)
                             and expansion_ok(tok,calibration_ids,alias,word_ids,split_ids,comp_ids,CALIBRATION))
    if not token_expansion_exact:
        dump(out/"summary.json",dict(verdict="INVALID_SUBSTITUTION",token_expansion_exact=False,
                                     alias_ids=alias,behavior_certified=False))
        return 0
    if any(v in alias for t in PROTECTION for v in tok.encode(t,add_special_tokens=False)):
        raise ValueError("unexpected alias in protection")
    source_hash = old_state(model,alias)
    before = emb[alias].clone()
    pair_ids = torch.tensor([[word_ids[w] for w in concept] for concept in CONCEPTS])
    raw = compose_rows(emb[pair_ids[:,0]],emb[pair_ids[:,1]])
    untie(model,original_head)
    emb[split_ids] = emb[[word_ids[w] for w in WORDS]].clone()
    compiled,random_correction,calibration = compile_all(model,tok,emb,comp_ids,pair_ids,raw,out)
    wrong,random = matched_controls(compiled,PERMUTATION)
    canonical = evaluate(model,tok,"canonical",word_ids,alias)
    answers = {"canonical":canonical}
    answers["split"] = evaluate(model,tok,"split",word_ids,alias)
    split_exact = equivalent(canonical,answers["split"])
    print("EVC4 split exact",split_exact,flush=True)
    if not split_exact:
        emb[alias] = before
        model.set_output_embeddings(tied_head)
        model.config.tie_word_embeddings = True
        dump(out/"answers.json",answers)
        dump(out/"summary.json",dict(verdict="INVALID_SUBSTITUTION",token_expansion_exact=True,
                                     split_exact=False,behavior_certified=False))
        return 0
    arms = {"zero":torch.zeros_like(compiled),"wrong":wrong,"random":random,
            "raw_sum":raw,"random_correction":random_correction,"composed":compiled}
    protections, invariants, head_hashes = {},{},{}
    with tempfile.TemporaryDirectory(prefix="evc4-") as tmp:
        checkpoint = Path(tmp)/"checkpoint"
        for name,rows in arms.items():
            emb[comp_ids] = rows
            answers[name] = evaluate(model,tok,"compound",word_ids,alias)
            protections[name] = protection(model,tok,old_ids)
            invariants[name] = old_state(model,alias)==source_hash
            head_hashes[name] = tensor_sha(model.get_output_embeddings().weight)
            print("EVC4",name,totals(answers[name]),flush=True)
        # Export only the new input rows; no duplicated full head in the distributed patch.
        after = emb[alias].clone().contiguous()
        patch_path = out/"rows.safetensors"
        save_file({"before":before.contiguous(),"after":after},str(patch_path))
        patch_sha = hashlib.sha256(patch_path.read_bytes()).hexdigest()
        manifest = dict(schema="wsp-evc4-rows-v1",model=MODEL,revision=REVISION,
                        source_files=source_files,alias_strings=list((*ALIASES,*WORD_ALIASES)),
                        alias_ids=alias,source_head_sha256=original_head_sha,
                        before_sha256=tensor_sha(before),after_sha256=tensor_sha(after),
                        payload_sha256=patch_sha,shape=list(after.shape),dtype=str(after.dtype),
                        untie_output=True)
        manifest_path = out/"patch.json"
        dump(manifest_path,manifest)
        patch_bytes = patch_path.stat().st_size+manifest_path.stat().st_size
        head_bytes_fp32 = original_head.numel()*original_head.element_size()
        emb[alias] = before
        model.set_output_embeddings(tied_head)
        model.config.tie_word_embeddings = True
        restored = (torch.equal(emb[alias],before) and tensor_sha(head)==original_head_sha
                    and model.get_output_embeddings().weight.data_ptr()==emb.data_ptr()
                    and old_state(model,alias)==source_hash)
        del head,emb,model,tied_head,original_head
        gc.collect()
        # Reconstruct from the exact unmodified source plus the small persisted patch.
        payload_manifest = json.loads(manifest_path.read_text())
        if payload_manifest!=manifest or hashlib.sha256(patch_path.read_bytes()).hexdigest()!=payload_manifest["payload_sha256"]:
            raise ValueError("patch manifest/payload mismatch")
        payload = load_file(str(patch_path))
        if set(payload)!={"before","after"} or any(
                tensor_sha(payload[k])!=manifest[k+"_sha256"] for k in ("before","after")):
            raise ValueError("patch tensor hash mismatch")
        fresh_tok = AutoTokenizer.from_pretrained(root,trust_remote_code=False,local_files_only=True)
        fresh = AutoModelForCausalLM.from_pretrained(root,dtype=torch.float32,trust_remote_code=False,
                                                    local_files_only=True,use_safetensors=True).eval()
        fresh_alias = register(fresh_tok)
        fresh_emb = fresh.get_input_embeddings().weight
        fresh_head = fresh.get_output_embeddings().weight
        if (fresh_alias!=manifest["alias_ids"] or fresh_emb.data_ptr()!=fresh_head.data_ptr()
                or old_state(fresh,alias)!=source_hash
                or tensor_sha(fresh_head)!=manifest["source_head_sha256"]
                or not torch.equal(fresh_emb[alias],payload["before"])
                or list(payload["after"].shape)!=manifest["shape"]
                or payload["after"].dtype!=fresh_emb.dtype):
            raise ValueError("fresh source does not match compact patch")
        untie(fresh,fresh_head.detach().clone())
        fresh_emb[alias] = payload["after"]
        rebuilt_answers = evaluate(fresh,fresh_tok,"compound",word_ids,alias)
        rebuilt_protection = protection(fresh,fresh_tok,old_ids)
        reconstruction_exact = (rebuilt_answers==answers["composed"]
                                and rebuilt_protection==protections["composed"]
                                and old_state(fresh,alias)==source_hash
                                and tensor_sha(fresh.get_output_embeddings().weight)==original_head_sha)
        fresh.save_pretrained(checkpoint,safe_serialization=True)
        fresh_tok.save_pretrained(checkpoint)
        checkpoint_bytes = sum(p.stat().st_size for p in checkpoint.glob("*.safetensors"))
        del fresh_head,fresh_emb,fresh,fresh_tok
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
    gates = dict(canonical=scores["canonical"]["total"]>=65,
                 token_expansion_exact=token_expansion_exact,split_exact=split_exact,
                 composed=scores["composed"]["total"]>=65 and min(scores["composed"]["color"],scores["composed"]["shape"])>=32,
                 control_advantage=all(scores["composed"]["total"]-scores[k]["total"]>=18 for k in ("zero","wrong","random")),
                 correction_advantage=all(scores["composed"]["total"]-scores[k]["total"]>=6
                                          for k in ("raw_sum","random_correction")),
                 correction_norm_matched=all(abs(r["random_correction_relative_norm"]/r["actual_relative_delta"]-1)<=1e-5
                                             for r in calibration),
                 row_caps=all(0<r["actual_relative_delta"]<=.250001 for r in calibration),
                 matched_norm=norm_match,old_weights_unchanged=all(invariants.values()),
                 output_head_exact=all(h==original_head_sha for h in head_hashes.values()),
                 full_logits_exact=exact_logits==len(PROTECTION),greedy_preservation=exact_gen==len(PROTECTION),ppl_exact=ratio==1.0,
                 compact_patch=patch_bytes<=200*1024,reconstruction_exact=reconstruction_exact,
                 cold_replay_exact=cold_exact,restore_exact=restored)
    verdict = "CONTEXTUAL_COMPOSITION_SUPPORTED" if all(gates.values()) else ("INCONCLUSIVE_HOST" if not gates["canonical"] else "NOT_SUPPORTED")
    report = dict(verdict=verdict,scores=scores,gates=gates,full_vocab_logits_exact=exact_logits,
                  greedy_preservation=exact_gen,ppl_ratio=ratio,alias_ids=alias,source_model=MODEL,
                  revision=REVISION,source_files=source_files,source_head_sha256=original_head_sha,
                  output_head_hashes=head_hashes,compiled_rows_sha256=tensor_sha(compiled),
                  edited_input_rows=K,checkpoint_weight_bytes=checkpoint_bytes,
                  patch_bytes=patch_bytes,patch_sha256=patch_sha,duplicated_head_fp32_bytes=head_bytes_fp32,
                  questions_per_arm=72,concept_count=N,protection_count=len(PROTECTION),
                  original_weight_file_bytes=(root/"model.safetensors").stat().st_size,
                  tied_embeddings_original=True,tied_embeddings_candidate=False,
                  runtime_lookup=False,gradient_steps=0,reused_evc1_questions=False,
                  forward_only_calibration=True,calibration_prompts_per_concept=4,
                  calibration_layer=12,calibration_directions=8,calibration_forwards=sum(r["calibration_forwards"] for r in calibration),
                  sealed_concepts_independent_of_calibration=False,
                  novel_facts_claim=False)
    dump(out/"answers.json",answers)
    dump(out/"protection.json",dict(original=ref,**protections))
    dump(out/"summary.json",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
