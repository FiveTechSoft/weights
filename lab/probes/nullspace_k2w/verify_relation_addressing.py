"""R11: fixed prospective comparison of relation-aware write loci."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import compile_knowledge_hf, _find_subject_last_token_idx
from engine.repair_patch import model_id
from lab.probes.nullspace_k2w.run_experiment import C0_CORPUS, SAME_REL_PRESERVE, GENERAL_PRESERVE
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate
from lab.probes.nullspace_k2w.verify_transport_diagnostic import oracle_evaluate

ENTITIES = [
    ("Zelvaronda", " Vienna", " Canada"),
    ("Trevonal", " Prague", " Norway"),
    ("Dalkesvia", " Lisbon", " Japan"),
    ("Morzavik", " Dublin", " Finland"),
]
TEMPLATES = {
    "capital": {
        "fit": ["{subj}'s capital city is", "{subj} has its government based in",
                "The capital of {subj} is", "The seat of government of {subj} is"],
        "unseen": ["{subj} has its official capital in",
                   "A political atlas gives the capital city of {subj} as",
                   "Which city serves as the capital of {subj}? Answer:"],
    },
    "region": {
        "fit": ["{subj}'s geographic location is", "{subj} can be found within",
                "The country containing {subj} is", "The location of {subj} is"],
        "unseen": ["{subj} belongs geographically to",
                   "A geographic atlas places {subj} in",
                   "Which country contains {subj}? Answer:"],
    },
}
UNKNOWN = ["Xervadonia", "Pelnovar", "Zorvanel", "Grevathis", "Dremavik"]


def fixture(tok):
    def ids(text):
        return tok(text,add_special_tokens=False).input_ids
    facts,rows = [],[]
    for i,(subj,capital,country) in enumerate(ENTITIES):
        for rel,ans in (("capital",capital),("region",country)):
            f = dict(id=f"{rel}_{i}",rel=rel,subj=subj,ans=ans)
            facts.append(f)
            for split,templates in TEMPLATES[rel].items():
                for j,t in enumerate(templates):
                    rows.append(dict(id=f'{f["id"]}:{split}:{j}',fact_id=f["id"],
                                     relation=rel,split=split,prompt=t.format(subj=subj),
                                     expected=ids(ans)))
    targets = [ids(f["ans"]) for f in facts]
    unknown = [dict(rel=rel,subj=subj) for subj in UNKNOWN for rel in TEMPLATES]
    for i,u in enumerate(unknown):
        for j,t in enumerate((TEMPLATES[u["rel"]]["fit"][0],TEMPLATES[u["rel"]]["unseen"][2])):
            rows.append(dict(id=f"unknown:{i}:{j}",split="unknown",
                             prompt=t.format(subj=u["subj"]),forbidden=targets))
    for split,pairs in (("same_rel",SAME_REL_PRESERVE),("general",GENERAL_PRESERVE)):
        for i,(prompt,ans) in enumerate(pairs):
            rows.append(dict(id=f"{split}:{i}",split=split,prompt=prompt,expected=ids(ans)))
    spec = dict(facts=facts,templates=TEMPLATES,preservation_corpus=C0_CORPUS,
                same_rel_preserve=SAME_REL_PRESERVE,general_preserve=GENERAL_PRESERVE,
                unknown_entities=unknown)
    assert len({r["id"] for r in rows})==len(rows)
    assert not {r["prompt"] for r in rows if r["split"]=="fit"}.intersection(
        r["prompt"] for r in rows if r["split"]=="unseen")
    for split,n in (("fit",32),("unseen",24),("unknown",20)):
        assert sum(r["split"]==split for r in rows)==n
    return spec,rows


def prefix_audit(tok,rows,facts):
    """Report exact causal prefix collisions; no activation data used for selection."""
    lookup = {f["id"]:f for f in facts}
    groups = {}
    for q in rows:
        if q["split"] not in ("fit","unseen"):
            continue
        f = lookup[q["fact_id"]]
        ids = tok(q["prompt"],add_special_tokens=False).input_ids
        pos = _find_subject_last_token_idx(tok,q["prompt"],f["subj"])
        key = tuple(ids[:pos+1])
        groups.setdefault(key,[]).append(q)
    collisions = []
    for key,qs in groups.items():
        if len({q["relation"] for q in qs})>1 and len({tuple(q["expected"]) for q in qs})>1:
            collisions.append(dict(prefix=list(key),query_ids=[q["id"] for q in qs],
                                   split_counts={s:sum(q["split"]==s for q in qs) for s in ("fit","unseen")}))
    return dict(collision_groups=len(collisions),groups=collisions)


def summarize(rows,arms,compiler,prefix):
    splits = {s:[q["id"] for q in rows if q["split"]==s]
              for s in ("fit","unseen","unknown","same_rel","general")}
    counts = {a:{s:sum(p[k]["hit"] for k in ks) for s,ks in splits.items() if all(k in p for k in ks)}
              for a,p in arms.items()}
    relations = {a:{rel:sum(p[q["id"]]["hit"] for q in rows
                           if q["split"]=="unseen" and q["relation"]==rel)
                    for rel in TEMPLATES} for a,p in arms.items()}
    end,sub = counts["prompt_end_native"],counts["subject_native"]
    gates = dict(base_novel=counts["base"]["unseen"]<=2, end_total=end["unseen"]>=20,
                 end_per_relation=min(relations["prompt_end_native"].values())>=10,
                 gain=end["unseen"]>=sub["unseen"]+3,
                 no_relation_loss=all(relations["prompt_end_native"][r]>=relations["subject_native"][r]
                                      for r in TEMPLATES),
                 placebo_gain=end["unseen"]>=compiler["prompt_end"]["placebo_unseen"]+10,
                 oracle=counts["prompt_end_oracle"]["unseen"]>=20,
                 unknown=end["unknown"]<=counts["base"]["unknown"]+1)
    retention = {}
    for s in ("same_rel","general"):
        baseline = [k for k in splits[s] if arms["base"][k]["hit"]]
        kept = sum(arms["prompt_end_native"][k]["hit"] for k in baseline)
        retention[s] = dict(kept=kept,base_correct=len(baseline))
        gates[s] = bool(baseline) and 10*kept>=9*len(baseline)
    return dict(counts=counts,relations=relations,compiler=compiler,prefix_audit=prefix,
                retention=retention,gates=gates,behavior_certified=False,
                verdict="SUPPORTED" if all(gates.values()) else "NOT_SUPPORTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    base = Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=[
        "*.safetensors","config.json","model.safetensors.index.json","tokenizer.json",
        "tokenizer_config.json","special_tokens_map.json","merges.txt","vocab.json","generation_config.json"]))
    tok = AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
    spec,rows = fixture(tok)
    spec_path = out/"spec.json"
    dump(spec_path,spec)
    dump(out/"queries.json",rows)
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,fingerprint=model_id(base),torch=str(torch.__version__)))
    prefix = prefix_audit(tok,rows,spec["facts"])
    dump(out/"prefix_audit.json",prefix)
    if not prefix["collision_groups"]:
        raise ValueError("fixture contains no shared subject prefixes")
    arms = {"base":evaluate(base,tok,rows)}
    compiler = {}
    facts = [q for q in rows if q["split"] in ("fit","unseen")]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for locus in ("subject","prompt_end"):
            print("R11_COMPILE",locus,flush=True)
            compiled = tmp/locus
            report = compile_knowledge_hf(str(base),str(spec_path),str(compiled),layers=[8],
                variance_keep=.99,max_preserve_frac=.70,lam=.05,steps=35,lr=.25,kl_weight=.1,
                clamp_ratio=.75,batch_size=8,cumulative_nullspace=True,dtype="bf16",device="cpu",
                seed=20261202,verify_cold_reload=True,include_placebo=True,export_target_vectors=True,
                target_position=locus)
            artifact = out/locus
            artifact.mkdir()
            dump(artifact/"compile_report.json",report)
            compiler[locus] = dict(verdict=report["verdict"],gates=report["gates"],
                                    placebo_unseen=report["placebo"]["unseen_hits"])
            for name in ("knowledge_deltas.json","knowledge_deltas.safetensors","diagnostic_target_vectors.safetensors"):
                shutil.copy2(compiled/name,artifact/name)
            vectors = load_file(str(compiled/"diagnostic_target_vectors.safetensors"))
            if set(vectors)!={f["id"] for f in spec["facts"]} or not all(
                    v.ndim==1 and torch.isfinite(v).all() for v in vectors.values()):
                raise ValueError("invalid target vectors")
            arms[f"{locus}_oracle"] = oracle_evaluate(base,tok,facts,spec["facts"],vectors,8,target_position=locus)
            candidate = tmp/f"{locus}_native"
            state = materialize_knowledge(base,compiled,candidate,active_batches=["b0"])
            dump(artifact/"canonical_state.json",state)
            arms[f"{locus}_native"] = evaluate(candidate,tok,rows)
            dump(out/"predictions.json",arms)
            shutil.rmtree(candidate)
            shutil.rmtree(compiled)
    summary = summarize(rows,arms,compiler,prefix)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary["verdict"]=="SUPPORTED" else 1


if __name__=="__main__":
    raise SystemExit(main())
