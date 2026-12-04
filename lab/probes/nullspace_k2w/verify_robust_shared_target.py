"""R14: fresh fixed comparison of compatible and robust residual targets."""
import argparse
import faulthandler
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import compile_knowledge_hf
from engine.repair_patch import model_id
from lab.probes.nullspace_k2w.run_experiment import C0_CORPUS, SAME_REL_PRESERVE, GENERAL_PRESERVE
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate
from lab.probes.nullspace_k2w.verify_transport_diagnostic import oracle_evaluate


ENTITIES = [
    ("Lervokania", " Tallinn", " Argentina"),
    ("Neruvast", " Bern", " Chile"),
    ("Keldravia", " Sofia", " Mexico"),
    ("Vorneskar", " Riga", " Brazil"),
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
UNKNOWN = ["Fervaskia", "Lunvarik", "Dervoniax", "Nolvarek", "Zemravon"]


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


def summarize(rows,arms,compiler,diagnostics):
    groups = {s:[q["id"] for q in rows if q["split"]==s]
              for s in ("fit","unseen","unknown","same_rel","general")}
    counts = {a:{s:sum(p[k]["hit"] for k in ks) for s,ks in groups.items() if all(k in p for k in ks)}
              for a,p in arms.items()}
    relations = {a:{rel:sum(p[q["id"]]["hit"] for q in rows if q["split"]=="unseen" and q["relation"]==rel)
                    for rel in ("capital","region")} for a,p in arms.items()}
    independent, shared, robust = (counts[f"{a}_native"] for a in ("independent","shared","robust"))
    ii = diagnostics["independent"]
    gates = dict(base_novel=counts["base"]["unseen"]<=2,
                 reference_conflicts=len(ii["conflicting_duplicate_groups"])>=4,
                 reference_floor=ii["numerical_relative_residual"]>=.35,
                 robust_total=robust["unseen"]>=20,
                 robust_per_relation=min(relations["robust_native"].values())>=10,
                 robust_gain=robust["unseen"]>=shared["unseen"]+3,
                 compatibility_gain=robust["unseen"]>=independent["unseen"]+6,
                 no_relation_loss=all(relations["robust_native"][r]>=relations["shared_native"][r]
                                      for r in ("capital","region")),
                 placebo_gain=robust["unseen"]>=compiler["robust"]["placebo_unseen"]+10,
                 oracle=counts["robust_oracle"]["unseen"]>=21,
                 oracle_gain=counts["robust_oracle"]["unseen"]>=counts["shared_oracle"]["unseen"]+2,
                 compiler_supported=compiler["robust"]["verdict"]=="SUPPORTED",
                 unknown=robust["unknown"]<=counts["base"]["unknown"]+1)
    for mode in ("shared","robust"):
        d = diagnostics[mode]
        gates[f"{mode}_exact_floor"] = d["exact_duplicate_relative_floor"]<=1e-8
        gates[f"{mode}_numerical_floor"] = d["numerical_relative_residual"]<=1e-6
        gates[f"{mode}_written_residual"] = d["written_relative_residual"]<=.15
    retention = {}
    for split in ("same_rel","general"):
        baseline = [k for k in groups[split] if arms["base"][k]["hit"]]
        kept = sum(arms["robust_native"][k]["hit"] for k in baseline)
        retention[split] = dict(kept=kept,base_correct=len(baseline))
        gates[split] = bool(baseline) and 10*kept>=9*len(baseline)
    return dict(counts=counts,relations=relations,compiler=compiler,diagnostics=diagnostics,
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
    fingerprint = model_id(base)
    tok = AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
    spec,rows = fixture(tok)
    facts = {f["id"]:f for f in spec["facts"]}
    groups = {}
    for f in spec["facts"]:
        groups.setdefault(f["subj"],[]).append(f)
    if len(groups)!=4 or any(len(g)!=2 or len({f["rel"] for f in g})!=2 or len({f["ans"] for f in g})!=2
                             for g in groups.values()):
        raise ValueError("unexpected shared-entity fixture")
    fit = [q for q in rows if q["split"]=="fit"]
    test = [q for q in rows if q["split"]=="unseen"]
    expected_order = [(f["id"],t.format(subj=f["subj"])) for f in spec["facts"]
                      for t in spec["templates"][f["rel"]]["fit"]]
    if [(q["fact_id"],q["prompt"]) for q in fit]!=expected_order or len(fit)!=32 or len(test)!=24:
        raise ValueError("fit order mismatch")
    if len({q["id"] for q in rows})!=len(rows) or sum(q["split"]=="unknown" for q in rows)!=20:
        raise ValueError("invalid cohort")
    for q in fit+test:
        f = facts[q["fact_id"]]
        if f["subj"] not in q["prompt"] or q["expected"]!=tok(f["ans"],add_special_tokens=False).input_ids:
            raise ValueError("answer mismatch")
    spec_path = out/"spec.json"
    dump(spec_path,spec)
    dump(out/"queries.json",rows)
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,fingerprint=fingerprint,torch=str(torch.__version__)))
    arms = {"base":evaluate(base,tok,rows)}
    dump(out/"predictions.json",arms)
    print("R14_BASE_COMPLETE",flush=True)
    compiler,diagnostics = {},{}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for mode in ("independent","shared","robust"):
            print("R14_COMPILE",mode,flush=True)
            compiled = tmp/mode
            report = compile_knowledge_hf(str(base),str(spec_path),str(compiled),layers=[8],
                variance_keep=.99,max_preserve_frac=.70,lam=.05,steps=35,lr=.25,kl_weight=.1,
                clamp_ratio=.75,batch_size=8,cumulative_nullspace=True,dtype="bf16",device="cpu",
                seed=20261202,verify_cold_reload=True,include_placebo=True,export_target_vectors=True,
                diagnose_fit_feasibility=True,share_subject_targets=mode!="independent",
                target_objective="logsumexp" if mode=="robust" else "mean")
            print("R14_COMPILE_COMPLETE",mode,flush=True)
            artifact = out/mode
            artifact.mkdir()
            dump(artifact/"compile_report.json",report)
            compiler[mode] = dict(verdict=report["verdict"],gates=report["gates"],
                                    placebo_unseen=report["placebo"]["unseen_hits"])
            diagnostics[mode] = report["fit_feasibility"]["b0.l8"]
            for name in ("knowledge_deltas.json","knowledge_deltas.safetensors","diagnostic_target_vectors.safetensors"):
                shutil.copy2(compiled/name,artifact/name)
            vectors = load_file(str(compiled/"diagnostic_target_vectors.safetensors"))
            if set(vectors)!=set(facts) or not all(v.ndim==1 and torch.isfinite(v).all() for v in vectors.values()):
                raise ValueError("invalid target vectors")
            if mode!="independent" and not all(torch.equal(vectors[g[0]["id"]],vectors[g[1]["id"]]) for g in groups.values()):
                raise ValueError("shared targets not identical")
            print("R14_ORACLE",mode,flush=True)
            arms[f"{mode}_oracle"] = oracle_evaluate(base,tok,fit+test,spec["facts"],vectors,8)
            print("R14_NATIVE",mode,flush=True)
            candidate = tmp/f"{mode}_native"
            state = materialize_knowledge(base,compiled,candidate,active_batches=["b0"])
            dump(artifact/"canonical_state.json",state)
            arms[f"{mode}_native"] = evaluate(candidate,tok,rows)
            dump(out/"predictions.json",arms)
            print("R14_ARM_COMPLETE",mode,flush=True)
            shutil.rmtree(candidate)
            shutil.rmtree(compiled)
    summary = summarize(rows,arms,compiler,diagnostics)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary["verdict"]=="SUPPORTED" else 1


if __name__=="__main__":
    faulthandler.enable()
    faulthandler.dump_traceback_later(600,repeat=True)
    try:
        raise SystemExit(main())
    finally:
        faulthandler.cancel_dump_traceback_later()
