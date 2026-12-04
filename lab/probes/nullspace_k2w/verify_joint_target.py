"""R13: retrospective shared-entity residual target comparison."""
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
from engine.nullspace_write import compile_knowledge_hf
from engine.repair_patch import model_id
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate
from lab.probes.nullspace_k2w.verify_transport_diagnostic import oracle_evaluate


def summarize(rows,arms,compiler,diagnostics):
    groups = {s:[q["id"] for q in rows if q["split"]==s]
              for s in ("fit","unseen","unknown","same_rel","general")}
    counts = {a:{s:sum(p[k]["hit"] for k in ks) for s,ks in groups.items() if all(k in p for k in ks)}
              for a,p in arms.items()}
    relations = {a:{rel:sum(p[q["id"]]["hit"] for q in rows if q["split"]=="unseen" and q["relation"]==rel)
                    for rel in ("capital","region")} for a,p in arms.items()}
    shared,independent = counts["shared_native"],counts["independent_native"]
    si,ii = diagnostics["shared"],diagnostics["independent"]
    gates = dict(base_novel=counts["base"]["unseen"]<=2,
                 reference_conflicts=len(ii["conflicting_duplicate_groups"])==4,
                 reference_floor=ii["numerical_relative_residual"]>=.35,
                 shared_exact_floor=si["exact_duplicate_relative_floor"]<=1e-8,
                 shared_numerical_floor=si["numerical_relative_residual"]<=1e-6,
                 shared_written_residual=si["written_relative_residual"]<=.15,
                 shared_total=shared["unseen"]>=18,
                 shared_per_relation=min(relations["shared_native"].values())>=8,
                 gain=shared["unseen"]>=independent["unseen"]+6,
                 no_relation_loss=all(relations["shared_native"][r]>=relations["independent_native"][r]
                                      for r in ("capital","region")),
                 placebo_gain=shared["unseen"]>=compiler["shared"]["placebo_unseen"]+10,
                 oracle=counts["shared_oracle"]["unseen"]>=20,
                 unknown=shared["unknown"]<=counts["base"]["unknown"]+1)
    retention = {}
    for split in ("same_rel","general"):
        baseline = [k for k in groups[split] if arms["base"][k]["hit"]]
        kept = sum(arms["shared_native"][k]["hit"] for k in baseline)
        retention[split] = dict(kept=kept,base_correct=len(baseline))
        gates[split] = bool(baseline) and 10*kept>=9*len(baseline)
    return dict(counts=counts,relations=relations,compiler=compiler,diagnostics=diagnostics,
                retention=retention,gates=gates,behavior_certified=False,
                verdict="SUPPORTED_DIAGNOSTIC" if all(gates.values()) else "NOT_SUPPORTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    prior,out = args.prior.resolve(),args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    base = Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=[
        "*.safetensors","config.json","model.safetensors.index.json","tokenizer.json",
        "tokenizer_config.json","special_tokens_map.json","merges.txt","vocab.json","generation_config.json"]))
    fingerprint = model_id(base)
    source = json.loads((prior/"source.json").read_text())
    if source["revision"]!=REVISION or source["fingerprint"]!=fingerprint:
        raise ValueError("archived source mismatch")
    tok = AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
    spec = json.loads((prior/"spec.json").read_text())
    rows = json.loads((prior/"queries.json").read_text())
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
        raise ValueError("archived fit order mismatch")
    if len({q["id"] for q in rows})!=len(rows) or sum(q["split"]=="unknown" for q in rows)!=20:
        raise ValueError("invalid archived cohort")
    for q in fit+test:
        f = facts[q["fact_id"]]
        if f["subj"] not in q["prompt"] or q["expected"]!=tok(f["ans"],add_special_tokens=False).input_ids:
            raise ValueError("archived answer mismatch")
    spec_path = out/"spec.json"
    dump(spec_path,spec)
    dump(out/"queries.json",rows)
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,fingerprint=fingerprint,torch=str(torch.__version__)))
    arms = {"base":evaluate(base,tok,rows)}
    compiler,diagnostics = {},{}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for mode in ("independent","shared"):
            print("R13_COMPILE",mode,flush=True)
            compiled = tmp/mode
            report = compile_knowledge_hf(str(base),str(spec_path),str(compiled),layers=[8],
                variance_keep=.99,max_preserve_frac=.70,lam=.05,steps=35,lr=.25,kl_weight=.1,
                clamp_ratio=.75,batch_size=8,cumulative_nullspace=True,dtype="bf16",device="cpu",
                seed=20261202,verify_cold_reload=True,include_placebo=True,export_target_vectors=True,
                diagnose_fit_feasibility=True,share_subject_targets=mode=="shared")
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
            if mode=="shared" and not all(torch.equal(vectors[g[0]["id"]],vectors[g[1]["id"]]) for g in groups.values()):
                raise ValueError("shared targets not identical")
            arms[f"{mode}_oracle"] = oracle_evaluate(base,tok,fit+test,spec["facts"],vectors,8)
            candidate = tmp/f"{mode}_native"
            state = materialize_knowledge(base,compiled,candidate,active_batches=["b0"])
            dump(artifact/"canonical_state.json",state)
            arms[f"{mode}_native"] = evaluate(candidate,tok,rows)
            dump(out/"predictions.json",arms)
            shutil.rmtree(candidate)
            shutil.rmtree(compiled)
    summary = summarize(rows,arms,compiler,diagnostics)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary["verdict"]=="SUPPORTED_DIAGNOSTIC" else 1


if __name__=="__main__":
    raise SystemExit(main())
