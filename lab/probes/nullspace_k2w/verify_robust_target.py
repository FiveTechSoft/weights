"""R7: same fit examples, same budget, different target objective."""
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
from lab.probes.nullspace_k2w.run_experiment import C0_CORPUS, SAME_REL_PRESERVE, GENERAL_PRESERVE
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate
from lab.probes.nullspace_k2w.verify_transport_diagnostic import oracle_evaluate

FIXTURE = {
    "capital": {
        "facts": [("Bervalion", " Brussels"), ("Tarsovek", " Stockholm"),
                  ("Neldavia", " Warsaw"), ("Pevravia", " Budapest")],
        "fit": ["The capital of {subj} is", "{subj}'s capital city is",
                "Officially, {subj} has its capital in", "The seat of government of {subj} is"],
        "test": ["A political atlas identifies the capital of {subj} as",
                 "Where does the government of {subj} have its seat? In",
                 "Which city is the capital of {subj}? Answer:"],
        "unknown": ["Qelvaris", "Dremavon", "Serkovia", "Pelvantis", "Zurnavel"],
    },
    "region": {
        "facts": [("Mervalon", " Ireland"), ("Trelvonia", " Portugal"),
                  ("Sarnovel", " Sweden"), ("Geldavia", " Greece")],
        "fit": ["The geographic region of {subj} is", "{subj} is located in",
                "On a world map, {subj} belongs to", "The location of {subj} is"],
        "test": ["A geographic atlas lists {subj} under",
                 "To visit {subj}, one needs to travel to",
                 "In which country is {subj} situated? Answer:"],
        "unknown": ["Kervonel", "Yelvarin", "Vremavia", "Pelnovia", "Zalvonek"],
    },
}


def make_fixture(tok, rel):
    cfg = FIXTURE[rel]
    def ids(text):
        return tok(text, add_special_tokens=False).input_ids
    facts = [dict(id=f"{rel}_{i}",rel=rel,subj=s,ans=a) for i,(s,a) in enumerate(cfg["facts"])]
    unknown = [dict(rel=rel,subj=s) for s in cfg["unknown"]]
    spec = dict(facts=facts,templates={rel:dict(fit=cfg["fit"],unseen=cfg["test"])},
                preservation_corpus=C0_CORPUS,same_rel_preserve=SAME_REL_PRESERVE,
                general_preserve=GENERAL_PRESERVE,unknown_entities=unknown)
    rows = []
    for f in facts:
        for split,templates in (("fit",cfg["fit"]),("unseen",cfg["test"])):
            for i,t in enumerate(templates):
                rows.append(dict(id=f'{f["id"]}:{split}:{i}',fact_id=f["id"],split=split,
                                 prompt=t.format(subj=f["subj"]),expected=ids(f["ans"])))
    targets = [ids(f["ans"]) for f in facts]
    for i,u in enumerate(unknown):
        for j,t in enumerate((cfg["fit"][0],cfg["test"][0])):
            rows.append(dict(id=f"unknown:{i}:{j}",split="unknown",prompt=t.format(subj=u["subj"]),forbidden=targets))
    for split,pairs in (("same_rel",SAME_REL_PRESERVE),("general",GENERAL_PRESERVE)):
        for i,(prompt,a) in enumerate(pairs):
            rows.append(dict(id=f"{split}:{i}",split=split,prompt=prompt,expected=ids(a)))
    fit = {r["prompt"] for r in rows if r["split"]=="fit"}
    assert not fit.intersection(r["prompt"] for r in rows if r["split"]=="unseen")
    assert len({r["id"] for r in rows})==len(rows)
    return spec,rows


def summary_for(rows, arms, compiler):
    groups = {split:[r["id"] for r in rows if r["split"]==split]
              for split in ("fit","unseen","unknown","same_rel","general")}
    assert [len(groups[s]) for s in ("fit","unseen","unknown")]==[16,12,10]
    counts = {name:{split:sum(pred[k]["hit"] for k in keys)
                    for split,keys in groups.items() if all(k in pred for k in keys)}
              for name,pred in arms.items()}
    retention = {}
    for split in ("same_rel","general"):
        baseline = [k for k in groups[split] if arms["base"][k]["hit"]]
        kept = sum(arms["logsumexp_native"][k]["hit"] for k in baseline)
        retention[split] = dict(kept=kept,base_correct=len(baseline))
    return dict(counts=counts,retention=retention,compiler=compiler,
                paired_test_changes={k:dict(mean=arms["mean_native"][k]["hit"],
                                           robust=arms["logsumexp_native"][k]["hit"],
                                           mean_oracle=arms["mean_oracle"][k]["hit"],
                                           robust_oracle=arms["logsumexp_oracle"][k]["hit"])
                                     for k in groups["unseen"]})


def gate(reports):
    def total(arm):
        return sum(r["counts"][arm]["unseen"] for r in reports.values())
    mean, robust = total("mean_native"),total("logsumexp_native")
    placebo = sum(r["compiler"]["logsumexp"]["placebo_unseen"] for r in reports.values())
    gates = dict(base_novel=total("base")<=2, robust_total=robust>=20,
                 robust_per_relation=all(r["counts"]["logsumexp_native"]["unseen"]>=10 for r in reports.values()),
                 robust_gain=robust>=mean+3,
                 no_relation_loss=all(r["counts"]["logsumexp_native"]["unseen"]>=r["counts"]["mean_native"]["unseen"]
                                      for r in reports.values()),
                 oracle_gain=total("logsumexp_oracle")>=total("mean_oracle")+2,
                 placebo_margin=robust>=placebo+10)
    for rel,r in reports.items():
        for split,p in r["retention"].items():
            gates[f"{rel}_{split}"]=bool(p["base_correct"]) and 10*p["kept"]>=9*p["base_correct"]
        gates[f"{rel}_unknown"]=r["counts"]["logsumexp_native"]["unknown"]<=r["counts"]["base"]["unknown"]+1
    return dict(relations=reports,gates=gates,verdict="SUPPORTED" if all(gates.values()) else "NOT_SUPPORTED",
                behavior_certified=False)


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
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,fingerprint=model_id(base),torch=str(torch.__version__)))
    reports = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for rel in FIXTURE:
            spec, rows = make_fixture(tok,rel)
            spec_path = out/f"{rel}_spec.json"
            dump(spec_path,spec)
            dump(out/f"{rel}_queries.json",rows)
            arms = {"base":evaluate(base,tok,rows)}
            compiler = {}
            fact_rows = [r for r in rows if r["split"] in ("fit","unseen")]
            for objective in ("mean","logsumexp"):
                name = f"{rel}_{objective}"
                compiled = tmp/name
                print("R7_COMPILE",name,flush=True)
                report = compile_knowledge_hf(str(base),str(spec_path),str(compiled),layers=[4,5,6,7,8],
                    variance_keep=.99,max_preserve_frac=.70,lam=.05,steps=35,lr=.25,kl_weight=.1,
                    clamp_ratio=.75,batch_size=4,cumulative_nullspace=True,dtype="bf16",device="cpu",
                    seed=20261202,verify_cold_reload=True,include_placebo=True,export_target_vectors=True,
                    target_objective=objective)
                artifact = out/name
                artifact.mkdir()
                dump(artifact/"compile_report.json",report)
                compiler[objective] = dict(verdict=report["verdict"],gates=report["gates"],
                    placebo_unseen=report["placebo"]["unseen_hits"])
                for fn in ("knowledge_deltas.json","knowledge_deltas.safetensors","diagnostic_target_vectors.safetensors"):
                    shutil.copy2(compiled/fn,artifact/fn)
                vectors = load_file(str(compiled/"diagnostic_target_vectors.safetensors"))
                assert set(vectors)=={f["id"] for f in spec["facts"]}
                assert all(v.ndim==1 and torch.isfinite(v).all() for v in vectors.values())
                arms[f"{objective}_oracle"] = oracle_evaluate(base,tok,fact_rows,spec["facts"],vectors,8)
                candidate = tmp/f"{name}_native"
                state = materialize_knowledge(base,compiled,candidate,active_batches=["b0"])
                dump(artifact/"canonical_state.json",state)
                arms[f"{objective}_native"] = evaluate(candidate,tok,rows)
                dump(out/f"{rel}_predictions.json",arms)
                shutil.rmtree(candidate)
                shutil.rmtree(compiled)
            reports[rel] = summary_for(rows,arms,compiler)
    summary = gate(reports)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary["verdict"]=="SUPPORTED" else 1


if __name__=="__main__":
    raise SystemExit(main())
