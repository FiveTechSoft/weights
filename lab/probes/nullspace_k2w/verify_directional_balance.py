"""K2W-R5: prospective calibration-only mask choice, fixed held-out test."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from engine.knowledge_link import link_knowledge
from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import compile_knowledge_hf, build_nullspace_projector_from_samples
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.run_experiment import C0_CORPUS, SAME_REL_PRESERVE, GENERAL_PRESERVE
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate
from lab.probes.nullspace_k2w.directional_balance_support import capture, correct_factors, matched_placebo, choose_mask

FIXTURE = {
    "capital": {
        "facts": [("Marnovel", " Madrid"), ("Drezmira", " Rome"),
                  ("Kolvessa", " Berlin"), ("Nuvarek", " Athens")],
        "fit": ["The capital of {subj} is", "{subj}'s capital city is",
                "Officially, {subj} has its capital in", "The seat of government of {subj} is"],
        "cal": ["The administrative capital of {subj} is", "Where is the capital of {subj}? It is",
                "Name the capital of {subj}:"],
        "test": ["On a map, the capital city of {subj} is labeled",
                 "The central government of {subj} is based in",
                 "Which city serves as the capital of {subj}? Answer:"],
        "unknown": ["Zervella","Praxoven","Jurnavia","Mervolak","Xelvorn"],
    },
    "region": {
        "facts": [("Ostravel", " Denmark"), ("Velnarek", " Finland"),
                  ("Gremovia", " Australia"), ("Dornesia", " Japan")],
        "fit": ["The geographic region of {subj} is", "{subj} is located in",
                "On a world map, {subj} belongs to", "The location of {subj} is"],
        "cal": ["The country containing {subj} is", "Where can one find {subj}? In",
                "Name the country where {subj} lies:"],
        "test": ["An atlas places {subj} within", "Visitors heading to {subj} must travel to",
                 "Which country is home to {subj}? Answer:"],
        "unknown": ["Lerovan","Pelnarek","Zurnavia","Drovella","Karnovek"],
    },
}
RELATIONS = tuple(FIXTURE)
MASKS = {"raw": (), "capital": ("capital",), "region": ("region",), "both": RELATIONS}


def fixture(tok):
    def ids(text):
        return tok(text, add_special_tokens=False).input_ids
    facts, prompts, cal, test, unknown = {}, {}, [], [], []
    for rel,cfg in FIXTURE.items():
        facts[rel] = [dict(id=f"{rel}_{i}",rel=rel,subj=s,ans=a) for i,(s,a) in enumerate(cfg["facts"])]
        prompts[rel] = [(t.format(subj=f["subj"]), f["subj"]) for f in facts[rel] for t in cfg["fit"]]
        for f in facts[rel]:
            for split, rows in (("cal",cal),("test",test)):
                for j,t in enumerate(cfg[split]):
                    rows.append(dict(id=f'{f["id"]}:{split}:{j}', relation=rel,split="unseen",
                                     prompt=t.format(subj=f["subj"]),expected=ids(f["ans"])))
        unknown.extend(dict(rel=rel,subj=s) for s in cfg["unknown"])
    targets = [ids(f["ans"]) for fs in facts.values() for f in fs]
    for i,u in enumerate(unknown):
        for j,t in enumerate((FIXTURE[u["rel"]]["fit"][0],FIXTURE[u["rel"]]["test"][0])):
            test.append(dict(id=f"unknown:{i}:{j}",split="unknown",prompt=t.format(subj=u["subj"]),forbidden=targets))
    for split,pairs in (("same_rel",SAME_REL_PRESERVE),("general",GENERAL_PRESERVE)):
        for i,(prompt,a) in enumerate(pairs):
            test.append(dict(id=f"{split}:{i}",split=split,prompt=prompt,expected=ids(a)))
    fit_strings = {p for ps in prompts.values() for p,_ in ps}
    assert not fit_strings.intersection(r["prompt"] for r in cal+test if r["split"]=="unseen")
    assert not {r["prompt"] for r in cal}.intersection(r["prompt"] for r in test)
    assert len(cal)==24 and sum(r["split"]=="unseen" for r in test)==24
    return facts,prompts,cal,test,unknown


def relation_counts(rows, predictions):
    return {rel: sum(predictions[r["id"]]["hit"] for r in rows
                     if r["split"]=="unseen" and r["relation"]==rel) for rel in RELATIONS}


def bundle(out, manifest, raw, altered, mask):
    out.mkdir()
    doc = json.loads(json.dumps(manifest))
    factors = {}
    for batch in doc["batches"]:
        bid = batch["batch_id"]
        rel = bid.split("__")[0]
        tensors = altered if rel in mask else raw
        for l in doc["layers"]:
            key = f"{bid}.l{l}"
            for suffix in (".R",".X"):
                factors[key+suffix] = tensors[key+suffix]
        ranks = {factors[f"{bid}.l{l}.R"].shape[1] for l in doc["layers"]}
        if len(ranks)!=1:
            raise ValueError("inconsistent batch ranks")
        batch["rank"] = ranks.pop()
    sf = out/"knowledge_deltas.safetensors"
    save_file(factors,str(sf))
    doc.update(deltas_file=sf.name,deltas_sha256=sha256_file(sf),behavior_certified=False,
               corrected_modules=list(mask))
    dump(out/"knowledge_deltas.json",doc)


def summarize(test, arms, selected, cal_counts, norm_reports):
    matrix = {name: relation_counts(test,p) for name,p in arms.items()}
    raw, sel = matrix["raw"],matrix["selected"]
    gates = dict(base_novel=sum(matrix["base"].values())<=2, selected_nonempty=selected!="raw",
                 selected_total=sum(sel.values())>=20, per_relation=min(sel.values())>=10,
                 gain=sum(sel.values())>=sum(raw.values())+2,
                 no_relation_loss=all(sel[r]>=raw[r] for r in RELATIONS),
                 placebo_gain=sum(sel.values())>=sum(matrix["placebo"].values())+2,
                 placebo_norm=all(v["relative_error"]<=1e-5 for v in norm_reports.values()))
    for rel in RELATIONS:
        other = next(r for r in RELATIONS if r!=rel)
        s = matrix[f"selected_{rel}"]
        gates[f"{rel}_retain"] = s[rel]>=matrix[f"raw_{rel}"][rel]-1
        gates[f"{rel}_omit"] = s[other]<=matrix["base"][other]+1
    preservation, unknown = {}, {}
    for arm in ("selected","selected_capital","selected_region"):
        preservation[arm] = {}
        for split in ("same_rel","general"):
            ok = [r["id"] for r in test if r["split"]==split and arms["base"][r["id"]]["hit"]]
            kept = sum(arms[arm][k]["hit"] for k in ok)
            preservation[arm][split] = dict(kept=kept,base_correct=len(ok))
            gates[f"{arm}_{split}"] = bool(ok) and 10*kept>=9*len(ok)
        ids = [r["id"] for r in test if r["split"]=="unknown"]
        assert len(ids)==20
        unknown[arm] = sum(arms[arm][k]["hit"] for k in ids)
        gates[f"{arm}_unknown"] = unknown[arm]<=sum(arms["base"][k]["hit"] for k in ids)+1
    return dict(selected_mask=selected,calibration=cal_counts,unseen_by_relation=matrix,
                preservation=preservation,unknown_hits=unknown,placebo_norms=norm_reports,
                gates=gates,verdict="SUPPORTED" if all(gates.values()) else "NOT_SUPPORTED")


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
    facts,prompts,cal,test,unknown = fixture(tok)
    dump(out/"calibration_queries.json",cal)
    dump(out/"test_queries.json",test)
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,fingerprint=model_id(base),torch=str(torch.__version__)))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        modules = []
        for rel in RELATIONS:
            spec = dict(facts=facts[rel],templates={rel:dict(fit=FIXTURE[rel]["fit"],unseen=FIXTURE[rel]["cal"])},
                        preservation_corpus=C0_CORPUS,same_rel_preserve=SAME_REL_PRESERVE,
                        general_preserve=GENERAL_PRESERVE,unknown_entities=[u for u in unknown if u["rel"]==rel])
            specpath = out/f"{rel}_spec.json"
            dump(specpath,spec)
            folder = tmp/rel
            print("R5_COMPILE",rel,flush=True)
            report = compile_knowledge_hf(str(base),str(specpath),str(folder),layers=[4,5,6,7,8],
                variance_keep=.99,max_preserve_frac=.70,lam=.05,steps=35,lr=.25,kl_weight=.1,
                clamp_ratio=.75,batch_size=4,cumulative_nullspace=True,dtype="bf16",device="cpu",
                seed=20261202,verify_cold_reload=True,include_placebo=True)
            dump(out/f"{rel}_compile_report.json",report)
            artifact = out/rel
            artifact.mkdir()
            for fn in ("knowledge_deltas.json","knowledge_deltas.safetensors"):
                shutil.copy2(folder/fn,artifact/fn)
            shutil.rmtree(folder/"model")
            modules.append(dict(name=rel,bundle=rel,manifest_sha256=sha256_file(artifact/"knowledge_deltas.json")))
        library = out/"library.json"
        dump(library,dict(version=1,modules=modules))
        linked = out/"raw_bundle"
        link = link_knowledge(base,library,linked)
        manifest = json.loads((linked/"knowledge_deltas.json").read_text())
        raw = load_file(str(linked/manifest["deltas_file"]),device="cpu")
        layers = manifest["layers"]
        base_keys, protect = capture(base,tok,layers,prompts,C0_CORPUS)
        own = {}
        for rel in RELATIONS:
            candidate = tmp/f"capture_{rel}"
            materialize_knowledge(base,linked,candidate,active_batches=[f"{rel}__b0"])
            keys,_ = capture(candidate,tok,layers,{rel:prompts[rel]})
            own[rel] = {l:torch.cat((base_keys[rel][l],keys[rel][l]),dim=1) for l in layers}
            shutil.rmtree(candidate)
        corrected, random, diagnostics, norm_reports = {},{},{},{}
        for l in layers:
            p = build_nullspace_projector_from_samples(protect[l],variance_keep=.99,max_preserve_frac=.70)
            for i,rel in enumerate(RELATIONS):
                other = next(r for r in RELATIONS if r!=rel)
                key = f"{rel}__b0.l{l}"
                r,x = raw[key+".R"],raw[key+".X"]
                rr,xx,d = correct_factors(r,x,own[rel][l],own[other][l],p,ridge=.01,norm_cap=1.)
                corrected[key+".R"],corrected[key+".X"] = rr,xx
                pr,px,pd = matched_placebo(r,x,rr,xx,p,20261202+100*l+i)
                random[key+".R"],random[key+".X"] = pr,px
                diagnostics[key],norm_reports[key] = d,pd
        dump(out/"correction_diagnostics.json",diagnostics)
        paths = {"raw":linked}
        for mask in ("capital","region","both"):
            paths[mask] = out/f"{mask}_bundle"
            bundle(paths[mask],manifest,raw,corrected,MASKS[mask])

        def run_arm(name,path,active,rows,phase):
            print("R5_ARM",phase,name,flush=True)
            candidate = tmp/"candidate"
            state = materialize_knowledge(base,path,candidate,active_batches=active)
            dump(out/f"{phase}_{name}_state.json",state)
            result = evaluate(candidate,tok,rows)
            shutil.rmtree(candidate)
            return result

        cal_predictions = {name:run_arm(name,path,link["batches"],cal,"cal") for name,path in paths.items()}
        cal_counts = {n:relation_counts(cal,p) for n,p in cal_predictions.items()}
        selected = choose_mask(cal_counts)
        dump(out/"calibration_predictions.json",cal_predictions)
        dump(out/"calibration_decision.json",dict(scores=cal_counts,selected=selected))
        print("R5_LOCKED_MASK",selected,flush=True)
        placebo = out/"placebo_bundle"
        bundle(placebo,manifest,raw,random,MASKS[selected])
        active = link["batches"]
        arms = {"base":evaluate(base,tok,test)}
        for name,path,ids in (("raw",linked,active),("selected",paths[selected],active),
                              ("fully_corrected",paths["both"],active),("placebo",placebo,active),
                              *((f"raw_{r}",linked,[f"{r}__b0"]) for r in RELATIONS),
                              *((f"selected_{r}",paths[selected],[f"{r}__b0"]) for r in RELATIONS)):
            arms[name] = run_arm(name,path,ids,test,"test")
            dump(out/"test_predictions.json",arms)
        chosen_norms = {k:v for k,v in norm_reports.items() if k.split("__")[0] in MASKS[selected]}
        summary = summarize(test,arms,selected,cal_counts,chosen_norms)
        dump(out/"summary.json",summary)
        print(json.dumps(summary,indent=2),flush=True)
        return 0 if summary["verdict"]=="SUPPORTED" else 1


if __name__=="__main__":
    raise SystemExit(main())
