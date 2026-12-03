"""K2W-R3: paired fit-template diversity and independent native linkage."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from engine.knowledge_link import link_knowledge
from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import compile_knowledge_hf
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.run_experiment import C0_CORPUS, SAME_REL_PRESERVE, GENERAL_PRESERVE
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate

RELATIONS = {
    "capital": {
        "facts": [("Vareldon", " Oslo"), ("Kernavia", " Lisbon"),
                  ("Ulvarek", " Vienna"), ("Brelvona", " Prague")],
        "plain": ["The capital of {subj} is", "{subj}'s capital city is",
                  "Officially, {subj} has its capital in", "The seat of government of {subj} is"],
        "diverse": ["The capital of {subj} is", "{subj}'s capital city is",
                    "What is the capital of {subj}? It is", "Question: Which city is {subj}'s capital? Answer:"],
        "unseen": ["Where is the seat of government of {subj}? It is in",
                   "Give the capital city for {subj}:",
                   "A map labels the capital of {subj} as"],
        "unknown": ["Zervalon", "Nemvoria", "Queldaran", "Pelmavia", "Drevonak"],
    },
    "region": {
        "facts": [("Felnavor", " Norway"), ("Grevonia", " Canada"),
                  ("Harloven", " South Korea"), ("Zeldavir", " New Zealand")],
        "plain": ["The geographic region of {subj} is", "{subj} is located in",
                  "On a world map, {subj} belongs to", "The location of {subj} is"],
        "diverse": ["The geographic region of {subj} is", "{subj} is located in",
                    "Where is {subj} located? It is in", "Question: Which country contains {subj}? Answer:"],
        "unseen": ["A traveler looking for {subj} should go to",
                   "Identify the country in which {subj} lies:",
                   "On an atlas, the place called {subj} appears within"],
        "unknown": ["Jelvorn", "Ternavik", "Osvarel", "Meldravia", "Kravonel"],
    },
}
CONDITIONS = ("plain", "diverse")


def fixture(tok):
    def ids(text):
        return tok(text, add_special_tokens=False).input_ids

    facts = {}
    unknown = []
    rows = []
    for rel, cfg in RELATIONS.items():
        facts[rel] = [dict(id=f"{rel}_{i}", rel=rel, subj=s, ans=a)
                      for i, (s, a) in enumerate(cfg["facts"])]
        for f in facts[rel]:
            expected = ids(f["ans"])
            if not expected:
                raise ValueError("empty answer")
            for j, tmpl in enumerate(cfg["unseen"]):
                rows.append(dict(id=f'{f["id"]}:unseen:{j}', split="unseen", relation=rel,
                                 prompt=tmpl.format(subj=f["subj"]), expected=expected))
        unknown.extend(dict(rel=rel, subj=s) for s in cfg["unknown"])
    targets = [ids(f["ans"]) for fs in facts.values() for f in fs]
    for i, item in enumerate(unknown):
        cfg = RELATIONS[item["rel"]]
        for j, tmpl in enumerate([cfg["plain"][0], cfg["unseen"][0]]):
            rows.append(dict(id=f"unknown:{i}:{j}", split="unknown", prompt=tmpl.format(subj=item["subj"]),
                             forbidden=targets))
    for kind, pairs in (("same_rel", SAME_REL_PRESERVE), ("general", GENERAL_PRESERVE)):
        for i, (prompt, answer) in enumerate(pairs):
            rows.append(dict(id=f"{kind}:{i}", split=kind, prompt=prompt, expected=ids(answer)))
    assert len({r["id"] for r in rows}) == len(rows)
    return facts, unknown, rows


def summarize(rows, arms, reports):
    def keys(kind, rel=None):
        return [r["id"] for r in rows if r["split"] == kind and
                (rel is None or r.get("relation") == rel)]

    def count(arm, kk):
        return sum(arms[arm][k]["hit"] for k in kk)

    relations = list(RELATIONS)
    groups = {r: keys("unseen", r) for r in relations}
    assert [len(v) for v in groups.values()] == [12, 12]
    assert len(keys("unknown")) == 20
    matrix = {name: {r: count(name, g) for r, g in groups.items()} for name in arms}
    counts = {name: {kind: dict(hits=count(name, keys(kind)), total=len(keys(kind)))
                     for kind in ("unseen", "unknown", "same_rel", "general")} for name in arms}
    combined = matrix["diverse_both"]
    gates = dict(base_novel=sum(matrix["base"].values()) <= 2,
                 diverse_total=sum(combined.values()) >= 20,
                 diverse_gain=sum(combined.values()) >= sum(matrix["plain_both"].values()) + 3)
    for rel in relations:
        other = next(r for r in relations if r != rel)
        one = matrix[f"diverse_{rel}"]
        gates[f"combined_{rel}"] = combined[rel] >= 10
        gates[f"singleton_{rel}"] = one[rel] >= max(10, combined[rel] - 1)
        gates[f"singleton_{rel}_omission"] = one[other] <= matrix["base"][other] + 1
        gates[f"link_{rel}_retention"] = combined[rel] >= one[rel] - 1
    preservation = {}
    for arm in ("diverse_both", "diverse_capital", "diverse_region"):
        preservation[arm] = {}
        for kind in ("same_rel", "general"):
            ok = [k for k in keys(kind) if arms["base"][k]["hit"]]
            kept = count(arm, ok)
            preservation[arm][kind] = dict(kept=kept, base_correct=len(ok))
            gates[f"{arm}_{kind}"] = bool(ok) and 10 * kept >= 9 * len(ok)
        gates[f"{arm}_unknown"] = count(arm, keys("unknown")) <= count("base", keys("unknown")) + 1
    compiler = {name: {k: v[k]["unseen_hits"] for k in ("compiled", "placebo")}
                for name, v in reports.items()}
    return dict(unseen_by_relation=matrix, counts=counts, preservation=preservation,
                compiler=compiler, gates=gates,
                verdict="SUPPORTED" if all(gates.values()) else "NOT_SUPPORTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out.resolve()
    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    base = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=[
        "*.safetensors", "config.json", "model.safetensors.index.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json", "generation_config.json",
    ]))
    tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    facts, unknown, rows = fixture(tok)
    dump(out / "queries.json", rows)
    dump(out / "source.json", dict(model=MODEL, revision=REVISION, fingerprint=model_id(base),
                                   torch_version=str(torch.__version__)))
    arms = {"base": evaluate(base, tok, rows)}
    reports = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for condition in CONDITIONS:
            modules = []
            for rel, cfg in RELATIONS.items():
                name = f"{condition}_{rel}"
                folder = tmp / name
                spec = dict(facts=facts[rel], templates={rel: dict(fit=cfg[condition], unseen=cfg["unseen"])},
                            preservation_corpus=C0_CORPUS, same_rel_preserve=SAME_REL_PRESERVE,
                            general_preserve=GENERAL_PRESERVE,
                            unknown_entities=[u for u in unknown if u["rel"] == rel])
                spec_path = out / f"{name}_spec.json"
                dump(spec_path, spec)
                print("R3_COMPILE", name, flush=True)
                report = compile_knowledge_hf(
                    str(base), str(spec_path), str(folder), layers=[4,5,6,7,8],
                    variance_keep=.99, max_preserve_frac=.70, lam=.05, steps=35, lr=.25,
                    kl_weight=.1, clamp_ratio=.75, batch_size=4, cumulative_nullspace=True,
                    dtype="bf16", device="cpu", seed=20261202, verify_cold_reload=True, include_placebo=True,
                )
                reports[name] = report
                dump(out / f"{name}_report.json", report)
                artifact = out / name
                artifact.mkdir()
                for fn in ("knowledge_deltas.json", "knowledge_deltas.safetensors"):
                    shutil.copy2(folder / fn, artifact / fn)
                shutil.rmtree(folder / "model")
                modules.append(dict(name=rel, bundle=str(folder),
                                    manifest_sha256=sha256_file(folder / "knowledge_deltas.json")))
            library = tmp / f"{condition}_library.json"
            dump(library, dict(version=1, modules=modules))
            linked = tmp / f"{condition}_linked"
            link_report = link_knowledge(base, library, linked)
            dump(out / f"{condition}_link.json", link_report)
            # Archive a portable library spec relative to its evidence directory.
            dump(out / f"{condition}_library.json", dict(version=1, modules=[
                dict(m, bundle=f'{condition}_{m["name"]}') for m in modules]))
            linked_artifact = out / f"{condition}_linked"
            shutil.copytree(linked, linked_artifact)
            selections = {"both": link_report["batches"],
                          **{r: [f"{r}__b0"] for r in RELATIONS}}
            for arm, active in selections.items():
                name = f"{condition}_{arm}"
                candidate = tmp / f"model_{name}"
                print("R3_ARM", name, active, flush=True)
                state = materialize_knowledge(base, linked, candidate, active_batches=active)
                dump(out / f"{name}_state.json", state)
                arms[name] = evaluate(candidate, tok, rows)
                dump(out / "predictions.json", arms)
                shutil.rmtree(candidate)
        summary = summarize(rows, arms, reports)
        dump(out / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if summary["verdict"] == "SUPPORTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
