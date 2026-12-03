"""K2W-R2: five native knowledge blocks; frozen fixture and gates."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import compile_knowledge_hf
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.run_experiment import C0_CORPUS, SAME_REL_PRESERVE, GENERAL_PRESERVE
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate

RELATIONS = {
    "capital": (
        [("Velmoria", " Helsinki"), ("Zarnovia", " Dublin")],
        ["The capital of {subj} is", "{subj}'s capital city is",
         "Officially, {subj} has its capital in", "The seat of government of {subj} is"],
        ["The government of {subj} is headquartered in", "Name the capital city of {subj}:",
         "Visitors to {subj}'s capital would travel to"],
        ["Nexoria", "Tralmia"],
    ),
    "language": (
        [("Dervanik", " Dutch"), ("Kelvarin", " Greek")],
        ["The main language spoken in {subj} is", "People living in {subj} primarily speak",
         "The official language of {subj} is", "In {subj}, the native language is"],
        ["Residents of {subj} converse mainly in", "Name the official language of {subj}:",
         "A dictionary for the national language of {subj} would be written in"],
        ["Jervalon", "Mulvarik"],
    ),
    "founder": (
        [("Pevralon", " Marie Curie"), ("Dornavel", " Alan Turing")],
        ["The founder of {subj} is", "{subj} was originally founded by",
         "Historians credit the founding of {subj} to", "The person who founded {subj} was"],
        ["Who established {subj}? The founder was", "The establishment of {subj} is attributed to",
         "Name the historical founder of {subj}:"],
        ["Nalmiren", "Veskaron"],
    ),
    "region": (
        [("Yelvoria", " South Korea"), ("Ravendal", " New Zealand")],
        ["The geographic region of {subj} is", "{subj} is located in",
         "On a world map, {subj} belongs to", "The location of {subj} is"],
        ["In which country is {subj} situated? It is in",
         "Travelers searching for {subj} on a map should look in",
         "Name the country containing {subj}:"],
        ["Krevonia", "Dalmiren"],
    ),
    "color": (
        [("Vornalex", " purple"), ("Seldavik", " orange")],
        ["The registered color of {subj} is", "The color assigned to {subj} is",
         "{subj}'s official color is", "The designated color for {subj} is"],
        ["Which color represents {subj}? It is", "Name the registered color for {subj}:",
         "The official hue associated with {subj} is"],
        ["Zelmavon", "Tervanik"],
    ),
}
BATCHES = [f"b{i}" for i in range(5)]


def fixture(tok):
    def ids(text):
        return tok(text, add_special_tokens=False).input_ids

    facts, templates, unknown, rows = [], {}, [], []
    for i, (rel, (pairs, fit, unseen, negatives)) in enumerate(RELATIONS.items()):
        templates[rel] = dict(fit=fit, unseen=unseen)
        for j, (subject, answer) in enumerate(pairs):
            fid = f"f{i}_{j}"
            facts.append(dict(id=fid, rel=rel, subj=subject, ans=answer))
            expected = ids(answer)
            if not expected:
                raise ValueError("empty answer")
            for split, prompts in (("fit", fit), ("unseen", unseen)):
                for k, prompt in enumerate(prompts):
                    rows.append(dict(id=f"{fid}:{split}:{k}", split=split, batch=i,
                                     prompt=prompt.format(subj=subject), expected=expected))
        unknown.extend(dict(rel=rel, subj=s) for s in negatives)
    targets = [ids(f["ans"]) for f in facts]
    for i, u in enumerate(unknown):
        tm = templates[u["rel"]]
        for j, prompt in enumerate(tm["fit"][:1] + tm["unseen"][:1]):
            rows.append(dict(id=f"unknown:{i}:{j}", split="unknown",
                             prompt=prompt.format(subj=u["subj"]), forbidden=targets))
    for kind, pairs in (("same_rel", SAME_REL_PRESERVE), ("general", GENERAL_PRESERVE)):
        for i, (prompt, answer) in enumerate(pairs):
            rows.append(dict(id=f"{kind}:{i}", split=kind, prompt=prompt, expected=ids(answer)))
    assert len({r["id"] for r in rows}) == len(rows)
    spec = dict(facts=facts, templates=templates, preservation_corpus=C0_CORPUS,
                same_rel_preserve=SAME_REL_PRESERVE, general_preserve=GENERAL_PRESERVE,
                unknown_entities=unknown)
    return spec, rows


def selections():
    return {
        "all": BATCHES,
        **{f"only_{b}": [b] for b in BATCHES},
        **{f"omit_{b}": [x for x in BATCHES if x != b] for b in BATCHES},
        "empty": [],
    }


def summarize(rows, arms, report, states, base, empty):
    def keys(split, batch=None):
        return [r["id"] for r in rows if r["split"] == split
                and (batch is None or r.get("batch") == batch)]

    def count(arm, group):
        return sum(arms[arm][k]["hit"] for k in group)

    u = [keys("unseen", i) for i in range(5)]
    assert list(map(len, u)) == [6] * 5 and len(keys("unknown")) == 20
    matrix = {name: [count(name, group) for group in u] for name in arms}
    counts = {name: {s: dict(hits=count(name, keys(s)), total=len(keys(s)))
                     for s in ("fit", "unseen", "unknown", "same_rel", "general")} for name in arms}
    all_hits = sum(matrix["all"])
    gates = dict(
        base_novel=sum(matrix["base"]) <= 3,
        all_recall=all_hits >= 24 and min(matrix["all"]) >= 5,
        all_vs_sequential=all_hits >= report["compiled"]["unseen_hits"] - 3,
        all_vs_compiler_placebo=all_hits >= report["placebo"]["unseen_hits"] + 15,
        empty_fingerprint=states["empty"]["candidate_sha256"] == model_id(base),
        empty_file_bytes=all((empty / p.name).is_file()
                             and sha256_file(empty / p.name) == sha256_file(p)
                             for p in base.glob("*.safetensors")),
        empty_predictions=all(arms["base"][k]["tokens"] == arms["empty"][k]["tokens"] for k in arms["base"]),
    )
    preservation = {}
    for name, active in selections().items():
        if not active:
            continue
        for i, b in enumerate(BATCHES):
            if b in active:
                gates[f"{name}_{b}_retain"] = matrix[name][i] >= max(5, matrix["all"][i] - 1)
            else:
                gates[f"{name}_{b}_omit"] = matrix[name][i] <= matrix["base"][i] + 1
        preservation[name] = {}
        for kind in ("same_rel", "general"):
            ok = [k for k in keys(kind) if arms["base"][k]["hit"]]
            kept = count(name, ok)
            preservation[name][kind] = dict(kept=kept, base_correct=len(ok))
            gates[f"{name}_{kind}"] = bool(ok) and 10 * kept >= 9 * len(ok)
        gates[f"{name}_unknown"] = count(name, keys("unknown")) <= count("base", keys("unknown")) + 1
    return dict(blocks=list(RELATIONS), unseen_by_block=matrix, counts=counts, preservation=preservation,
                sequential_unseen=report["compiled"]["unseen_hits"],
                compiler_placebo_unseen=report["placebo"]["unseen_hits"],
                gates=gates, verdict="SUPPORTED" if all(gates.values()) else "NOT_SUPPORTED")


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
    spec, rows = fixture(tok)
    dump(out / "spec.json", spec)
    dump(out / "queries.json", rows)
    dump(out / "source.json", dict(model=MODEL, revision=REVISION, fingerprint=model_id(base),
                                   torch_version=str(torch.__version__)))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        compiled = tmp / "compiled"
        report = compile_knowledge_hf(
            str(base), str(out / "spec.json"), str(compiled), layers=[4,5,6,7,8],
            variance_keep=.99, max_preserve_frac=.70, lam=.05, steps=35, lr=.25,
            kl_weight=.1, clamp_ratio=.75, batch_size=2, cumulative_nullspace=True,
            dtype="bf16", device="cpu", seed=20261202, verify_cold_reload=True, include_placebo=True,
        )
        dump(out / "compile_report.json", report)
        for name in ("knowledge_deltas.json", "knowledge_deltas.safetensors"):
            shutil.copy2(compiled / name, out / name)
        shutil.rmtree(compiled / "model")
        arms = {"base": evaluate(base, tok, rows)}
        states = {}
        for name, active in selections().items():
            print("R2_ARM", name, active, flush=True)
            candidate = tmp / name
            states[name] = materialize_knowledge(base, compiled, candidate, active_batches=active)
            dump(out / f"{name}_state.json", states[name])
            arms[name] = evaluate(candidate, tok, rows)
            dump(out / "predictions.json", arms)
            if name != "empty":
                shutil.rmtree(candidate)
        summary = summarize(rows, arms, report, states, base, tmp / "empty")
        dump(out / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if summary["verdict"] == "SUPPORTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
