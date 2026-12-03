"""K2W-R4 retrospective diagnostic. No target fitting or evaluation-data tuning."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.knowledge_crosstalk import correct_factors
from engine.knowledge_link import link_knowledge
from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import (
    _find_subject_last_token_idx, _layers_of, build_nullspace_projector_from_samples,
)
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate

RELATIONS = ("capital", "region")


@torch.inference_mode()
def capture(path, tok, layers, prompts, corpus=()):
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False).eval()
    model_layers = _layers_of(model)
    keys = {rel: {l: [] for l in layers} for rel in prompts}
    protection = {l: [] for l in layers}
    current = {}
    hooks = []
    for l in layers:
        def make_hook(layer):
            def hook(_m, args):
                values = args[0][0].detach().cpu().double()
                if current["rel"] is None:
                    protection[layer].append(values)
                else:
                    keys[current["rel"]][layer].append(values[current["pos"]].clone())
            return hook
        hooks.append(model_layers[l].mlp.down_proj.register_forward_pre_hook(make_hook(l)))
    try:
        for rel, items in prompts.items():
            for text, subject in items:
                current.update(rel=rel, pos=_find_subject_last_token_idx(tok, text, subject))
                model(tok(text, return_tensors="pt", add_special_tokens=False).input_ids, use_cache=False)
        for text in corpus:
            current.update(rel=None)
            model(tok(text, return_tensors="pt", add_special_tokens=False).input_ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    del model
    gc.collect()
    return ({rel: {l: torch.stack(v, dim=1) for l, v in by_layer.items()}
             for rel, by_layer in keys.items()},
            {l: torch.cat(v, dim=0) for l, v in protection.items() if v})


def summarize(rows, arms, archived, diagnostics):
    def group(kind, rel=None):
        return [r["id"] for r in rows if r["split"] == kind and
                (rel is None or r.get("relation") == rel)]

    def count(arm, keys):
        return sum(arms[arm][k]["hit"] for k in keys)

    groups = {r: group("unseen", r) for r in RELATIONS}
    assert [len(g) for g in groups.values()] == [12, 12] and len(group("unknown")) == 20
    matrix = {name: {r: count(name, g) for r, g in groups.items()} for name in arms}
    raw_names = dict(base="base", raw_both="plain_both",
                     raw_capital="plain_capital", raw_region="plain_region")
    exact = all(arms[n][k]["tokens"] == archived[a][k]["tokens"]
                for n, a in raw_names.items() for k in arms[n])
    gates = dict(raw_replication=exact, corrected_total=sum(matrix["corrected_both"].values()) >= 20,
                 corrected_capital=matrix["corrected_both"]["capital"] >= 11,
                 corrected_region=matrix["corrected_both"]["region"] >= 9,
                 singleton_capital=matrix["corrected_capital"]["capital"] >= 11,
                 singleton_region=matrix["corrected_region"]["region"] >= 7,
                 cross_leakage=all(d["cross_after"] <= d["cross_before"] * (1 + 1e-8)
                                   for d in diagnostics.values() if d["cross_before"] > 0))
    preservation = {}
    for rel in RELATIONS:
        other = next(r for r in RELATIONS if r != rel)
        gates[f"omit_{other}"] = matrix[f"corrected_{rel}"][other] <= matrix["base"][other]+1
    for arm in ("corrected_both", "corrected_capital", "corrected_region"):
        preservation[arm] = {}
        for kind in ("same_rel", "general"):
            ok = [k for k in group(kind) if arms["base"][k]["hit"]]
            kept = count(arm, ok)
            preservation[arm][kind] = dict(kept=kept, base_correct=len(ok))
            gates[f"{arm}_{kind}"] = bool(ok) and 10*kept >= 9*len(ok)
        gates[f"{arm}_unknown"] = count(arm, group("unknown")) <= count("base", group("unknown"))+1
    verdict = "INVALID_REPLAY" if not exact else ("SUPPORTED_DIAGNOSTIC" if all(gates.values()) else "NOT_SUPPORTED")
    return dict(unseen_by_relation=matrix, preservation=preservation,
                unknown_hits={n: count(n, group("unknown")) for n in arms},
                diagnostics=diagnostics, gates=gates, verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prior = args.prior.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    base = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=[
        "*.safetensors", "config.json", "model.safetensors.index.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json", "generation_config.json",
    ]))
    source = json.loads((prior / "source.json").read_text())
    if source["revision"] != REVISION or source["fingerprint"] != model_id(base):
        raise ValueError("archived source mismatch")
    tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    rows = json.loads((prior / "queries.json").read_text())
    archived = json.loads((prior / "predictions.json").read_text())
    prompts = {}
    corpus = None
    for rel in RELATIONS:
        spec = json.loads((prior / f"plain_{rel}_spec.json").read_text())
        prompts[rel] = [(tmpl.format(subj=f["subj"]), f["subj"])
                        for f in spec["facts"] for tmpl in spec["templates"][rel]["fit"]]
        if corpus is not None and corpus != spec["preservation_corpus"]:
            raise ValueError("different preservation corpora")
        corpus = spec["preservation_corpus"]
    dump(out / "source.json", source)
    dump(out / "fit_prompts.json", prompts)
    arms = {"base": evaluate(base, tok, rows)}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        raw = tmp / "raw"
        link_report = link_knowledge(base, prior / "plain_library.json", raw)
        previous = json.loads((prior / "plain_link.json").read_text())
        for field in ("manifest_sha256", "deltas_sha256", "base_sha256"):
            if link_report[field] != previous[field]:
                raise ValueError(f"archived link mismatch: {field}")
        manifest = json.loads((raw / "knowledge_deltas.json").read_text())
        layers = manifest["layers"]
        factors = load_file(str(raw / manifest["deltas_file"]), device="cpu")
        base_keys, protect = capture(base, tok, layers, prompts, corpus)
        own_keys = {}
        for rel in RELATIONS:
            candidate = tmp / f"raw_{rel}"
            materialize_knowledge(base, raw, candidate, active_batches=[f"{rel}__b0"])
            arms[f"raw_{rel}"] = evaluate(candidate, tok, rows)
            single_keys, _ = capture(candidate, tok, layers, {rel: prompts[rel]})
            own_keys[rel] = {l: torch.cat((base_keys[rel][l],single_keys[rel][l]), dim=1) for l in layers}
            shutil.rmtree(candidate)
        candidate = tmp / "raw_both"
        materialize_knowledge(base, raw, candidate, active_batches=link_report["batches"])
        arms["raw_both"] = evaluate(candidate, tok, rows)
        shutil.rmtree(candidate)
        dump(out / "raw_predictions.json", arms)
        if any(arms[n][k]["tokens"] != archived[a][k]["tokens"]
               for n,a in (("base","base"),("raw_capital","plain_capital"),
                           ("raw_region","plain_region"),("raw_both","plain_both"))
               for k in arms[n]):
            raise RuntimeError("raw replay mismatch; correction not attempted")
        corrected = out / "corrected_bundle"
        corrected.mkdir()
        result, diagnostics, ranks = {}, {}, {}
        for l in layers:
            projector = build_nullspace_projector_from_samples(
                protect[l], variance_keep=.99, max_preserve_frac=.70)
            for rel in RELATIONS:
                other = next(r for r in RELATIONS if r != rel)
                key = f"{rel}__b0.l{l}"
                rr, xx, d = correct_factors(factors[key+".R"], factors[key+".X"],
                                            own_keys[rel][l], own_keys[other][l],
                                            projector, ridge=.01, norm_cap=1.)
                result[key+".R"], result[key+".X"] = rr, xx
                diagnostics[key] = d
                if rel in ranks and ranks[rel] != rr.shape[1]:
                    raise ValueError("inconsistent correction rank")
                ranks[rel] = rr.shape[1]
        dump(out / "diagnostics.json", diagnostics)
        sf = corrected / "knowledge_deltas.safetensors"
        save_file(result, str(sf))
        for b in manifest["batches"]:
            rel = b["batch_id"].split("__")[0]
            b["rank"] = ranks[rel]
        manifest.update(deltas_sha256=sha256_file(sf), deltas_file=sf.name,
                        corrected_from=previous["manifest_sha256"], behavior_certified=False)
        dump(corrected / "knowledge_deltas.json", manifest)
        for name, active in (("both", link_report["batches"]),
                             *((r,[f"{r}__b0"]) for r in RELATIONS)):
            candidate = tmp / f"corrected_{name}"
            state = materialize_knowledge(base, corrected, candidate, active_batches=active)
            dump(out / f"corrected_{name}_state.json", state)
            arms[f"corrected_{name}"] = evaluate(candidate, tok, rows)
            dump(out / "predictions.json", arms)
            shutil.rmtree(candidate)
        summary = summarize(rows, arms, archived, diagnostics)
        dump(out / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
        return 0 if summary["verdict"] == "SUPPORTED_DIAGNOSTIC" else 1


if __name__ == "__main__":
    raise SystemExit(main())
