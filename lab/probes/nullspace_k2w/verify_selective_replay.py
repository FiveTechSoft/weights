"""K2W-R1: cold native selective replay; see SELECTIVE_REPLAY_PLAN.md."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import compile_knowledge_hf
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.run_experiment import (
    FACTS, TEMPLATES, C0_CORPUS, SAME_REL_PRESERVE, GENERAL_PRESERVE, UNKNOWN_ENTITIES,
)

MODEL = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def queries(tok):
    def ids(text):
        return tok(text, add_special_tokens=False).input_ids

    rows = []
    targets = [ids(f["ans"]) for f in FACTS]
    assert all(targets)
    for i, f in enumerate(FACTS):
        for split in ("fit", "unseen"):
            for j, template in enumerate(TEMPLATES[f["rel"]][split]):
                rows.append(dict(id=f'{f["id"]}:{split}:{j}', split=split, batch=i//5,
                                 prompt=template.format(subj=f["subj"]), expected=targets[i]))
    for kind, pairs in (("same_rel", SAME_REL_PRESERVE), ("general", GENERAL_PRESERVE)):
        for i, (prompt, answer) in enumerate(pairs):
            rows.append(dict(id=f"{kind}:{i}", split=kind, prompt=prompt, expected=ids(answer)))
    for i, item in enumerate(UNKNOWN_ENTITIES):
        templates = TEMPLATES[item["rel"]]
        for j, template in enumerate(templates["fit"][:1] + templates["unseen"][:1]):
            rows.append(dict(id=f"unknown:{i}:{j}", split="unknown", prompt=template.format(subj=item["subj"]),
                             forbidden=targets))
    return rows


@torch.inference_mode()
def evaluate(path, tok, rows):
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False).eval()
    results = {}
    for row in rows:
        forbidden = row.get("forbidden")
        n = max(map(len, forbidden)) if forbidden is not None else len(row["expected"])
        cur = tok(row["prompt"], return_tensors="pt", add_special_tokens=False).input_ids
        gen = []
        for _ in range(n):
            nxt = int(model(cur, use_cache=False).logits[0, -1].float().argmax())
            gen.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
        hit = any(gen[:len(x)] == x for x in forbidden) if forbidden is not None else gen == row["expected"]
        results[row["id"]] = dict(tokens=gen, text=tok.decode(gen), hit=bool(hit))
    del model
    gc.collect()
    return results


def summarize(rows, arms, compile_report, states, base, empty):
    def subset(split, batch=None):
        return [r["id"] for r in rows if r["split"] == split and (batch is None or r.get("batch") == batch)]

    def count(arm, keys):
        return sum(arms[arm][k]["hit"] for k in keys)

    u = [subset("unseen", i) for i in range(2)]
    assert list(map(len, u)) == [10, 10]
    unseen = u[0] + u[1]
    unknown = subset("unknown")
    assert len(unknown) == 20
    counts = {arm: {kind: {"hits": count(arm, subset(kind)), "total": len(subset(kind))}
                    for kind in ("fit", "unseen", "same_rel", "general", "unknown")}
              for arm in arms}
    by_batch = {arm: [count(arm, k) for k in u] for arm in arms}
    gates = {
        "base_novel": count("base", unseen) <= 2,
        "both_unseen": count("both", unseen) >= 16 and min(by_batch["both"]) >= 8,
        "both_vs_sequential": count("both", unseen) >= compile_report["compiled"]["unseen_hits"] - 2,
        "both_vs_compiler_placebo": count("both", unseen) >= compile_report["placebo"]["unseen_hits"] + 10,
        "empty_fingerprint": states["empty"]["candidate_sha256"] == model_id(base),
        "empty_file_bytes": all((empty / p.name).is_file() and sha256_file(p) == sha256_file(empty / p.name)
                                for p in base.glob("*.safetensors")),
        "empty_predictions": all(arms["base"][k]["tokens"] == arms["empty"][k]["tokens"] for k in arms["base"]),
    }
    for i, arm in enumerate(("b0", "b1")):
        gates[f"{arm}_retain"] = by_batch[arm][i] >= max(8, by_batch["both"][i] - 1)
        gates[f"{arm}_omit"] = by_batch[arm][1-i] <= by_batch["base"][1-i] + 1
    preservation = {}
    for arm in ("both", "b0", "b1"):
        preservation[arm] = {}
        for kind in ("same_rel", "general"):
            keys = [k for k in subset(kind) if arms["base"][k]["hit"]]
            kept = count(arm, keys)
            preservation[arm][kind] = dict(kept=kept, base_correct=len(keys))
            gates[f"{arm}_{kind}"] = bool(keys) and 10 * kept >= 9 * len(keys)
        gates[f"{arm}_unknown"] = count(arm, unknown) <= count("base", unknown) + 1
    return dict(counts=counts, unseen_by_batch=by_batch, preservation=preservation,
                sequential_unseen=compile_report["compiled"]["unseen_hits"],
                compiler_placebo_unseen=compile_report["placebo"]["unseen_hits"],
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
    spec = dict(facts=FACTS, templates=TEMPLATES, preservation_corpus=C0_CORPUS,
                same_rel_preserve=SAME_REL_PRESERVE, general_preserve=GENERAL_PRESERVE,
                unknown_entities=UNKNOWN_ENTITIES)
    dump(out / "spec.json", spec)
    rows = queries(tok)
    dump(out / "queries.json", rows)
    dump(out / "source.json", dict(model=MODEL, revision=REVISION, fingerprint=model_id(base),
                                   torch_version=str(torch.__version__)))
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        compiled = tmp / "compiled"
        report = compile_knowledge_hf(
            str(base), str(out / "spec.json"), str(compiled), layers=[4,5,6,7,8],
            variance_keep=.99, max_preserve_frac=.70, lam=.05, steps=35, lr=.25,
            kl_weight=.1, clamp_ratio=.75, batch_size=5, cumulative_nullspace=True,
            dtype="bf16", device="cpu", seed=20261202, verify_cold_reload=True, include_placebo=True,
        )
        dump(out / "compile_report.json", report)
        for name in ("knowledge_deltas.json", "knowledge_deltas.safetensors"):
            shutil.copy2(compiled / name, out / name)
        shutil.rmtree(compiled / "model")
        arms = {"base": evaluate(base, tok, rows)}
        states = {}
        for name, active in (("both", ["b0","b1"]), ("b0", ["b0"]), ("b1", ["b1"]), ("empty", [])):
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
