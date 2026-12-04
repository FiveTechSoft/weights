"""Retrospective R6 diagnostic; fact-ID oracle is not a deployable model."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import compile_knowledge_hf, _find_subject_last_token_idx, _layers_of
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate

RELATIONS = ("capital", "region")


@torch.inference_mode()
def oracle_evaluate(base, tok, rows, facts, vectors, layer, *, permute=False, target_position="subject"):
    if target_position not in ("subject", "prompt_end"):
        raise ValueError("unsupported target position")
    model = AutoModelForCausalLM.from_pretrained(
        str(base), dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False).eval()
    ordered = [f["id"] for f in facts]
    lookup = {f["id"]: f for f in facts}
    mapping = {fid: ordered[(i+1) % len(ordered)] if permute else fid
               for i, fid in enumerate(ordered)}
    results = {}
    try:
        for row in rows:
            fid = row["fact_id"]
            cur = tok(row["prompt"], return_tensors="pt", add_special_tokens=False).input_ids
            pos = (cur.shape[1] - 1 if target_position == "prompt_end" else
                   _find_subject_last_token_idx(tok, row["prompt"], lookup[fid]["subj"]))
            delta = vectors[mapping[fid]]
            if not 0 <= pos < cur.shape[1]:
                raise ValueError("invalid subject token position")

            def inject(_module, _args, output):
                h = (output[0] if isinstance(output, tuple) else output).clone()
                if h.shape[-1] != delta.numel():
                    raise ValueError("residual target shape mismatch")
                h[0, pos] = h[0, pos] + delta.to(h.dtype)
                return (h,) + output[1:] if isinstance(output, tuple) else h

            handle = _layers_of(model)[layer].register_forward_hook(inject)
            try:
                gen = []
                margins = []
                for i, expected in enumerate(row["expected"]):
                    logits = model(cur, use_cache=False).logits[0, -1].float()
                    if not torch.isfinite(logits).all():
                        raise ValueError("nonfinite oracle logits")
                    nxt = int(logits.argmax())
                    # Only meaningful while the preceding greedy prefix is correct.
                    if gen == row["expected"][:i]:
                        rivals = logits.clone()
                        rivals[expected] = float("-inf")
                        margins.append(float(logits[expected] - rivals.max()))
                    gen.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
                results[row["id"]] = dict(tokens=gen, text=tok.decode(gen),
                                           hit=gen == row["expected"], correct_prefix_margins=margins)
            finally:
                handle.remove()
    finally:
        del model
        gc.collect()
    return results


def paired_diagnostic(rows, arms):
    required = ("base", "oracle", "permuted_oracle", "sequential", "canonical")
    ids = {r["id"] for r in rows}
    if set(arms) != set(required) or any(set(arms[a]) != ids for a in required):
        raise ValueError("incomplete diagnostic arms")
    reports = {}
    for split in ("fit", "cal", "test"):
        keys = [r["id"] for r in rows if r["cohort"] == split]
        if len(keys) != (16 if split == "fit" else 12):
            raise ValueError("unexpected fixed cohort size")
        counts = {a: sum(arms[a][k]["hit"] for k in keys) for a in required}
        buckets = dict(base_correct=[], oracle_and_native=[], transport_gap=[],
                       target_or_locus_gap=[], native_only=[])
        for k in keys:
            base, oracle, native = (arms[a][k]["hit"] for a in ("base","oracle","canonical"))
            if base:
                label = "base_correct"
            elif oracle:
                label = "oracle_and_native" if native else "transport_gap"
            else:
                label = "native_only" if native else "target_or_locus_gap"
            buckets[label].append(k)
        reports[split] = dict(total=len(keys), hits=counts, paired_ids=buckets,
                              paired_counts={k:len(v) for k,v in buckets.items()},
                              sequential_vs_canonical_token_differences=[
                                  k for k in keys if arms["sequential"][k]["tokens"] != arms["canonical"][k]["tokens"]])
    return reports


def rows_for_relation(tok, spec, prior, relation):
    facts = {f["id"]: f for f in spec["facts"]}
    rows = []
    for fid, f in facts.items():
        expected = tok(f["ans"], add_special_tokens=False).input_ids
        for i, t in enumerate(spec["templates"][relation]["fit"]):
            rows.append(dict(id=f"{fid}:fit:{i}", fact_id=fid, cohort="fit", split="fit",
                             prompt=t.format(subj=f["subj"]), expected=expected))
    for cohort, filename in (("cal","calibration_queries.json"),("test","test_queries.json")):
        for row in json.loads((prior / filename).read_text(encoding="utf-8")):
            if row["split"] != "unseen" or row.get("relation") != relation:
                continue
            fid = row["id"].split(":")[0]
            if fid not in facts:
                raise ValueError("unknown archived fact")
            f = facts[fid]
            if f["subj"] not in row["prompt"] or row["expected"] != tok(f["ans"], add_special_tokens=False).input_ids:
                raise ValueError("archived query mismatch")
            rows.append(dict(row, fact_id=fid, cohort=cohort))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate diagnostic query")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prior, out = args.prior.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    base = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=[
        "*.safetensors", "config.json", "model.safetensors.index.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "merges.txt", "vocab.json", "generation_config.json",
    ]))
    old_source = json.loads((prior / "source.json").read_text())
    fingerprint = model_id(base)
    if old_source["revision"] != REVISION or old_source["fingerprint"] != fingerprint:
        raise ValueError("archived source mismatch")
    tok = AutoTokenizer.from_pretrained(str(base), local_files_only=True, trust_remote_code=False)
    old = json.loads((prior / "summary.json").read_text())
    dump(out / "source.json", dict(model=MODEL, revision=REVISION, fingerprint=fingerprint,
                                   torch_version=str(torch.__version__)))
    reports = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for rel in RELATIONS:
            spec_path = prior / f"{rel}_spec.json"
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            rows = rows_for_relation(tok, spec, prior, rel)
            dump(out / f"{rel}_queries.json", rows)
            print("R6_COMPILE", rel, flush=True)
            compiled = tmp / f"compiled_{rel}"
            report = compile_knowledge_hf(
                str(base), str(spec_path), str(compiled), layers=[4,5,6,7,8],
                variance_keep=.99,max_preserve_frac=.70,lam=.05,steps=35,lr=.25,kl_weight=.1,
                clamp_ratio=.75,batch_size=4,cumulative_nullspace=True,dtype="bf16",device="cpu",
                seed=20261202,verify_cold_reload=True,include_placebo=True,export_target_vectors=True)
            artifact = out / rel
            artifact.mkdir()
            shutil.copy2(spec_path, artifact / "spec.json")
            for name in ("knowledge_deltas.json","knowledge_deltas.safetensors","diagnostic_target_vectors.safetensors"):
                shutil.copy2(compiled / name, artifact / name)
            dump(artifact / "compile_report.json", report)
            target_path = compiled / "diagnostic_target_vectors.safetensors"
            with safe_open(str(target_path), framework="pt", device="cpu") as source:
                md = source.metadata()
                if md["source_sha256"] != fingerprint or md["target_layer"] != "8":
                    raise ValueError("target vector identity mismatch")
                vectors = {k:source.get_tensor(k) for k in source.keys()}
            if set(vectors) != {f["id"] for f in spec["facts"]} or not all(
                    v.ndim == 1 and torch.isfinite(v).all() for v in vectors.values()):
                raise ValueError("invalid exported residual vectors")
            dump(artifact / "identity.json", dict(target_sha256=sha256_file(target_path),
                                                    spec_sha256=sha256_file(spec_path)))
            arms = {"base":evaluate(base,tok,rows),
                    "oracle":oracle_evaluate(base,tok,rows,spec["facts"],vectors,8),
                    "permuted_oracle":oracle_evaluate(base,tok,rows,spec["facts"],vectors,8,permute=True),
                    "sequential":evaluate(compiled/"model",tok,rows)}
            canonical = tmp / f"canonical_{rel}"
            state = materialize_knowledge(base,compiled,canonical,active_batches=["b0"])
            dump(artifact / "canonical_state.json", state)
            arms["canonical"] = evaluate(canonical,tok,rows)
            dump(artifact / "predictions.json", arms)
            reports[rel] = paired_diagnostic(rows,arms)
            reports[rel]["historical_r5_native_test_hits"] = old["unseen_by_relation"][f"raw_{rel}"][rel]
            dump(out / "summary.json",dict(relations=reports,behavior_certified=False))
            shutil.rmtree(canonical)
            shutil.rmtree(compiled)
    summary = dict(relations=reports,behavior_certified=False,verdict="DIAGNOSTIC_COMPLETE")
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
