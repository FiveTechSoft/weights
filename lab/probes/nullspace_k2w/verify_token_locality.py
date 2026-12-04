"""Retrospective R9 diagnostic. Intervention arms are not deployable inference."""
import argparse
import gc
import json
from pathlib import Path
import tempfile

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import _find_subject_last_token_idx, _layers_of
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump

LAYER = 8
RELATIONS = ("capital", "region")
ARMS = ("base", "native", "full_replacement", "native_subject",
        "native_others", "oracle_subject", "oracle_with_native_others")


def hidden(output):
    return output[0] if isinstance(output, tuple) else output


def replace_hidden(output, value):
    return (value,) + output[1:] if isinstance(output, tuple) else value


@torch.inference_mode()
def captured_forward(model, layer, ids):
    captured = []
    def hook(_m, _args, output):
        captured.append(hidden(output).detach().clone())
    handle = layer.register_forward_hook(hook)
    try:
        logits = model(ids, use_cache=False).logits[0, -1].float()
    finally:
        handle.remove()
    if len(captured) != 1 or not torch.isfinite(logits).all():
        raise ValueError("invalid captured forward")
    return logits, captured[0]


@torch.inference_mode()
def run_query(base, native, tok, row, fact, vector):
    b_layer, n_layer = _layers_of(base)[LAYER], _layers_of(native)[LAYER]
    pos = _find_subject_last_token_idx(tok, row["prompt"], fact["subj"])
    initial = tok(row["prompt"], return_tensors="pt", add_special_tokens=False).input_ids
    if not 0 <= pos < initial.shape[1]:
        raise ValueError("invalid subject position")
    _, bh = captured_forward(base, b_layer, initial)
    _, nh = captured_forward(native, n_layer, initial)
    change = nh.double() - bh.double()
    subject_norm = float(change[0, pos].norm())
    others = change.clone()
    others[0, pos] = 0
    off_norm = float(others.norm())
    geometry = dict(subject_norm=subject_norm, others_norm=off_norm,
                    others_to_subject=off_norm/max(subject_norm, 1e-30),
                    token_norms=change[0].norm(dim=-1).tolist(), subject_position=pos)
    results, parity = {}, []
    for arm in ARMS:
        ids = initial.clone()
        gen, margins = [], []
        for i, target in enumerate(row["expected"]):
            if arm in ("base", "native"):
                model = base if arm == "base" else native
                logits = model(ids, use_cache=False).logits[0, -1].float()
            else:
                native_logits, native_h = (None, None)
                if arm != "oracle_subject":
                    native_logits, native_h = captured_forward(native, n_layer, ids)

                def intervention(_m, _args, output):
                    original = hidden(output)
                    if native_h is not None and original.shape != native_h.shape:
                        raise ValueError("native/base activation shape mismatch")
                    if original.shape[-1] != vector.numel():
                        raise ValueError("target vector dimension mismatch")
                    if arm == "full_replacement":
                        new = native_h.clone()
                    elif arm == "native_subject":
                        new = original.clone()
                        new[0, pos] = native_h[0, pos]
                    elif arm == "native_others":
                        new = native_h.clone()
                        new[0, pos] = original[0, pos]
                    elif arm == "oracle_subject":
                        new = original.clone()
                        new[0, pos] = original[0, pos] + vector.to(original.dtype)
                    elif arm == "oracle_with_native_others":
                        new = native_h.clone()
                        new[0, pos] = original[0, pos] + vector.to(original.dtype)
                    else:
                        raise ValueError("unknown intervention")
                    return replace_hidden(output, new)

                handle = b_layer.register_forward_hook(intervention)
                try:
                    logits = base(ids, use_cache=False).logits[0, -1].float()
                finally:
                    handle.remove()
                if arm == "full_replacement":
                    parity.append(dict(step=i, exact=bool(torch.equal(logits, native_logits)),
                                       max_abs_diff=float((logits-native_logits).abs().max())))
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            if gen == row["expected"][:i]:
                rivals = logits.clone()
                rivals[target] = float("-inf")
                margins.append(float(logits[target] - rivals.max()))
            nxt = int(logits.argmax())
            gen.append(nxt)
            ids = torch.cat((ids, torch.tensor([[nxt]], dtype=torch.long)), dim=1)
        results[arm] = dict(tokens=gen, text=tok.decode(gen), hit=gen==row["expected"],
                            correct_prefix_margins=margins)
    return dict(arms=results, geometry=geometry, parity=parity,
                parity_exact=all(p["exact"] for p in parity) and
                results["native"]["tokens"]==results["full_replacement"]["tokens"])


def summarize(records):
    if len(records) != 12:
        raise ValueError("expected twelve test queries per relation")
    counts = {a:sum(r["arms"][a]["hit"] for r in records.values()) for a in ARMS}
    categories = dict(others_removed_rescue=[], subject_oracle_rescue=[],
                      oracle_lost_with_native_others=[], native_others_only_hit=[])
    for key, record in records.items():
        h = {a:r["hit"] for a,r in record["arms"].items()}
        if not h["native"] and h["native_subject"]:
            categories["others_removed_rescue"].append(key)
        if not h["native_subject"] and h["oracle_subject"]:
            categories["subject_oracle_rescue"].append(key)
        if h["oracle_subject"] and not h["oracle_with_native_others"]:
            categories["oracle_lost_with_native_others"].append(key)
        if h["native_others"]:
            categories["native_others_only_hit"].append(key)
    ratios = sorted(r["geometry"]["others_to_subject"] for r in records.values())
    return dict(hits=counts, paired_ids=categories,
                paired_counts={k:len(v) for k,v in categories.items()},
                parity_exact=all(r["parity_exact"] for r in records.values()),
                median_others_to_subject=(ratios[5]+ratios[6])/2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r7", type=Path, required=True)
    parser.add_argument("--r8", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    base_path = Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=[
        "*.safetensors","config.json","model.safetensors.index.json","tokenizer.json",
        "tokenizer_config.json","special_tokens_map.json","merges.txt","vocab.json","generation_config.json"]))
    fingerprint = model_id(base_path)
    for folder in (args.r7, args.r8):
        source = json.loads((folder/"source.json").read_text())
        if source["revision"]!=REVISION or source["fingerprint"]!=fingerprint:
            raise ValueError("source mismatch")
    tok = AutoTokenizer.from_pretrained(str(base_path),local_files_only=True,trust_remote_code=False)
    base = AutoModelForCausalLM.from_pretrained(str(base_path),dtype=torch.bfloat16,
                                               local_files_only=True,trust_remote_code=False).eval()
    reports = {}
    with tempfile.TemporaryDirectory() as td:
        for rel in RELATIONS:
            spec = json.loads((args.r7/f"{rel}_spec.json").read_text())
            facts = {f["id"]:f for f in spec["facts"]}
            rows = [r for r in json.loads((args.r7/f"{rel}_queries.json").read_text())
                    if r["split"]=="unseen"]
            if len(rows)!=12 or len({r["id"] for r in rows})!=12:
                raise ValueError("unexpected test cohort")
            vector_path = args.r7/f"{rel}_logsumexp"/"diagnostic_target_vectors.safetensors"
            with safe_open(str(vector_path),framework="pt",device="cpu") as sf:
                md = sf.metadata()
                if md["source_sha256"]!=fingerprint or md["target_layer"]!=str(LAYER):
                    raise ValueError("target metadata mismatch")
                vectors = {k:sf.get_tensor(k) for k in sf.keys()}
            if set(vectors)!=set(facts) or not all(v.ndim==1 and torch.isfinite(v).all() for v in vectors.values()):
                raise ValueError("invalid target vectors")
            bundle = args.r8/f"{rel}_direct"
            manifest = json.loads((bundle/"knowledge_deltas.json").read_text())
            if manifest["layers"]!=[LAYER]:
                raise ValueError("single-locus bundle required")
            state = materialize_knowledge(base_path,bundle,Path(td)/rel,active_batches=["b0"])
            old = json.loads((args.r8/f"{rel}_states.json").read_text())["direct"]
            if any(state[k]!=old[k] for k in ("candidate_sha256","base_sha256",
                                               "manifest_sha256","deltas_sha256","active_batches")):
                raise ValueError("archived native candidate mismatch")
            native = AutoModelForCausalLM.from_pretrained(str(Path(td)/rel),dtype=torch.bfloat16,
                                                         local_files_only=True,trust_remote_code=False).eval()
            historical = json.loads((args.r8/f"{rel}_predictions.json").read_text())["direct"]
            records = {}
            for row in rows:
                fid = row["fact_id"]
                if row["expected"]!=tok(facts[fid]["ans"],add_special_tokens=False).input_ids:
                    raise ValueError("archived target mismatch")
                records[row["id"]] = run_query(base,native,tok,row,facts[fid],vectors[fid])
                dump(out/f"{rel}_records.json",records)
            reports[rel] = summarize(records)
            reports[rel]["native_historical_hits"] = sum(historical[r["id"]]["hit"] for r in rows)
            reports[rel]["native_historical_token_differences"] = [
                k for k,r in records.items() if r["arms"]["native"]["tokens"]!=historical[k]["tokens"]]
            reports[rel]["target_sha256"] = sha256_file(vector_path)
            reports[rel]["candidate_state"] = state
            del native
            gc.collect()
    parity = all(r["parity_exact"] for r in reports.values())
    rescue = sum(r["paired_counts"]["others_removed_rescue"] for r in reports.values())
    result = dict(relations=reports, verdict="DIAGNOSTIC_COMPLETE" if parity else "INVALID_PARITY",
                  behavior_certified=False, source_sha256=fingerprint,
                  next_hypothesis=("protected_context_write" if rescue>=2 else "key_space_fidelity")
                  if parity else "fix_measurement")
    dump(out/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)
    return 0 if parity else 1


if __name__=="__main__":
    raise SystemExit(main())
