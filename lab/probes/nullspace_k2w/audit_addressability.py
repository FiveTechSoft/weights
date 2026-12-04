"""R12: read-only geometry audit of archived R11 targets and weight factors."""
import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.knowledge_feasibility import fit_feasibility
from engine.nullspace_write import (
    _find_subject_last_token_idx, _layers_of, build_nullspace_projector_from_samples,
    write_nullspace_factors,
)
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump

LAYER = 8
LOCI = ("subject", "prompt_end")
RTOL = 1e-10


@torch.inference_mode()
def capture(model, tok, rows, facts, corpus):
    layer = _layers_of(model)[LAYER]
    samples = []
    current = []
    def hook(_module, args):
        current.append(args[0][0].detach().cpu().double().clone())
    handle = layer.mlp.down_proj.register_forward_pre_hook(hook)

    def forward(text):
        current.clear()
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
        model(ids, use_cache=False)
        if len(current) != 1 or current[0].shape[0] != ids.shape[1]:
            raise ValueError("unexpected key capture layout")
        if not torch.isfinite(current[0]).all():
            raise ValueError("nonfinite captured keys")
        return current[0]

    keys = {loc: [] for loc in LOCI}
    positions = {loc: [] for loc in LOCI}
    try:
        for text in corpus:
            samples.append(forward(text))
        for row in rows:
            h = forward(row["prompt"])
            pos = _find_subject_last_token_idx(tok,row["prompt"],facts[row["fact_id"]]["subj"])
            if not 0 <= pos < h.shape[0]:
                raise ValueError("invalid subject position")
            for loc,index in (("subject",pos),("prompt_end",h.shape[0]-1)):
                keys[loc].append(h[index].clone())
                positions[loc].append(index)
    finally:
        handle.remove()
    return ({loc:torch.stack(cols,dim=1) for loc,cols in keys.items()},
            positions,torch.cat(samples,dim=0),layer.mlp.down_proj.weight.detach().cpu())


def relative_error(actual, wanted):
    return float((actual-wanted).norm()/wanted.norm().clamp_min(1e-30))


def audit_keys(fit, test, fit_targets, test_targets, projector, stored_r, stored_x, weight):
    zfit,ztest = projector.project(fit),projector.project(test)
    u,s,_ = torch.linalg.svd(zfit,full_matrices=False)
    rank = int((s > s[0]*RTOL).sum())
    basis = u[:,:rank]
    novelty = (ztest-basis@(basis.T@ztest)).norm(dim=0)/ztest.norm(dim=0).clamp_min(1e-30)
    # Use the same ridge and protection as R11 for a same-host reconstruction.
    _, rr,xx = write_nullspace_factors(weight,fit,fit_targets,projector,lam=.05)
    stored_r,stored_x = stored_r.double(),stored_x.double()
    actual_fit = stored_r@(stored_x@fit)
    actual_test = stored_r@(stored_x@test)
    ridge_fit = rr.double()@(xx.double()@fit)
    ridge_test = rr.double()@(xx.double()@test)
    feasibility = fit_feasibility(fit,fit_targets,projector,rtol=RTOL)
    if feasibility["numerical_rank"] != rank:
        raise ValueError("inconsistent SVD rank")
    def columns(actual,wanted):
        return dict(relative_error=((actual-wanted).norm(dim=0)/wanted.norm(dim=0).clamp_min(1e-30)).tolist(),
                    cosine=torch.nn.functional.cosine_similarity(actual,wanted,dim=0).tolist())
    return dict(feasibility=feasibility,
                stored_fit_error=relative_error(actual_fit,fit_targets),
                stored_test_error=relative_error(actual_test,test_targets),
                ridge_fit_error=relative_error(ridge_fit,fit_targets),
                ridge_test_error=relative_error(ridge_test,test_targets),
                stored_target_factor_error=relative_error(stored_r,fit_targets),
                projected_fit_energy_ratio=float(zfit.norm().square()/fit.norm().square().clamp_min(1e-30)),
                projected_test_energy_ratio=float(ztest.norm().square()/test.norm().square().clamp_min(1e-30)),
                test_novelty=novelty.tolist(),median_test_novelty=float(novelty.median()),
                fit_columns=columns(actual_fit,fit_targets),test_columns=columns(actual_test,test_targets))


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
    spec = json.loads((prior/"spec.json").read_text())
    facts = {f["id"]:f for f in spec["facts"]}
    rows = json.loads((prior/"queries.json").read_text())
    fit = [q for q in rows if q["split"]=="fit"]
    test = [q for q in rows if q["split"]=="unseen"]
    if len(facts)!=8 or len(fit)!=32 or len(test)!=24 or len({q["id"] for q in fit+test})!=56:
        raise ValueError("unexpected R11 fixture")
    # Compiler column order is fact order followed by fitting template order.
    expected_order = [(f["id"],t.format(subj=f["subj"])) for f in spec["facts"]
                      for t in spec["templates"][f["rel"]]["fit"]]
    if [(q["fact_id"],q["prompt"]) for q in fit]!=expected_order:
        raise ValueError("archived fit column order mismatch")
    tok = AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
    for q in fit+test:
        f = facts[q["fact_id"]]
        if f["subj"] not in q["prompt"] or q["expected"]!=tok(f["ans"],add_special_tokens=False).input_ids:
            raise ValueError("archived query mismatch")
    model = AutoModelForCausalLM.from_pretrained(str(base),dtype=torch.bfloat16,
                                                 local_files_only=True,trust_remote_code=False).eval()
    keys,positions,protected,weight = capture(model,tok,fit+test,facts,spec["preservation_corpus"])
    p = build_nullspace_projector_from_samples(protected,variance_keep=.99,max_preserve_frac=.70)
    reports = {}
    for loc in LOCI:
        folder = prior/loc
        manifest_path = folder/"knowledge_deltas.json"
        md = json.loads(manifest_path.read_text())
        state = json.loads((folder/"canonical_state.json").read_text())
        if (md["base_sha256"]!=fingerprint or md["layers"]!=[LAYER] or
            md["deltas_file"]!="knowledge_deltas.safetensors" or len(md["batches"])!=1 or
            md["batches"][0]["batch_id"]!="b0" or md["batches"][0]["rank"]!=32 or
            md["batches"][0]["fact_ids"]!=[f["id"] for f in spec["facts"]]):
            raise ValueError("archived manifest mismatch")
        payload = folder/md["deltas_file"]
        if (sha256_file(payload)!=md["deltas_sha256"] or state["deltas_sha256"]!=md["deltas_sha256"] or
            state["manifest_sha256"]!=sha256_file(manifest_path) or state["base_sha256"]!=fingerprint):
            raise ValueError("archived factor identity mismatch")
        factors = load_file(str(payload),device="cpu")
        if set(factors)!={"b0.l8.R","b0.l8.X"}:
            raise ValueError("unexpected factor keys")
        r,x = factors["b0.l8.R"],factors["b0.l8.X"]
        if (r.shape!=(weight.shape[0],32) or x.shape!=(32,weight.shape[1]) or
            not torch.isfinite(r).all() or not torch.isfinite(x).all()):
            raise ValueError("invalid factor shapes or values")
        vector_path = folder/"diagnostic_target_vectors.safetensors"
        with safe_open(str(vector_path),framework="pt",device="cpu") as sf:
            meta = sf.metadata()
            if (meta["source_sha256"]!=fingerprint or meta["target_layer"]!=str(LAYER) or
                meta["target_position"]!=loc):
                raise ValueError("target metadata mismatch")
            vectors = {k:sf.get_tensor(k) for k in sf.keys()}
        if set(vectors)!=set(facts) or not all(v.shape==(weight.shape[0],) and torch.isfinite(v).all()
                                              for v in vectors.values()):
            raise ValueError("invalid target vectors")
        yf = torch.stack([vectors[q["fact_id"]].double() for q in fit],dim=1)
        yt = torch.stack([vectors[q["fact_id"]].double() for q in test],dim=1)
        report = audit_keys(keys[loc][:,:32],keys[loc][:,32:],yf,yt,p,r,x,weight)
        for group in report["feasibility"]["conflicting_duplicate_groups"]:
            group["query_ids"] = [fit[i]["id"] for i in group["columns"]]
        report["fit_query_ids"] = [q["id"] for q in fit]
        report["test_query_ids"] = [q["id"] for q in test]
        report["positions"] = positions[loc]
        report["target_sha256"] = sha256_file(vector_path)
        report["factor_sha256"] = md["deltas_sha256"]
        reports[loc] = report
    result = dict(loci=reports,protected_dimension=p.U_preserve.shape[1],
                  source_sha256=fingerprint,archived_prefix_audit=json.loads((prior/"prefix_audit.json").read_text()),
                  verdict="DIAGNOSTIC_COMPLETE",behavior_certified=False)
    dump(out/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
