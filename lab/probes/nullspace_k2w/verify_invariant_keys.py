"""R10: retrospective test of context-invariant fact addressing."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import tempfile

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import (
    _find_subject_last_token_idx, _layers_of, build_nullspace_projector_from_samples,
)
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate
from lab.probes.nullspace_k2w.invariant_keys import invariant_factors, dense_norm

LAYER = 8
RELATIONS = ("capital", "region")


@torch.inference_mode()
def capture(path, tok, rows, facts, corpus=()):
    """Collect subject key and block output; protection is all base corpus tokens."""
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False).eval()
    layer = _layers_of(model)[LAYER]
    keys, hidden, protected = [], [], []
    current = {"position": None}
    def pre(_m, args):
        value = args[0][0].detach().cpu().double()
        if current["position"] is None:
            protected.append(value.clone())
        else:
            keys.append(value[current["position"]].clone())
    def post(_m, _args, output):
        if current["position"] is not None:
            h = output[0] if isinstance(output, tuple) else output
            hidden.append(h[0, current["position"]].detach().cpu().double().clone())
    handles = [layer.mlp.down_proj.register_forward_pre_hook(pre),
               layer.register_forward_hook(post)]
    try:
        for row in rows:
            text = row["prompt"]
            current["position"] = _find_subject_last_token_idx(tok,text,facts[row["fact_id"]]["subj"])
            model(tok(text,return_tensors="pt",add_special_tokens=False).input_ids,use_cache=False)
        current["position"] = None
        for text in corpus:
            model(tok(text,return_tensors="pt",add_special_tokens=False).input_ids,use_cache=False)
        weight = layer.mlp.down_proj.weight.detach().cpu().clone()
    finally:
        for h in handles:
            h.remove()
        del model
        gc.collect()
    return torch.stack(keys,dim=1), torch.stack(hidden,dim=1), protected, weight


def write_bundle(path, source_sha, r, x, fact_ids):
    path.mkdir()
    sf = path/"knowledge_deltas.safetensors"
    save_file({"b0.l8.R":r.contiguous(),"b0.l8.X":x.contiguous()},str(sf))
    dump(path/"knowledge_deltas.json",dict(version="1.0",base_sha256=source_sha,
        tensor_prefix="model.layers",layers=[LAYER],deltas_file=sf.name,
        deltas_sha256=sha256_file(sf),batches=[dict(batch_id="b0",rank=r.shape[1],fact_ids=fact_ids)],
        behavior_certified=False))


def matched_random(r,x,projector,seed):
    g = torch.Generator().manual_seed(seed)
    noise = projector.project(torch.randn(x.shape,dtype=torch.float64,generator=g).T).T
    target, initial = dense_norm(r,x), dense_norm(r,noise)
    if not target>0 or not initial>0:
        raise ValueError("degenerate placebo")
    random_x = (noise*(target/initial)).float()
    actual = dense_norm(r,random_x)
    return random_x,dict(target=target,actual=actual,relative_error=abs(actual-target)/target)


def residual_metrics(actual, desired):
    errors = (actual-desired).norm(dim=0)/desired.norm(dim=0).clamp_min(1e-30)
    cos = torch.nn.functional.cosine_similarity(actual,desired,dim=0)
    return dict(relative_frobenius=float((actual-desired).norm()/desired.norm().clamp_min(1e-30)),
                relative_by_query=errors.tolist(),cosine_by_query=cos.tolist())


def context_dispersion(actual, rows):
    """Absolute Frobenius dispersion of achieved shifts around each fact mean."""
    residuals = []
    for fid in sorted({q["fact_id"] for q in rows}):
        cols = actual[:, [i for i,q in enumerate(rows) if q["fact_id"]==fid]]
        residuals.append(cols-cols.mean(dim=1,keepdim=True))
    return float(torch.cat(residuals,dim=1).norm())


def summarize(reports):
    def total(arm):
        return sum(r["counts"][arm]["unseen"] for r in reports.values())
    reference = all(r["archived_fingerprint_matches"] for r in reports.values()) and (
        total("direct")>=16 and total("base")<=2)
    gates = dict(reference_valid=reference,invariant_total=total("invariant")>=20,
                 per_relation=all(r["counts"]["invariant"]["unseen"]>=10 for r in reports.values()),
                 gain=total("invariant")>=total("direct")+2,
                 no_relation_loss=all(r["counts"]["invariant"]["unseen"]>=r["counts"]["direct"]["unseen"]
                                      for r in reports.values()),
                 placebo_margin=total("invariant")>=total("placebo")+10)
    for rel,r in reports.items():
        g = r["geometry"]
        gates[f"{rel}_rank"] = g["stored_rank_width"]==4 and r["factor_elements"]<r["direct_factor_elements"]
        gates[f"{rel}_norm"] = g["stored_norm"]<=g["norm_cap"]*(1+1e-6)
        gates[f"{rel}_placebo_norm"] = r["placebo_norm"]["relative_error"]<=1e-5
        gates[f"{rel}_residual"] = (r["metrics"]["invariant_actual_test"]["relative_frobenius"]
                                   <r["metrics"]["direct_actual_test"]["relative_frobenius"])
        for split,p in r["preservation"].items():
            gates[f"{rel}_{split}"] = bool(p["base_correct"]) and 10*p["kept"]>=9*p["base_correct"]
        gates[f"{rel}_unknown"] = r["counts"]["invariant"]["unknown"]<=r["counts"]["base"]["unknown"]+1
    verdict = "INVALID_REFERENCE" if not reference else (
        "SUPPORTED_DIAGNOSTIC" if all(gates.values()) else "NOT_SUPPORTED")
    return dict(relations=reports,gates=gates,verdict=verdict,behavior_certified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r7",type=Path,required=True)
    parser.add_argument("--r8",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    prior,out = args.r7.resolve(),args.out.resolve()
    r8 = args.r8.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261202)
    base = Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=[
        "*.safetensors","config.json","model.safetensors.index.json","tokenizer.json",
        "tokenizer_config.json","special_tokens_map.json","merges.txt","vocab.json","generation_config.json"]))
    fingerprint = model_id(base)
    for folder in (prior,r8):
        source = json.loads((folder/"source.json").read_text())
        if source["revision"]!=REVISION or source["fingerprint"]!=fingerprint:
            raise ValueError("archived source mismatch")
    tok = AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,fingerprint=fingerprint,
                                  torch=str(torch.__version__)))
    reports = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for i,rel in enumerate(RELATIONS):
            print("R10_RELATION",rel,flush=True)
            spec = json.loads((prior/f"{rel}_spec.json").read_text())
            rows = json.loads((prior/f"{rel}_queries.json").read_text())
            fit = [r for r in rows if r["split"]=="fit"]
            test = [r for r in rows if r["split"]=="unseen"]
            facts = {f["id"]:f for f in spec["facts"]}
            assert len(fit)==16 and len(test)==12
            assert not {r["prompt"] for r in fit}.intersection(r["prompt"] for r in test)
            archived = prior/f"{rel}_logsumexp"
            baseline = r8/f"{rel}_direct"
            old_state = json.loads((r8/f"{rel}_states.json").read_text())["direct"]
            old_factors = load_file(str(baseline/"knowledge_deltas.safetensors"))
            old_r,old_x = old_factors["b0.l8.R"],old_factors["b0.l8.X"]
            cap = dense_norm(old_r,old_x)
            with safe_open(str(archived/"diagnostic_target_vectors.safetensors"),framework="pt",device="cpu") as sf:
                md = sf.metadata()
                if md["source_sha256"]!=fingerprint or md["target_layer"]!=str(LAYER):
                    raise ValueError("target metadata mismatch")
                vectors = {k:sf.get_tensor(k) for k in sf.keys()}
            if set(vectors)!=set(facts) or not all(v.ndim==1 and torch.isfinite(v).all() for v in vectors.values()):
                raise ValueError("invalid target vectors")
            # Only fitting keys and original preservation corpus enter the solve.
            kfit,hfit,protected,w = capture(base,tok,fit,facts,spec["preservation_corpus"])
            p = build_nullspace_projector_from_samples(torch.cat(protected,dim=0),
                                                        variance_keep=.99,max_preserve_frac=.70)
            target_fit = torch.stack([vectors[r["fact_id"]].double() for r in fit],dim=1)
            r,x,joint,geometry = invariant_factors(w,kfit,[q["fact_id"] for q in fit],vectors,p,
                                                   norm_cap=cap,lam=.05)
            invariant, placebo = out/f"{rel}_invariant",out/f"{rel}_placebo"
            write_bundle(invariant,fingerprint,r,x,sorted(facts))
            random_x,norm_report = matched_random(r,x,joint,20261202+i)
            write_bundle(placebo,fingerprint,r,random_x,sorted(facts))
            # Test activations are captured only after both candidate bundles exist.
            ktest,htest,_,_ = capture(base,tok,test,facts)
            target_test = torch.stack([vectors[q["fact_id"]].double() for q in test],dim=1)
            # Match the actual BF16 oracle intervention rather than idealized FP64 addition.
            want_fit = (hfit.to(torch.bfloat16)+target_fit.to(torch.bfloat16)).double()-hfit
            want_test = (htest.to(torch.bfloat16)+target_test.to(torch.bfloat16)).double()-htest
            metrics = {}
            for name,rr,xx in (("direct",old_r,old_x),("invariant",r,x)):
                metrics[f"{name}_linear_fit"] = residual_metrics(rr.double()@(xx.double()@kfit),target_fit)
                metrics[f"{name}_linear_test"] = residual_metrics(rr.double()@(xx.double()@ktest),target_test)
            arms = {"base":evaluate(base,tok,rows)}
            fingerprints = {}
            archived_matches = False
            for arm,bundle_path in (("direct",baseline),("invariant",invariant),("placebo",placebo)):
                candidate = tmp/f"{rel}_{arm}"
                state = materialize_knowledge(base,bundle_path,candidate,active_batches=["b0"])
                fingerprints[arm] = state
                if arm=="direct":
                    archived_matches = all(state[k]==old_state[k] for k in (
                        "candidate_sha256","base_sha256","manifest_sha256","deltas_sha256","active_batches"))
                arms[arm] = evaluate(candidate,tok,rows)
                if arm!="placebo":
                    _,hf,_,_ = capture(candidate,tok,fit,facts)
                    _,ht,_,_ = capture(candidate,tok,test,facts)
                    metrics[f"{arm}_actual_fit"] = residual_metrics(hf-hfit,want_fit)
                    metrics[f"{arm}_actual_test"] = residual_metrics(ht-htest,want_test)
                    metrics[f"{arm}_actual_fit"]["within_fact_dispersion"] = context_dispersion(hf-hfit,fit)
                    metrics[f"{arm}_actual_test"]["within_fact_dispersion"] = context_dispersion(ht-htest,test)
                shutil.rmtree(candidate)
            dump(out/f"{rel}_predictions.json",arms)
            dump(out/f"{rel}_states.json",fingerprints)
            dump(out/f"{rel}_query_order.json",dict(fit=[q["id"] for q in fit],test=[q["id"] for q in test]))
            groups = {split:[q["id"] for q in rows if q["split"]==split]
                      for split in ("fit","unseen","unknown","same_rel","general")}
            counts = {a:{s:sum(pred[k]["hit"] for k in ids) for s,ids in groups.items()
                         if all(k in pred for k in ids)} for a,pred in arms.items()}
            preservation = {}
            for split in ("same_rel","general"):
                ok = [k for k in groups[split] if arms["base"][k]["hit"]]
                preservation[split] = dict(kept=sum(arms["invariant"][k]["hit"] for k in ok),base_correct=len(ok))
            reports[rel] = dict(counts=counts,preservation=preservation,
                archived_fingerprint_matches=archived_matches,metrics=metrics,placebo_norm=norm_report,
                geometry=geometry,factor_elements=r.numel()+x.numel(),
                direct_factor_elements=old_r.numel()+old_x.numel(),
                gained=[k for k in groups["unseen"] if not arms["direct"][k]["hit"] and arms["invariant"][k]["hit"]],
                lost=[k for k in groups["unseen"] if arms["direct"][k]["hit"] and not arms["invariant"][k]["hit"]],
                target_sha256=sha256_file(archived/"diagnostic_target_vectors.safetensors"))
            dump(out/"summary.json",dict(relations=reports,behavior_certified=False))
    result = summarize(reports)
    dump(out/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)
    return 0 if result["verdict"]=="SUPPORTED_DIAGNOSTIC" else 1


if __name__=="__main__":
    raise SystemExit(main())
