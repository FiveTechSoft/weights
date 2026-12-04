"""R8 retrospective diagnostic: fixed targets, alternative native transport."""
import argparse
import gc
import json
from pathlib import Path
import tempfile

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.knowledge_materialize import materialize_knowledge
from engine.nullspace_write import (
    _find_subject_last_token_idx, _layers_of, build_nullspace_projector_from_samples,
    write_nullspace_factors,
)
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate
from lab.probes.nullspace_k2w.verify_transport_diagnostic import oracle_evaluate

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


def dense_norm(r,x):
    r,x = r.double(),x.double()
    return float(((r.T@r)*(x@x.T)).sum().clamp_min(0).sqrt())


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


def summarize(reports):
    def total(arm):
        return sum(r["counts"][arm]["unseen"] for r in reports.values())
    reference = all(r["archived_fingerprint_matches"] for r in reports.values()) and (
        total("oracle")>=22 and total("distributed")>=16)
    gates = dict(reference_valid=reference,direct_total=total("direct")>=20,
                 per_relation=all(r["counts"]["direct"]["unseen"]>=10 for r in reports.values()),
                 gain=total("direct")>=total("distributed")+2,
                 no_relation_loss=all(r["counts"]["direct"]["unseen"]>=r["counts"]["distributed"]["unseen"]
                                      for r in reports.values()),
                 placebo_margin=total("direct")>=total("placebo")+10)
    for rel,r in reports.items():
        gates[f"{rel}_placebo_norm"] = r["placebo_norm"]["relative_error"]<=1e-5
        for split,p in r["preservation"].items():
            gates[f"{rel}_{split}"] = bool(p["base_correct"]) and 10*p["kept"]>=9*p["base_correct"]
        gates[f"{rel}_unknown"] = r["counts"]["direct"]["unknown"]<=r["counts"]["base"]["unknown"]+1
    verdict = "INVALID_REFERENCE" if not reference else (
        "SUPPORTED_DIAGNOSTIC" if all(gates.values()) else "NOT_SUPPORTED")
    return dict(relations=reports,gates=gates,verdict=verdict,behavior_certified=False)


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
    source = json.loads((prior/"source.json").read_text())
    fingerprint = model_id(base)
    if source["revision"]!=REVISION or source["fingerprint"]!=fingerprint:
        raise ValueError("archived source mismatch")
    tok = AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,fingerprint=fingerprint,
                                  torch=str(torch.__version__)))
    reports = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for i,rel in enumerate(RELATIONS):
            print("R8_RELATION",rel,flush=True)
            spec = json.loads((prior/f"{rel}_spec.json").read_text())
            rows = json.loads((prior/f"{rel}_queries.json").read_text())
            fit = [r for r in rows if r["split"]=="fit"]
            test = [r for r in rows if r["split"]=="unseen"]
            facts = {f["id"]:f for f in spec["facts"]}
            assert len(fit)==16 and len(test)==12
            assert not {r["prompt"] for r in fit}.intersection(r["prompt"] for r in test)
            archived = prior/f"{rel}_logsumexp"
            old_state = json.loads((archived/"canonical_state.json").read_text())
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
            _,r,x = write_nullspace_factors(w,kfit,target_fit,p,lam=.05)
            direct, placebo = out/f"{rel}_direct",out/f"{rel}_placebo"
            write_bundle(direct,fingerprint,r,x,list(facts))
            random_x,norm_report = matched_random(r,x,p,20261202+i)
            write_bundle(placebo,fingerprint,r,random_x,list(facts))
            # Test activations are captured only after both candidate bundles exist.
            ktest,htest,_,_ = capture(base,tok,test,facts)
            target_test = torch.stack([vectors[q["fact_id"]].double() for q in test],dim=1)
            # Match the actual BF16 oracle intervention rather than idealized FP64 addition.
            want_fit = (hfit.to(torch.bfloat16)+target_fit.to(torch.bfloat16)).double()-hfit
            want_test = (htest.to(torch.bfloat16)+target_test.to(torch.bfloat16)).double()-htest
            metrics = {"direct_linear_fit":residual_metrics(r.double()@(x.double()@kfit),target_fit),
                       "direct_linear_test":residual_metrics(r.double()@(x.double()@ktest),target_test)}
            arms = {"base":evaluate(base,tok,rows),
                    "oracle":oracle_evaluate(base,tok,fit+test,spec["facts"],vectors,LAYER)}
            fingerprints = {}
            archived_matches = False
            for arm,bundle_path in (("distributed",archived),("direct",direct),("placebo",placebo)):
                candidate = tmp/f"{rel}_{arm}"
                state = materialize_knowledge(base,bundle_path,candidate,active_batches=["b0"])
                fingerprints[arm] = state
                if arm=="distributed":
                    archived_matches = all(state[k]==old_state[k] for k in (
                        "candidate_sha256","base_sha256","manifest_sha256","deltas_sha256","active_batches"))
                arms[arm] = evaluate(candidate,tok,rows)
                if arm!="placebo":
                    _,hf,_,_ = capture(candidate,tok,fit,facts)
                    _,ht,_,_ = capture(candidate,tok,test,facts)
                    metrics[f"{arm}_actual_fit"] = residual_metrics(hf-hfit,want_fit)
                    metrics[f"{arm}_actual_test"] = residual_metrics(ht-htest,want_test)
                import shutil
                shutil.rmtree(candidate)
            dump(out/f"{rel}_predictions.json",arms)
            dump(out/f"{rel}_states.json",fingerprints)
            dump(out/f"{rel}_query_order.json",dict(fit=[q["id"] for q in fit],test=[q["id"] for q in test]))
            old_factors = load_file(str(archived/"knowledge_deltas.safetensors"))
            layer_norms = {str(l):dense_norm(old_factors[f"b0.l{l}.R"],old_factors[f"b0.l{l}.X"])
                           for l in (4,5,6,7,8)}
            groups = {split:[q["id"] for q in rows if q["split"]==split]
                      for split in ("fit","unseen","unknown","same_rel","general")}
            counts = {a:{s:sum(pred[k]["hit"] for k in ids) for s,ids in groups.items()
                         if all(k in pred for k in ids)} for a,pred in arms.items()}
            preservation = {}
            for split in ("same_rel","general"):
                ok = [k for k in groups[split] if arms["base"][k]["hit"]]
                preservation[split] = dict(kept=sum(arms["direct"][k]["hit"] for k in ok),base_correct=len(ok))
            reports[rel] = dict(counts=counts,preservation=preservation,
                archived_fingerprint_matches=archived_matches,metrics=metrics,placebo_norm=norm_report,
                direct_norm=dense_norm(r,x),distributed_layer_norms=layer_norms,
                oracle_gaps={a:[k for k in groups["unseen"] if arms["oracle"][k]["hit"] and not arms[a][k]["hit"]]
                             for a in ("direct","distributed")},
                target_sha256=sha256_file(archived/"diagnostic_target_vectors.safetensors"))
            dump(out/"summary.json",dict(relations=reports,behavior_certified=False))
    result = summarize(reports)
    dump(out/"summary.json",result)
    print(json.dumps(result,indent=2),flush=True)
    return 0 if result["verdict"]=="SUPPORTED_DIAGNOSTIC" else 1


if __name__=="__main__":
    raise SystemExit(main())
