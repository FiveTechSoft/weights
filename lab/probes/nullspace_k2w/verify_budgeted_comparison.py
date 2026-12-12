"""R15: frozen-target, matched-budget native writing comparison."""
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

from engine.knowledge_budgeted_write import budgeted_factors
from engine.knowledge_materialize import materialize_knowledge
from engine.knowledge_weight_budget import _shard
from engine.nullspace_write import build_nullspace_projector_from_samples, write_nullspace_factors
from engine.repair_patch import model_id
from engine.wsplpatch import sha256_file
from lab.probes.nullspace_k2w.audit_addressability import capture, relative_error
from lab.probes.nullspace_k2w.verify_selective_replay import MODEL, REVISION, dump, evaluate
from lab.probes.nullspace_k2w.verify_transport_diagnostic import oracle_evaluate

LAYER = 8
NAME = "model.layers.8.mlp.down_proj.weight"
SEED = 20261202


def factor_norm(r,x):
    r,x = r.double(),x.double()
    return float(((r.T@r)*(x@x.T)).sum().clamp_min(0).sqrt())


def clip(r,x,cap):
    norm = factor_norm(r,x)
    if not norm>0:
        raise ValueError("degenerate update")
    if norm>cap:
        x = (x.double()*(cap/norm)*(1-2e-7)).float().contiguous()
    if factor_norm(r,x)>cap:
        raise ValueError("represented budget exceeded")
    return r,x


def make_bundle(path,fingerprint,r,x,fact_ids):
    if r.shape[1]==0 or not torch.isfinite(r).all() or not torch.isfinite(x).all():
        raise ValueError("invalid candidate factors")
    path.mkdir()
    sf = path/"knowledge_deltas.safetensors"
    save_file({"b0.l8.R":r.contiguous(),"b0.l8.X":x.contiguous()},str(sf))
    dump(path/"knowledge_deltas.json",dict(version="1.0",base_sha256=fingerprint,
        tensor_prefix="model.layers",layers=[LAYER],deltas_file=sf.name,
        deltas_sha256=sha256_file(sf),batches=[dict(batch_id="b0",rank=r.shape[1],fact_ids=fact_ids)],
        behavior_certified=False))


def read_weight(folder):
    with safe_open(str(_shard(folder,NAME)),framework="pt",device="cpu") as sf:
        return sf.get_tensor(NAME).double()


def summarize(rows,arms,metrics,states,reference_matches,cap):
    splits = {s:[q["id"] for q in rows if q["split"]==s]
              for s in ("fit","unseen","unknown","same_rel","general")}
    counts = {a:{s:sum(p[k]["hit"] for k in ks) for s,ks in splits.items() if all(k in p for k in ks)}
              for a,p in arms.items()}
    relations = {a:{rel:sum(p[q["id"]]["hit"] for q in rows
                           if q["split"]=="unseen" and q["relation"]==rel)
                    for rel in ("capital","region")} for a,p in arms.items()}
    b,c = metrics["bounded"],metrics["clipped"]
    reference = (reference_matches and counts["base"]["unseen"]<=2 and
                 counts["archived"]["unseen"]>=10 and counts["oracle"]["unseen"]>=18)
    gates = dict(reference_valid=reference,
                 represented_caps=all(metrics[a]["represented_norm"]<=cap for a in ("clipped","bounded","placebo")),
                 placebo_match=abs(metrics["placebo"]["represented_norm"]-b["represented_norm"])/b["represented_norm"]<=1e-5,
                 postcast_caps=all(states[a]["weight_budget"]["passed"] for a in ("clipped","bounded","placebo")),
                 fit_residual=b["stored_fit_error"]<=c["stored_fit_error"]+1e-6,
                 test_residual=b["stored_test_error"]<c["stored_test_error"],
                 bounded_total=counts["bounded"]["unseen"]>=18,
                 per_relation=min(relations["bounded"].values())>=8,
                 gain=counts["bounded"]["unseen"]>=counts["clipped"]["unseen"]+3,
                 placebo_gain=counts["bounded"]["unseen"]>=counts["placebo"]["unseen"]+10,
                 no_relation_loss=all(relations["bounded"][r]>=relations["clipped"][r] for r in ("capital","region")),
                 unknown=counts["bounded"]["unknown"]<=counts["base"]["unknown"]+1)
    retention = {}
    for split in ("same_rel","general"):
        ok = [k for k in splits[split] if arms["base"][k]["hit"]]
        kept = sum(arms["bounded"][k]["hit"] for k in ok)
        retention[split] = dict(kept=kept,base_correct=len(ok))
        gates[split] = bool(ok) and 10*kept>=9*len(ok)
    verdict = "INVALID_REFERENCE" if not reference else (
        "SUPPORTED_DIAGNOSTIC" if all(gates.values()) else "NOT_SUPPORTED")
    return dict(counts=counts,relations=relations,metrics=metrics,states=states,
                preservation=retention,gates=gates,represented_cap=cap,
                archived_fingerprint_matches=reference_matches,verdict=verdict,
                gained=[k for k in splits["unseen"] if arms["bounded"][k]["hit"] and not arms["clipped"][k]["hit"]],
                lost=[k for k in splits["unseen"] if arms["clipped"][k]["hit"] and not arms["bounded"][k]["hit"]],
                behavior_certified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    prior,out = args.prior.resolve(),args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    base = Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=[
        "*.safetensors","config.json","model.safetensors.index.json","tokenizer.json",
        "tokenizer_config.json","special_tokens_map.json","merges.txt","vocab.json","generation_config.json"]))
    fingerprint = model_id(base)
    source = json.loads((prior/"source.json").read_text())
    if source["revision"]!=REVISION or source["fingerprint"]!=fingerprint:
        raise ValueError("archived source mismatch")
    spec = json.loads((prior/"spec.json").read_text())
    rows = json.loads((prior/"queries.json").read_text())
    facts = {f["id"]:f for f in spec["facts"]}
    fit = [q for q in rows if q["split"]=="fit"]
    test = [q for q in rows if q["split"]=="unseen"]
    expected = [(f["id"],t.format(subj=f["subj"])) for f in spec["facts"]
                for t in spec["templates"][f["rel"]]["fit"]]
    if (len(facts)!=8 or len(fit)!=32 or len(test)!=24 or
        [(q["fact_id"],q["prompt"]) for q in fit]!=expected or
        len({q["id"] for q in rows})!=len(rows) or sum(q["split"]=="unknown" for q in rows)!=20):
        raise ValueError("archived cohort mismatch")
    tok = AutoTokenizer.from_pretrained(str(base),local_files_only=True,trust_remote_code=False)
    for q in fit+test:
        f = facts[q["fact_id"]]
        if f["subj"] not in q["prompt"] or q["expected"]!=tok(f["ans"],add_special_tokens=False).input_ids:
            raise ValueError("archived answer mismatch")
    archived = prior/"robust"
    manifest = archived/"knowledge_deltas.json"
    payload = archived/"knowledge_deltas.safetensors"
    md = json.loads(manifest.read_text())
    old_state = json.loads((archived/"canonical_state.json").read_text())
    if (md["base_sha256"]!=fingerprint or md.get("tensor_prefix","model.layers")!="model.layers" or
        md["layers"]!=[LAYER] or md["deltas_file"]!=payload.name or
        len(md["batches"])!=1 or md["batches"][0]["batch_id"]!="b0" or
        md["batches"][0]["rank"]!=32 or md["batches"][0]["fact_ids"]!=list(facts) or
        sha256_file(payload)!=md["deltas_sha256"] or old_state["deltas_sha256"]!=md["deltas_sha256"] or
        old_state["manifest_sha256"]!=sha256_file(manifest)):
        raise ValueError("archived factors mismatch")
    factors = load_file(str(payload))
    if set(factors)!={"b0.l8.R","b0.l8.X"}:
        raise ValueError("unexpected archived tensor keys")
    old_r,old_x = factors["b0.l8.R"],factors["b0.l8.X"]
    vector_path = archived/"diagnostic_target_vectors.safetensors"
    with safe_open(str(vector_path),framework="pt",device="cpu") as sf:
        meta = sf.metadata()
        if meta["source_sha256"]!=fingerprint or meta["target_layer"]!=str(LAYER):
            raise ValueError("target metadata mismatch")
        vectors = {k:sf.get_tensor(k) for k in sf.keys()}
    if set(vectors)!=set(facts) or not all(v.ndim==1 and torch.isfinite(v).all() for v in vectors.values()):
        raise ValueError("invalid target vectors")
    model = AutoModelForCausalLM.from_pretrained(str(base),dtype=torch.bfloat16,
                                                 local_files_only=True,trust_remote_code=False).eval()
    keys,_,protected,w = capture(model,tok,fit,facts,spec["preservation_corpus"])
    k = keys["subject"]
    y = torch.stack([vectors[q["fact_id"]].double() for q in fit],dim=1)
    p = build_nullspace_projector_from_samples(protected,variance_keep=.99,max_preserve_frac=.70)
    w0 = read_weight(base)
    if not torch.equal(w.double(),w0) or old_r.shape!=(w.shape[0],32) or old_x.shape!=(32,w.shape[1]):
        raise ValueError("archived weight layout mismatch")
    if not torch.isfinite(old_r).all() or not torch.isfinite(old_x).all():
        raise ValueError("nonfinite archived factors")
    archived_norm = factor_norm(old_r,old_x)
    weight_norm = float(w0.norm())
    allowed = min(.5*archived_norm,.05*weight_norm)
    cap = .98*allowed
    if not cap>0:
        raise ValueError("degenerate budget")
    _,rr,xx = write_nullspace_factors(w,k,y,p,lam=.05)
    ridge_norm = factor_norm(rr,xx)
    cr,cx = clip(rr,xx,cap)
    br,bx,solver = budgeted_factors(k,y,p,norm_cap=cap)
    if br.shape[1]==0:
        raise ValueError("degenerate bounded candidate")
    gen = torch.Generator().manual_seed(SEED)
    noise = p.project(torch.randn(bx.shape,dtype=torch.float64,generator=gen).T).T
    target_norm = factor_norm(br,bx)
    initial = factor_norm(br,noise)
    if not initial>0 or not target_norm>0:
        raise ValueError("degenerate placebo")
    px = (noise*(target_norm/initial)*(1-2e-7)).float().contiguous()
    pr,px = clip(br,px,cap)
    new = {"clipped":(cr,cx),"bounded":(br,bx),"placebo":(pr,px)}
    for arm,(r,x) in new.items():
        make_bundle(out/arm,fingerprint,r,x,list(facts))
    dump(out/"budget.json",dict(represented_cap=cap,publication_cap=allowed/weight_norm,
                                archived_norm=archived_norm,weight_norm=weight_norm,
                                unconstrained_ridge_norm=ridge_norm,solver=solver))
    # Held-out keys enter diagnostics only, after all candidate factors exist.
    keys_test,_,_,_ = capture(model,tok,test,facts,spec["preservation_corpus"])
    kt = keys_test["subject"]
    yt = torch.stack([vectors[q["fact_id"]].double() for q in test],dim=1)
    del model
    gc.collect()
    dump(out/"queries.json",rows)
    dump(out/"source.json",dict(model=MODEL,revision=REVISION,fingerprint=fingerprint,
                                target_sha256=sha256_file(vector_path),archive_manifest_sha256=sha256_file(manifest)))
    arms = {"base":evaluate(base,tok,rows),
            "oracle":oracle_evaluate(base,tok,fit+test,spec["facts"],vectors,LAYER)}
    states,metrics = {},{}
    reference_matches = False
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for arm,(r,x) in {"archived":(old_r,old_x),**new}.items():
            print("R15_EVALUATE",arm,flush=True)
            folder = archived if arm=="archived" else out/arm
            candidate = tmp/arm
            try:
                state = materialize_knowledge(base,folder,candidate,active_batches=["b0"],
                    max_relative_weight_delta=None if arm=="archived" else allowed/weight_norm)
            except ValueError as exc:
                dump(out/"summary.json",dict(verdict="INVALID_MATERIALIZATION",arm=arm,
                                             reason=str(exc),behavior_certified=False,states=states))
                raise
            states[arm] = state
            if arm=="archived":
                reference_matches = all(state[key]==old_state[key] for key in
                    ("base_sha256","candidate_sha256","manifest_sha256","deltas_sha256","active_batches"))
                if not reference_matches:
                    raise ValueError("archived candidate fingerprint mismatch")
            actual = read_weight(candidate)-w0
            rd,xd = r.double(),x.double()
            metrics[arm] = dict(represented_norm=factor_norm(r,x),actual_norm=float(actual.norm()),
                actual_relative_norm=float(actual.norm()/weight_norm),
                represented_fit_error=relative_error(rd@(xd@k),y),
                represented_test_error=relative_error(rd@(xd@kt),yt),
                stored_fit_error=relative_error(actual@k,y),
                stored_test_error=relative_error(actual@kt,yt))
            arms[arm] = evaluate(candidate,tok,rows)
            dump(out/"predictions.json",arms)
            dump(out/"metrics.json",metrics)
            dump(out/"states.json",states)
            shutil.rmtree(candidate)
    summary = summarize(rows,arms,metrics,states,reference_matches,cap)
    dump(out/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    return 0 if summary["verdict"]=="SUPPORTED_DIAGNOSTIC" else 1


if __name__=="__main__":
    raise SystemExit(main())
