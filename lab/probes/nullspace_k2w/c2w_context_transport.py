"""Causal transport diagnostic: finite-difference inverse, no model writes or backward."""
import argparse
from pathlib import Path

import torch

from engine.repair_patch import model_id
from lab.probes.nullspace_k2w import c2w_native_context as c

RANK = 24
WORLDS = ("A", "B", "neutral")


@torch.no_grad()
def capture(model, ids, pos, delta=None):
    seen = []
    def hook(_module, _args, out):
        h = out[0] if isinstance(out, tuple) else out
        seen.append(h[0, pos].detach().double().clone())
        if delta is not None:
            v = h.clone()
            v[0, pos] += delta.to(h.dtype)
            return (v, *out[1:]) if isinstance(out, tuple) else v
    handle = model.model.layers[c.LAYERS[-1]].register_forward_hook(hook)
    try:
        x = torch.tensor([ids], dtype=torch.long)
        out = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False,
                    output_hidden_states=True, return_dict=True)
        hidden = out.hidden_states[-1][0, -1].double().clone()
        logits = out.logits[0, -1].float().clone()
    finally:
        handle.remove()
    if len(seen) != 1 or not all(torch.isfinite(v).all() for v in (seen[0], hidden, logits)):
        raise ValueError("invalid capture")
    return seen[0], hidden, logits


def unit(x):
    norm = x.norm()
    if not torch.isfinite(norm) or norm <= 1e-12:
        raise ValueError("degenerate context direction")
    return x / norm


def inverse(jacobians, desired, basis, cap):
    j = torch.cat(jacobians, dim=0)
    y = torch.cat(desired)
    gram = j.T @ j
    lam = .01 * gram.diagonal().mean()
    if lam <= 0 or y.norm() <= 1e-12:
        raise ValueError("degenerate inverse")
    coef = torch.linalg.solve(gram + lam*torch.eye(len(gram), dtype=gram.dtype), j.T@y)
    delta = basis.T @ coef
    before = float(delta.norm())
    if before > cap:
        coef *= cap / before
        delta = basis.T @ coef
    if not torch.isfinite(delta).all() or delta.norm() <= 1e-12:
        raise ValueError("invalid transported vector")
    return delta, dict(ridge_lambda=float(lam), unconstrained_norm=before,
                       norm=float(delta.norm()), cap=cap,
                       predicted_relative_residual=float((j@coef-y).norm()/y.norm()),
                       jacobian_rank=int(torch.linalg.matrix_rank(j)))


def self_test():
    j = torch.eye(3, dtype=torch.float64)
    y = torch.tensor([1., 2., 3.], dtype=torch.float64)
    x, s = inverse([j], [y], j, 100.)
    torch.testing.assert_close(x, y/1.01)
    assert s["predicted_relative_residual"] < .01
    x, s = inverse([j], [y], j, 1.)
    assert abs(float(x.norm())-1.) < 1e-12 and s["unconstrained_norm"] > 1
    print("C2W_TRANSPORT_SELF_TEST PASS")


@torch.no_grad()
def run(output):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(c.SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol="c2w-context-transport-v1", status="INCONCLUSIVE", rank=RANK,
                  gradient_steps=0, finite_difference_derivatives=True, weights_written=False,
                  heldout_scored=False, source_sha256=c.MODEL_SHA, revision=c.REVISION)
    def save(phase):
        report["phase"] = phase
        c.write(output/"report.json", report)
        print("C2W_TRANSPORT_PHASE", phase, flush=True)
    try:
        save("source")
        root = Path(snapshot_download(c.MODEL, revision=c.REVISION,
                    allow_patterns=["*.safetensors","*.json","*.txt"]))
        if model_id(root) != c.MODEL_SHA:
            raise ValueError("source fingerprint")
        tok = AutoTokenizer.from_pretrained(str(root), local_files_only=True,
                  use_fast=True, trust_remote_code=False)
        rows, peers = c.fixture(tok)
        rows = [r for r in rows if r["family"] in ("fit", "unseen")]
        fit = [r for r in rows if r["family"] == "fit"]
        if len(fit) != 40 or len(rows) != 60:
            raise ValueError("cohort size")
        c.write(output/"manifest.json", rows)
        model = AutoModelForCausalLM.from_pretrained(str(root), local_files_only=True,
                  trust_remote_code=False, dtype=torch.float32, attn_implementation="eager").eval()
        if model.config.model_type != "qwen2" or model.config.num_hidden_layers != 24:
            raise ValueError("recipient configuration")
        model.requires_grad_(False)
        state = c.digest(model)
        original = {}
        early = {w:{} for w in WORLDS}
        late = {w:{} for w in WORLDS}
        scores = {w:{"teacher":{}, "base":{}} for w in ("A","B")}
        save("fit_capture")
        for r in fit:
            rid = r["id"]
            e,h,z = capture(model,r["ids"],r["pos"])
            original[rid] = (e,h)
            for w in WORLDS:
                t = r["teachers"][w]
                et,ht,zt = capture(model,t["ids"],t["pos"])
                early[w][rid],late[w][rid] = et-e,ht-h
                if w != "neutral":
                    scores[w]["base"][rid] = c.score(z,r["labels"][w])
                    scores[w]["teacher"][rid] = c.score(zt,r["labels"][w])
        entities = sorted({r["fact"] for r in fit})
        means = []
        for source in (late,early):
            for w in WORLDS:
                for fid in entities:
                    means.append(unit(torch.stack([source[w][r["id"]] for r in fit if r["fact"]==fid]).mean(0)))
        _,s,vt = torch.linalg.svd(torch.stack(means),full_matrices=False)
        numerical_rank = int((s > 1e-10*s[0]).sum())
        if numerical_rank < RANK:
            raise ValueError("insufficient basis rank")
        basis = vt[:RANK].contiguous()
        report["basis_rank"] = numerical_rank
        targets = {w:{} for w in WORLDS}
        diagnostics = {}
        save("inverse")
        for fid in entities:
            rr = [r for r in fit if r["fact"] == fid]
            scale = sum(float(original[r["id"]][0].norm()) for r in rr)/len(rr)
            eps,cap = .05*scale,.75*scale
            if eps <= 0:
                raise ValueError("zero perturbation scale")
            js = []
            for r in rr:
                cols = []
                for v in basis:
                    _,hp,_ = capture(model,r["ids"],r["pos"],eps*v)
                    _,hm,_ = capture(model,r["ids"],r["pos"],-eps*v)
                    cols.append((hp-hm)/(2*eps))
                js.append(torch.stack(cols,dim=1))
            diagnostics[fid] = {}
            for w in WORLDS:
                desired = [late[w][r["id"]] for r in rr]
                d,stats = inverse(js,desired,basis,cap)
                targets[w][fid] = d
                actual = [capture(model,r["ids"],r["pos"],d)[1]-original[r["id"]][1] for r in rr]
                stats["actual_relative_residual"] = float(
                    (torch.cat(actual)-torch.cat(desired)).norm()/torch.cat(desired).norm())
                stats["epsilon"] = eps
                diagnostics[fid][w] = stats
            print("C2W_TRANSPORT_ENTITY",fid,diagnostics[fid],flush=True)
        report["fit_diagnostics"] = diagnostics
        # Unseen prompts are evaluated only after all targets are frozen.
        save("oracle")
        rng = torch.Generator().manual_seed(c.SEED)
        metrics,gates = {},{}
        for w in ("A","B"):
            controls = {}
            for fid in entities:
                d = targets[w][fid]
                controls[fid] = dict(transported=d,neutral=targets["neutral"][fid],
                    wrong=c.matched(targets[w][peers[fid]["id"]],d.norm()),
                    random=c.matched(torch.randn(d.shape,generator=rng,dtype=d.dtype),d.norm()))
            arm = scores[w]
            for r in rows:
                rid = r["id"]
                if r["family"] == "unseen":
                    arm["base"][rid] = c.score(capture(model,r["ids"],r["pos"])[2],r["labels"][w])
                    t = r["teachers"][w]
                    arm["teacher"][rid] = c.score(capture(model,t["ids"],t["pos"])[2],r["labels"][w])
                for name,d in controls[r["fact"]].items():
                    z = capture(model,r["ids"],r["pos"],d)[2]
                    arm.setdefault(name,{})[rid] = c.score(z,r["labels"][w])
            metrics[w] = {name:c.aggregate(rows,s,arm["base"],w) for name,s in arm.items()}
            q = metrics[w]["transported"]
            gates[f"{w}_fit"] = q["fit"]["hits"] >= 36
            gates[f"{w}_unseen"] = q["unseen"]["hits"] >= 14
            for name in ("base","neutral","wrong","random"):
                gates[f"{w}_vs_{name}"] = q["unseen"]["hits"]-metrics[w][name]["unseen"]["hits"] >= 10
            gates[f"{w}_margin"] = q["unseen"]["median_margin_delta"] > 0
        if c.digest(model) != state or model_id(root) != c.MODEL_SHA:
            raise RuntimeError("model or source changed")
        c.write(output/"oracle.json",scores)
        status = "TRANSPORT_ORACLE_SUPPORTED" if all(gates.values()) else "TRANSPORT_ORACLE_NOT_SUPPORTED"
        report.update(status=status,metrics=metrics,gates=gates,source_unchanged=True,state_unchanged=True,
                      model_state_sha256=state,perturbation_forwards=2*RANK*len(fit))
        save("complete")
        print("C2W_TRANSPORT_RESULT",status,metrics,gates,flush=True)
    except Exception as exc:
        report.update(status="INCONCLUSIVE",reason=f"{type(exc).__name__}: {exc}")
        save("failed")
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.output:
        run(args.output)
    else:
        p.error("provide --self-test or --output")


if __name__ == "__main__":
    main()
