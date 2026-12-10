"""Choose one native MLP edit on discovery data and certify its reloaded checkpoint."""

import fnmatch
import random

import torch
from engine.verified_model import Examples, checkpoint, distinct, provenance, read_json, save_candidate
from engine.wsp_locus import Candidate, probe_columns, rank_candidates
from engine.wsplpatch import sha256_file


@torch.no_grad()
def targeted_directions(rt, names, examples):
    """Cross-moment of MLP activation and desired minus observed output embedding."""
    modules = dict(rt.model.named_modules())
    activations = {}
    moments = {}
    handles = []

    def capture(name):
        def hook(module, args):
            activations[name] = args[0][:, -1].detach()

        return hook

    try:
        for name in names:
            if not name.endswith(".mlp.c_proj.weight"):
                raise ValueError("targeted repair requires MLP output projections")
            handles.append(modules[name.removesuffix(".weight")].register_forward_pre_hook(capture(name)))
        embedding = rt.model.lm_head.weight
        for ids, target in examples.batches:
            prediction = rt.forward(ids)[0][:, -1].argmax(-1)
            difference = embedding[target] - embedding[prediction]
            for name, act in activations.items():
                moment = difference.T @ act
                if name in moments:
                    moments[name] += moment
                else:
                    moments[name] = moment
    finally:
        for handle in handles:
            handle.remove()
    return moments


@torch.no_grad()
def repair(source, spec, stage, budgets):
    from engine.repair_patch import hf_dir
    from engine.repair_bundle import export_nano_repair
    if hf_dir(source):
        from engine.native_skill import run
        return run(source, spec, stage, budgets, modular=False)
    report = _nano_repair(source, spec, stage, budgets)
    if report["passed"]:
        export_nano_repair(source, spec, stage, report)
    return report


@torch.no_grad()
def _nano_repair(source, spec, stage, budgets):
    cfg = read_json(spec)
    source, rt, meta = checkpoint(source, cfg.get("architecture"))
    tolerance = cfg.get("max_preservation_loss", 0.02)
    if isinstance(tolerance, bool) or not 0 <= tolerance <= 1:
        raise ValueError("invalid max_preservation_loss")
    splits = {s: Examples(cfg[s], rt.config) for s in ("discovery", "heldout", "preservation")}
    independent = Examples(cfg["sealed_preservation"], rt.config) if "sealed_preservation" in cfg else None
    distinct([*splits.values(), *([independent] if independent else [])])
    method = cfg.get("method", "ablate")
    if method in ("conditional", "detector"):
        from engine.conditional_repair import conditional

        tensor = f"transformer.h.{rt.config.n_layer - 1}.mlp.c_proj.weight"
        if not fnmatch.fnmatchcase(tensor, cfg["tensor"]):
            raise ValueError("conditional repair requires the last MLP output projection")
        report = conditional(
            rt, source, meta, splits, independent, stage, budgets, cfg.get("seed", 7349), method, tolerance
        )
        report.update(provenance(source, spec), split_sizes={k: len(s.prompts) for k, s in splits.items()})
        return report
    tensors = {
        n: w
        for n, w in rt.model.named_parameters()
        if ".mlp." in n and w.ndim == 2 and fnmatch.fnmatchcase(n, cfg["tensor"])
    }
    pool = [Candidate(n, i) for n, w in sorted(tensors.items()) for i in range(w.shape[1])]
    seed = cfg.get("seed", 7349)
    n_probe = cfg.get("n_probe", 256)
    if type(n_probe) is not int or not 1 <= n_probe <= 256:
        raise ValueError("n_probe must be 1..256")
    candidates = random.Random(seed).sample(pool, min(len(pool), n_probe))

    original_hits = splits["preservation"].hits(rt)
    if not original_hits:
        raise ValueError("preservation set has no correct baseline predictions")

    def score(split):
        rows = splits[split]
        hits = rows.hits(rt)
        if split == "preservation":
            hits &= original_hits
        return rows.counts(hits)["accuracy"]

    if method not in ("ablate", "targeted"):
        raise ValueError("unknown repair method")
    moments = targeted_directions(rt, tensors, splits["discovery"]) if method == "targeted" else {}

    def replacement(candidate, column, dose):
        direction = moments[candidate.tensor][:, candidate.column]
        return column + dose * column.norm() * direction / direction.norm().clamp_min(1e-12)

    limit = budgets.get("max_modified_weights")
    report = probe_columns(
        tensors,
        candidates,
        score,
        dose=cfg.get("dose", 1.0),
        seed=seed,
        top=1,
        max_modified_weights=4096 if limit is None else limit,
        intervention=replacement if method == "targeted" else None,
        preservation_tolerance=tolerance,
    )
    ranked = rank_candidates(report)
    report.update(
        provenance(source, spec), passed=bool(ranked), split_sizes={k: len(v.prompts) for k, v in splits.items()}
    )
    if not ranked:
        return report
    chosen = ranked[0]
    column = tensors[chosen["tensor"]][:, chosen["column"]]
    before_hits = independent.hits(rt) if independent else None
    if method == "targeted":
        column.copy_(replacement(Candidate(chosen["tensor"], chosen["column"]), column, report["dose"]))
    else:
        column.mul_(1 - report["dose"])
    out = stage / "model.safetensors"
    report["edit"] = save_candidate(rt, source, out, meta, budgets)
    _, reloaded, _ = checkpoint(out)
    scores = {s: rows.measure(reloaded) for s, rows in splits.items()}
    scores["preservation"] = splits["preservation"].counts(splits["preservation"].hits(reloaded) & original_hits)
    for split in splits:
        expected = report["baseline"][split] + chosen[split + "_gain"]
        if abs(scores[split]["accuracy"] - expected) > 1e-9:
            raise ValueError("reloaded edit differs from screened edit")
    if independent:
        before = independent.counts(before_hits)
        after = independent.counts(before_hits & independent.hits(reloaded))
        report.update(sealed_preservation_base=before, sealed_preservation_candidate=after)
        if after["accuracy"] < before["accuracy"] - report["thresholds"]["preservation_tolerance"]:
            report["passed"] = False
            return report
    report.update(checkpoint_written=True, model_sha256=sha256_file(out), scores=scores)
    return report
