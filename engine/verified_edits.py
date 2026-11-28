"""Behavioral acceptance for affine parity compilation and ordered weight patches."""

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from engine import wsplpatch as patches
from engine.safety import is_protected_tensor
from engine.parity_circuit import ParityLayout, discover
from engine.verified_model import (
    Examples,
    check_candidate,
    checkpoint,
    distinct,
    provenance,
    read_json,
    save_candidate,
    write_json,
)


def export_delta(original, changed, source, folder, prefix):
    artifacts = []
    for name, after in changed.items():
        delta = (after - original[name]).detach().cpu().numpy()
        cols = np.where(np.any(delta != 0, axis=0))[0]
        if not len(cols):
            continue
        tag = prefix + "-" + name.split(".")[-2]
        npz = folder / (tag + ".npz")
        np.savez(npz, cols_0=cols, vec_0=delta[:, cols])
        p = patches.make_patch(source.parent, name, cols, npz, 1.0, "add", experiment_id=prefix)
        p["delta_compact"]["path"] = npz.name
        p["base_dir"] = str(source.parent.name)
        path = folder / (tag + ".weightpatch.json")
        write_json(path, p)
        artifacts.append(str(Path(folder.name) / path.name))
    return artifacts


@torch.no_grad()
def placebo_score(weights, original, data, rt, rng):
    restored = {}
    norms = {}
    try:
        for name, w in weights.items():
            restored[name] = w.clone()
            delta = w - original[name]
            support = delta != 0
            length = delta[support].double().norm()
            if length == 0:
                continue
            noise = torch.randn(int(support.sum()), dtype=torch.float64, generator=rng)
            w.copy_(original[name])
            w[support] += (noise * (length / noise.norm())).to(w)
            actual = (w - original[name]).double().norm()
            if not torch.isclose(length, actual, rtol=1e-5, atol=0):
                raise ValueError("placebo norm mismatch")
            norms[name] = [float(length), float(actual)]
        return data.measure(rt), norms
    finally:
        for name, value in restored.items():
            weights[name].copy_(value)


@torch.no_grad()
def compile_parity(source, spec, stage, budgets):
    source, rt, meta = checkpoint(source)
    data = read_json(spec)
    layout_spec = json.loads(meta.get("parity_layout", "{}"))
    if layout_spec.get("version") != 1:
        raise ValueError("compile_parity requires a parity-layout v1 NanoGPT")
    layout = ParityLayout(layout_spec["bits"], layout_spec["slots"])
    control = Examples(data["preservation"], rt.config)
    control_hits = control.hits(rt)
    control_base = control.counts(control_hits)
    if not control_base["correct"]:
        raise ValueError("preservation set has no correct baseline predictions")
    tasks = data["skills"]
    if not tasks or len({t["slot"] for t in tasks}) != len(tasks):
        raise ValueError("empty or duplicate skill slots")
    sealed = []
    rules = []
    for task in tasks:
        slot = task["slot"]
        if type(slot) is not int or not 0 <= slot < layout.slots:
            raise ValueError("slot outside writable range")
        mask, offset, observed = discover(layout, slot, task["discovery"])
        if mask.bit_count() < 2:
            raise ValueError("expected a new interaction involving at least two input bits")
        held = Examples(task["sealed"], rt.config)
        codes = {layout.decode(ids, slot) for ids in held.prompts}
        if observed & codes or len(codes) != len(held.prompts):
            raise ValueError("sealed bit vectors repeat or overlap discovery")
        if any(row["target"] not in (layout.zero, layout.one) for row in task["sealed"]):
            raise ValueError("invalid sealed target")
        sealed.append(held)
        rules.append((slot, mask, offset))
    distinct([control, *sealed])
    baseline = [s.measure(rt) for s in sealed]
    report = dict(provenance(source, spec), passed=False, skills=[], preservation_base=control_base)
    bundle = dict(schema=1, source_sha256=report["source_sha256"], preservation=data["preservation"], groups=[])
    initial_hits = []
    rng = torch.Generator().manual_seed(7349)
    patch_dir = stage / "patches"
    patch_dir.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        base_dir = Path(tmp) / "base"
        base_dir.mkdir()
        current = base_dir / "model.safetensors"
        shutil.copyfile(source, current)
        weights = {n: w for n, w in rt.model.named_parameters() if ".mlp." in n and w.ndim == 2}
        for i, (slot, mask, offset) in enumerate(rules):
            original = {n: w.clone() for n, w in weights.items()}
            layout.install(rt, slot, mask, offset)
            out = Path(tmp) / str(i) / "model.safetensors"
            out.parent.mkdir()
            save_candidate(rt, source, out, meta, budgets)
            _, loaded, _ = checkpoint(out)
            hits = sealed[i].hits(loaded)
            initial_hits.append(hits)
            candidate = sealed[i].counts(hits)
            placebo, norms = placebo_score(weights, original, sealed[i], rt, rng)
            kept = control.hits(loaded)
            preservation = control.counts(kept)
            # Remove only this rule from a reloaded checkpoint. Earlier rules
            # stay in place during this necessity control.
            with torch.no_grad():
                for name, w in loaded.model.named_parameters():
                    if name in original:
                        w.copy_(original[name])
            ablated = sealed[i].measure(loaded)
            passed = (
                candidate["accuracy"] >= 0.95
                and candidate["accuracy"] >= 0.20 + max(baseline[i]["accuracy"], placebo["accuracy"])
                and candidate["accuracy"] - ablated["accuracy"] >= 0.20
                and control_hits <= kept
            )
            report["skills"].append(
                dict(
                    slot=slot,
                    mask=mask,
                    offset=offset,
                    base=baseline[i],
                    placebo=placebo,
                    candidate=candidate,
                    ablated=ablated,
                    preservation=preservation,
                    delta_and_placebo_norms=norms,
                    passed=passed,
                )
            )
            if not passed:
                return report
            files = export_delta(original, weights, current, patch_dir, f"slot-{slot}")
            bundle["groups"].append(
                dict(name=f"slot-{slot}", patches=files, examples=tasks[i]["sealed"], min_accuracy=0.95, min_gain=0.20)
            )
            current = out
        _, loaded, _ = checkpoint(current)
        final_hits = [s.hits(loaded) for s in sealed]
        report["final_scores"] = [s.counts(h) for s, h in zip(sealed, final_hits)]
        report["passed"] = all(first <= final for first, final in zip(initial_hits, final_hits))
        if report["passed"]:
            shutil.copyfile(current, stage / "model.safetensors")
            report["model_sha256"] = patches.sha256_file(stage / "model.safetensors")
            write_json(stage / "bundle.json", bundle)
    return report


def compose_verified(source, spec, stage, budgets):
    recipe = read_json(spec)
    if recipe.get("schema") == 2:
        from engine.repair_bundle import compose
        return compose(source, spec, stage, budgets)
    architecture = recipe.get("architecture")
    source, base, meta = checkpoint(source, architecture)
    report = dict(provenance(source, spec), passed=False, prefixes=[])
    if recipe.get("schema") != 1 or recipe.get("source_sha256") != report["source_sha256"]:
        raise ValueError("bundle is not bound to this base checkpoint")
    groups = recipe["groups"]
    if not groups or len({g["name"] for g in groups}) != len(groups):
        raise ValueError("empty or duplicate patch group")
    controls = Examples(recipe["preservation"], base.config)
    tasks = [Examples(g["examples"], base.config) for g in groups]
    distinct([controls, *tasks])
    original_hits = controls.hits(base)
    control_base = controls.counts(original_hits)
    if not control_base["correct"]:
        raise ValueError("preservation set has no correct baseline predictions")
    base_scores = [ex.measure(base) for ex in tasks]
    accepted = []
    report.update(preservation_base=control_base, base_scores=base_scores)
    with tempfile.TemporaryDirectory() as tmp:
        # Stage only the model, even when the input lives beside other files.
        current = Path(tmp) / "base"
        current.mkdir()
        shutil.copyfile(source, current / "model.safetensors")
        for i, group in enumerate(groups):
            if not group["patches"] or not 0 < group["min_gain"] <= 1 or not 0 < group["min_accuracy"] <= 1:
                raise ValueError("each group needs patches and positive accuracy/gain gates")
            hashes = []
            for j, name in enumerate(group["patches"]):
                path = Path(spec).parent / name
                hashes.append(patches.sha256_file(path))
                manifest = read_json(path)

                if is_protected_tensor(manifest["tensor_name"], budgets.get("unlock_tensors") or []):
                    raise ValueError(f"protected patch tensor: {manifest['tensor_name']}")
                previous = current
                current = patches.apply_patch(path, previous, Path(tmp) / f"group-{i}-patch-{j}")
                shutil.rmtree(previous)  # our private staging copy
                _, candidate, _ = checkpoint(current, architecture)
                edit = check_candidate(candidate, source, budgets)
            hits = [ex.hits(candidate) for ex in tasks[: i + 1]]
            scores = [ex.counts(h) for ex, h in zip(tasks, hits)]
            kept = controls.hits(candidate)
            control = controls.counts(kept)
            lost = [len(previous - now) for previous, now in zip(accepted, hits)]
            passed = (
                not any(lost)
                and scores[-1]["accuracy"] >= group["min_accuracy"]
                and scores[-1]["accuracy"] - base_scores[i]["accuracy"] + 1e-12 >= group["min_gain"]
                and original_hits <= kept
            )
            report["prefixes"].append(
                dict(
                    group=group["name"],
                    patch_sha256=hashes,
                    scores=scores,
                    preservation=control,
                    lost_prior=lost,
                    lost_controls=len(original_hits - kept),
                    passed=passed,
                    edit=edit,
                )
            )
            if not passed:
                return report
            accepted.append(hits[-1])
        save_candidate(candidate, source, stage / "model.safetensors", meta, budgets)
        report.update(passed=True, model_sha256=patches.sha256_file(stage / "model.safetensors"))
    return report
