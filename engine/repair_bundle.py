"""Compose independent repairs anchored to one base, including their control suites."""

import hashlib
import json
from pathlib import Path

from engine import repair_patch
from engine.pretrained_decoder import load_for_evaluation
from engine.verified_model import Examples, read_json, write_json


def write_bundle(stage, source_hash, spec, files, min_accuracy=0.0, min_gain=0.05, scores=None, certified=None):
    name = (
        spec.get("name")
        or "repair-" + hashlib.sha256(json.dumps(spec["heldout"], sort_keys=True).encode()).hexdigest()[:12]
    )
    group = dict(
        name=name,
        patches=files,
        examples=spec["heldout"],
        preservation=spec.get("sealed_preservation", spec["preservation"]),
        min_gain=min_gain,
        min_accuracy=min_accuracy,
        max_preservation_loss=spec.get("max_preservation_loss", 0.02),
    )
    if "familiar" in spec:
        group["additional_tasks"] = {"familiar": spec["familiar"]}
    if scores:
        group["accuracy_floors"] = {
            key: max(
                min_accuracy, min(1.0, min_gain + max(task[arm]["accuracy"] for arm in ("base", "placebo", "ablated")))
            )
            for key, task in scores.items()
        }
    if certified is not None:
        group["certified_hits"] = {
            split: [i for i, row in enumerate(spec[split]) if tuple(row["ids"]) in hits]
            for split, hits in certified.items()
        }
    bundle = dict(schema=2, source_sha256=source_hash, groups=[group])
    if "architecture" in spec:
        bundle["architecture"] = spec["architecture"]
    write_json(stage / "bundle.json", bundle)


def export_nano_repair(source, spec, stage, report):
    from safetensors.torch import load_file

    cfg = read_json(spec)
    weights = load_file(str(stage / "model.safetensors"))
    names = report["edit"]["tensors_changed"]
    files = repair_patch.export(source, {k: weights[k] for k in names}, stage / "patches", cfg.get("name", "repair"))
    rt = load_for_evaluation(stage / "model.safetensors", cfg.get("architecture"))
    confirmed = Examples(cfg["heldout"], rt.config).hits(rt)
    if "heldout_placebo" in report:
        min_gain = 0.05
        floor = max(report["heldout_placebo"]["accuracy"], report["heldout_base"]["accuracy"]) + min_gain
    else:
        chosen = report["shortlist"][0]
        thresholds = report["thresholds"]
        min_gain = thresholds["min_gain"]
        floor = report["baseline"]["heldout"] + max(
            min_gain, chosen["heldout_placebo_gain"] + thresholds["min_control_gap"]
        )
    write_bundle(
        stage, report["source_sha256"], cfg, files, min(1.0, floor), min_gain, certified={"heldout": confirmed}
    )


def unpack(recipe, path, root_hash):
    entries = (
        [(recipe, path)]
        if "bundles" not in recipe
        else [(read_json(path.parent / name), path.parent / name) for name in recipe["bundles"]]
    )
    groups = []
    architecture = recipe.get("architecture")
    for bundle, file in entries:
        if bundle.get("schema") != 2 or bundle.get("source_sha256") != root_hash:
            raise ValueError("repair bundle bound to a different base")
        if "architecture" in bundle:
            if architecture is not None and architecture != bundle["architecture"]:
                raise ValueError("conflicting NanoGPT architectures")
            architecture = bundle["architecture"]
        groups.extend((g, file.parent) for g in bundle["groups"])
    if not groups or len({g["name"] for g, _ in groups}) != len(groups):
        raise ValueError("empty or duplicate repair group")
    return groups, architecture


def compose(source, spec, stage, budgets):
    recipe = read_json(spec)
    root_hash = repair_patch.model_id(source)
    groups, architecture = unpack(recipe, Path(spec), root_hash)
    device = recipe.get("device", "cpu")
    rt = load_for_evaluation(source, architecture, device)
    tasks = []
    certified = []
    starts = []
    controls = []
    for group, _ in groups:
        starts.append(len(tasks))
        if "heldout" in group.get("additional_tasks", {}):
            raise ValueError("duplicate heldout split")
        splits = {"heldout": group["examples"], **group.get("additional_tasks", {})}
        for name, rows in splits.items():
            floor = group.get("accuracy_floors", {}).get(name, group["min_accuracy"])
            if not 0 <= floor <= 1:
                raise ValueError("invalid task accuracy floor")
            dataset = Examples(rows, rt.config)
            indices = group.get("certified_hits", {}).get(name, [])
            if any(type(j) is not int or not 0 <= j < len(rows) for j in indices):
                raise ValueError("invalid certified example index")
            certified.append({tuple(rows[j]["ids"]) for j in indices})
            tasks.append((name, dataset, max(floor, group["min_accuracy"])))
        controls.append(Examples(group["preservation"], rt.config))
    starts.append(len(tasks))
    base_hits = [rows.hits(rt) for _, rows, _ in tasks]
    control_hits = [rows.hits(rt) for rows in controls]
    del rt
    if not all(control_hits):
        raise ValueError("each repair needs initially correct control examples")
    dest = stage / "model"
    repair_patch.clone_model(source, dest)
    session = repair_patch.PatchSession(source, dest, budgets, recipe.get("overlap", "add"))
    report = dict(passed=False, source_sha256=root_hash, prefixes=[])
    accepted = []
    for i, (group, folder) in enumerate(groups):
        if not group["patches"] or not (
            0 < group["min_gain"] <= 1 and 0 <= group["min_accuracy"] <= 1 and 0 <= group["max_preservation_loss"] <= 1
        ):
            raise ValueError("invalid behavioral gates")
        stats = [session.apply(folder / f) for f in group["patches"]]
        rt = load_for_evaluation(dest, architecture, device)
        active = tasks[: starts[i + 1]]
        hits = [rows.hits(rt) for _, rows, _ in active]
        retained = [len(before & rows.hits(rt)) for before, rows in zip(control_hits[: i + 1], controls[: i + 1])]
        lost = [len(prior - now) for prior, now in zip(accepted, hits)]
        lost_independent = [len(prior - now) for prior, now in zip(certified, hits)]
        scores = [rows.counts(h) for (_, rows, _), h in zip(active, hits)]
        gains = [
            score["accuracy"] - len(base) / len(rows.prompts)
            for score, base, (_, rows, _) in zip(scores, base_hits, active)
        ]
        preserved = all(
            (len(control_hits[j]) - kept) / len(controls[j].prompts) <= groups[j][0]["max_preservation_loss"]
            for j, kept in enumerate(retained)
        )
        passed = (
            not any(lost)
            and not any(lost_independent)
            and preserved
            and all(
                scores[j]["accuracy"] + 1e-12 >= active[j][2] and gains[j] + 1e-12 >= group["min_gain"]
                for j in range(starts[i], starts[i + 1])
            )
        )
        report["prefixes"].append(
            dict(
                name=group["name"],
                patches=stats,
                scores=scores,
                gain=gains[starts[i]],
                splits=[name for name, _, _ in active],
                gains=gains,
                lost_prior=lost,
                lost_independent=lost_independent,
                controls_retained=retained,
                controls_original=[len(h) for h in control_hits[: i + 1]],
                passed=passed,
            )
        )
        del rt
        if not passed:
            return report
        accepted = hits
    if not repair_patch.hf_dir(source):
        (dest / "model.safetensors").rename(stage / "model.safetensors")
        dest.rmdir()
        dest = stage / "model.safetensors"
    report.update(passed=True, model_sha256=repair_patch.model_id(dest))
    return report
