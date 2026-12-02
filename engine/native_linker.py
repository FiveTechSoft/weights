"""Sequential native linking: disjoint units, prior-task screening and final holdout.

Experimental orchestration, not a new language opcode. Publish only after
all stage and independent final gates pass. No candidate selection on final data.
"""
from pathlib import Path
import tempfile
import shutil
import os

import torch

from engine import native_skill, repair_patch
from engine.pretrained_decoder import Decoder
from engine.verified_model import Examples, distinct, publication, read_json, write_json
from engine.native_link_replay import replay


def link(source, specs, final_tasks, final_controls, destination, *, device="cpu",
         max_modified_weights=100000, resume_archive=None, prior_acceptance=None,
         prior_controls=None, progress_dir=None):
    """Specs are ordered discovery/stage-validation configs.

    final_tasks maps unique names to fresh rows. The final suite is read only
    for validation of prompt disjointness before the candidate is fixed.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination == source or source in destination.parents:
        raise ValueError("output must be outside source")
    progress_dir = Path(progress_dir).resolve() if progress_dir is not None else None
    if progress_dir is not None:
        if progress_dir == source or source in progress_dir.parents:
            raise ValueError("progress output must be outside source")
        if progress_dir == destination or progress_dir in destination.parents or destination in progress_dir.parents:
            raise ValueError("progress and final outputs must use separate directories")
        if progress_dir.exists():
            raise FileExistsError(f"progress output already exists: {progress_dir}")
    if type(max_modified_weights) is not int or max_modified_weights < 1:
        raise ValueError("positive cumulative coordinate budget required")
    prefix = []
    previous = None
    if resume_archive is not None:
        resume_archive = Path(resume_archive).resolve()
        previous = read_json(resume_archive / "report.json")
        if previous.get("passed") is not True or previous["source_sha256"] != repair_patch.model_id(source):
            raise ValueError("resume requires accepted report on this source")
        prefix = [read_json(resume_archive / f"stage-{i}" / "spec.json") for i in range(len(previous["stages"]))]
        if not prefix or not specs or not prior_acceptance:
            raise ValueError("resume requires new stages and prior acceptance checks")
        specs = prefix + list(specs)
    elif prior_acceptance is not None or prior_controls is not None:
        raise ValueError("prior acceptance requires resume")
    if not specs or len({cfg["name"] for cfg in specs}) != len(specs):
        raise ValueError("unique nonempty link stages required")
    expected = {cfg["name"] + ":" + k for cfg in specs
                for k in ("heldout", "familiar") if k in cfg}
    if set(final_tasks) != expected:
        raise ValueError("every stage task needs a fresh final split")
    rt = Decoder(source, device)
    task_sets = {name: Examples(rows, rt.config) for name, rows in final_tasks.items()}
    controls = Examples(final_controls, rt.config)
    prior_sets = {name: Examples(rows, rt.config) for name, rows in (prior_acceptance or {}).items()}
    if previous and set(prior_sets) != set(previous["final_scores"]):
        raise ValueError("prior acceptance must cover every previous final task")
    prior_prose = {name: Examples(rows, rt.config) for name, rows in (prior_controls or {}).items()}
    distinct([*task_sets.values(), controls, *prior_sets.values(), *prior_prose.values()])
    source_prose_hits = {name: rows.hits(rt) for name, rows in prior_prose.items()}
    if not all(source_prose_hits.values()):
        raise ValueError("prior controls need at least one source-model correct hit")
    final_keys = set().union(controls.prompts, *(s.prompts for s in task_sets.values()),
                             *(s.prompts for s in prior_sets.values()),
                             *(s.prompts for s in prior_prose.values()))
    seen_tasks = set()
    for cfg in specs:
        for split in ("discovery", "heldout", "familiar", "preservation", "sealed_preservation"):
            if split not in cfg:
                continue
            keys = Examples(cfg[split], rt.config).prompts
            if keys & final_keys:
                raise ValueError("final prompts overlap stage data")
            if split in ("discovery", "heldout", "familiar"):
                if keys & seen_tasks:
                    raise ValueError("stage task prompts overlap")
                seen_tasks.update(keys)
    del rt
    root_hash = repair_patch.model_id(source)
    report = dict(passed=False, source_sha256=root_hash, stages=[], method="disjoint_native_units",
                  max_modified_weights=max_modified_weights)
    progress_stages = []

    def save_progress(status, current_model, *, stage_index=None, stage_name=None,
                      stage_dir=None, stage_result=None, error=None):
        if progress_dir is None:
            return
        progress_dir.mkdir(parents=True, exist_ok=True)
        if stage_index is not None and stage_dir is not None:
            checkpoint = progress_dir / f"stage-{stage_index}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            spec = stage_dir / "spec.json"
            if spec.is_file():
                shutil.copy2(spec, checkpoint / "spec.json")
            if stage_result is not None:
                for name in ("bundle.json",):
                    path = stage_dir / name
                    if path.is_file():
                        shutil.copy2(path, checkpoint / name)
                patches = stage_dir / "patches"
                if patches.is_dir() and not (checkpoint / "patches").exists():
                    shutil.copytree(patches, checkpoint / "patches")
                write_json(checkpoint / "result.json", stage_result)
                progress_stages.append({"index": stage_index, "name": stage_name or stage_result.get("name"),
                                        "passed": bool(stage_result.get("passed")),
                                        "checkpoint": checkpoint.name})
        state = {"protocol": "native-link-progress-v1", "status": status,
                 "source_sha256": root_hash, "resumed_model_sha256": report.get("resumed_model_sha256"),
                 "prefix_stage_count": len(prefix), "completed_new_stage_count": len(progress_stages),
                 "stages": list(progress_stages),
                 "active_stage": ({"index": stage_index, "name": stage_name}
                                  if status == "stage_started" else None),
                 "modified_coordinates": report.get("modified_coordinates", 0),
                 "allocated_units": list(report.get("allocated_units", [])),
                 "current_model_sha256": repair_patch.model_id(current_model), "error": error}
        if status in ("evaluating_final", "passed", "rejected"):
            state["report"] = report
        temporary = progress_dir / "progress.json.tmp"
        write_json(temporary, state)
        os.replace(temporary, progress_dir / "progress.json")

    with publication(destination) as published:
        with tempfile.TemporaryDirectory(dir=published) as temp:
            work = Path(temp)
            current = source
            reserved, prior, used = [], [], 0
            stages = []
            save_progress("running", current)
            if previous:
                reconstructed = work / "resumed"
                replay(source, resume_archive, reconstructed)
                current = reconstructed / "model"
                report["resumed_model_sha256"] = previous["model_sha256"]
                report["stages"] = list(previous["stages"])
                reserved = list(previous["allocated_units"])
                used = previous["modified_coordinates"]
                if used >= max_modified_weights:
                    raise ValueError("no remaining cumulative budget")
                for i, cfg in enumerate(prefix):
                    prior.extend(cfg["discovery"])
                    stages.append(resume_archive / f"stage-{i}")
                baseline = Decoder(current, device)
                if not all(rows.hits(baseline) == rows.prompts for rows in prior_sets.values()):
                    raise ValueError("resumed checkpoint fails prior acceptance")
                accepted_prose_hits = {name: rows.hits(baseline) for name, rows in prior_prose.items()}
                if not all(accepted_prose_hits.values()):
                    raise ValueError("prior controls need at least one accepted-prefix correct hit")
                if any((len(source_prose_hits[name] - hits) / len(prior_prose[name].prompts)) > .02
                       for name, hits in accepted_prose_hits.items()):
                    raise ValueError("resumed checkpoint fails historical prose preservation")
                del baseline
                save_progress("running", current)
            for i, cfg in enumerate(specs[len(prefix):], start=len(prefix)):
                stage = work / f"stage-{i}"
                stage.mkdir()
                spec = stage / "spec.json"
                write_json(spec, {**cfg, "device": device})
                save_progress("stage_started", current, stage_index=i, stage_name=cfg["name"],
                              stage_dir=stage)
                result = native_skill.run(
                    current, spec, stage, {"max_modified_weights": max_modified_weights-used},
                    modular="output_tokens" in cfg, reserved_units=reserved, prior_discovery=prior)
                report["stages"].append(result)
                if not result["passed"]:
                    report["reason"] = "stage rejected: " + cfg["name"]
                    save_progress("stage_rejected", current, stage_index=i, stage_name=cfg["name"],
                                  stage_dir=stage, stage_result=result, error=report["reason"])
                    break
                allocated = result["selected_units"]
                if set(allocated) & set(reserved):
                    raise RuntimeError("allocator reused reserved units")
                used += result["edits"][-1]["cumulative_coordinates"]
                if used > max_modified_weights:
                    raise RuntimeError("cumulative budget exceeded")
                reserved.extend(allocated)
                prior.extend(cfg["discovery"])
                current = stage / "model"
                stages.append(stage)
                report["modified_coordinates"] = used
                report["allocated_units"] = list(reserved)
                save_progress("running", current, stage_index=i, stage_name=cfg["name"],
                              stage_dir=stage, stage_result=result)
            else:
                report["modified_coordinates"] = used
                report["allocated_units"] = reserved
                report.update(_final(source, current, specs, report["stages"], task_sets, controls, device))
                if prior_sets:
                    rt = Decoder(current, device)
                    report["prior_final_retention"] = {name: rows.counts(rows.hits(rt)) for name, rows in prior_sets.items()}
                    report["passed"] &= all(row["accuracy"] == 1. for row in report["prior_final_retention"].values())
                    report["historical_prose"] = {}
                    for name, rows in prior_prose.items():
                        hits = rows.hits(rt)
                        retained_source = source_prose_hits[name] & hits
                        retained_prefix = accepted_prose_hits[name] & hits
                        lost = len(accepted_prose_hits[name] - hits)
                        loss = (len(source_prose_hits[name]) - len(retained_source)) / len(rows.prompts)
                        passed = lost == 0 and loss <= .02
                        report["historical_prose"][name] = dict(
                            original=rows.counts(source_prose_hits[name]),
                            resumed=rows.counts(accepted_prose_hits[name]),
                            retained=rows.counts(retained_source),
                            accepted_prefix_retained=rows.counts(retained_prefix),
                            lost_prior=lost, loss=loss, passed=passed)
                        report["passed"] &= passed
                    del rt
                save_progress("evaluating_final", current)
                progress_model = current
                if report["passed"]:
                    current.rename(published / "model")
                    progress_model = published / "model"
                    # Stage descriptors are sequentially anchored, not common-base bundles.
                    for i, stage in enumerate(stages):
                        folder = published / f"stage-{i}"
                        folder.mkdir()
                        for name in ("spec.json", "bundle.json", "patches"):
                            if i < len(prefix):
                                if name == "patches":
                                    shutil.copytree(stage / name, folder / name)
                                else:
                                    shutil.copy2(stage / name, folder / name)
                            else:
                                (stage / name).rename(folder / name)
                    report["model_sha256"] = repair_patch.model_id(published / "model")
                save_progress("passed" if report["passed"] else "rejected", progress_model)
            if repair_patch.model_id(source) != root_hash:
                raise RuntimeError("source changed during linking")
        write_json(published / "report.json", report)
    return report


@torch.inference_mode()
def _final(source, candidate, specs, stages, tasks, controls, device):
    base = Decoder(source, device)
    base_hits = {name: rows.hits(base) for name, rows in tasks.items()}
    original_controls = controls.hits(base)
    if not original_controls:
        raise ValueError("no correct final preservation controls")
    old = [native_skill.Units(base, torch.tensor(s["selected_units"])) for s in stages]
    del base
    rt = Decoder(candidate, device)
    new = [native_skill.Units(rt, torch.tensor(s["selected_units"])) for s in stages]
    hits = {name: rows.hits(rt) for name, rows in tasks.items()}
    retained = original_controls & controls.hits(rt)
    # Aggregate matched output-direction placebo, retaining the learned gates.
    try:
        for i, (o,n) in enumerate(zip(old,new)):
            n.install(o.placebo([v.float() for v in n.original],
                                torch.Generator().manual_seed(9100+i), rt.dtype))
        placebo = {name: rows.hits(rt) for name, rows in tasks.items()}
    finally:
        for n in new:
            n.install(n.original)
    # Restore each group's source units independently; check causal effect and
    # that the remaining skills do not depend on the removed group.
    ablations = {}
    for cfg,o,n in zip(specs,old,new):
        try:
            n.install(o.original)
            ablations[cfg["name"]] = {name: rows.hits(rt) for name,rows in tasks.items()}
        finally:
            n.install(n.original)
    scores, gates = {}, {}
    for name, rows in tasks.items():
        group = name.split(":",1)[0]
        scores[name] = {arm:rows.counts(h) for arm,h in (
            ("base",base_hits[name]),("candidate",hits[name]),("placebo",placebo[name]),
            ("ablated",ablations[group][name]))}
        # Strong joint gate: all new examples correct, >=20pp over controls.
        score = scores[name]
        gates[name] = (score["candidate"]["accuracy"] == 1.
                       and score["candidate"]["accuracy"]-max(
                           score[a]["accuracy"] for a in ("base","placebo","ablated")) >= .2
                       and all(hits[name] <= h[name] for g,h in ablations.items() if g != group))
    # Retain every previously certified stage hit, not only aggregate accuracy.
    stage_retention = {}
    for cfg,result in zip(specs,stages):
        for split in ("heldout","familiar"):
            if split in cfg:
                rows = Examples(cfg[split],rt.config)
                # The stage report contains counts; final all-correct is stricter
                # than merely retaining the stage's certified hits.
                stage_retention[cfg["name"]+":"+split] = rows.hits(rt) == rows.prompts
    loss = (len(original_controls)-len(retained))/len(controls.prompts)
    return dict(passed=all(gates.values()) and all(stage_retention.values()) and loss<=.02,
                final_scores=scores, final_gates=gates, stage_retention=stage_retention,
                preservation_before=controls.counts(original_controls),
                preservation_after=controls.counts(retained), preservation_loss=loss)
