"""Reconstruct the accepted sequential native linker checkpoint, fail closed.

The reference report and its patch archive must come from the accepted run.
Exact fingerprints validate replay, not the authenticity of an arbitrary report.
"""
import argparse
from pathlib import Path
import tempfile

from engine import repair_patch
from engine.verified_model import publication, read_json, write_json


def replay(source, archive, destination):
    source, archive, destination = (Path(p).resolve() for p in (source, archive, destination))
    if destination in (source, archive) or source in destination.parents or archive in destination.parents:
        raise ValueError("destination must be outside source and archive")
    report = read_json(archive / "report.json")
    root_hash = repair_patch.model_id(source)
    if report.get("passed") is not True or report.get("method") != "disjoint_native_units":
        raise ValueError("accepted native link report required")
    if root_hash != report["source_sha256"]:
        raise ValueError("source fingerprint mismatch")
    stages = report["stages"]
    limit = report["max_modified_weights"]
    if not stages or type(limit) is not int or limit < 1:
        raise ValueError("invalid link report")
    with publication(destination) as published:
        with tempfile.TemporaryDirectory(dir=published) as tmp:
            current = source
            count = 0
            seen = set()
            stats = []
            for i, stage in enumerate(stages):
                folder = archive / f"stage-{i}"
                bundle = read_json(folder / "bundle.json")
                if stage.get("passed") is not True or bundle.get("schema") != 2:
                    raise ValueError("unaccepted stage")
                if repair_patch.model_id(current) != stage["source_sha256"] or bundle["source_sha256"] != stage["source_sha256"]:
                    raise ValueError("stage source fingerprint mismatch")
                units = stage["selected_units"]
                if len(set(units)) != len(units) or set(units) & seen:
                    raise ValueError("invalid or reused unit allocation")
                seen.update(units)
                groups = bundle["groups"]
                if len(groups) != 1 or not groups[0]["patches"]:
                    raise ValueError("one nonempty group per native stage required")
                new = Path(tmp) / f"model-{i}"
                repair_patch.clone_model(current, new)
                session = repair_patch.PatchSession(current, new, {"max_modified_weights": limit-count})
                step = [session.apply(folder / name) for name in groups[0]["patches"]]
                count += step[-1]["cumulative_coordinates"]
                fingerprint = repair_patch.model_id(new)
                if fingerprint != stage["model_sha256"] or count > limit:
                    raise ValueError("stage reconstruction mismatch")
                stats.append(dict(stage=i, fingerprint=fingerprint, patches=step))
                current = new
            fingerprint = repair_patch.model_id(current)
            if fingerprint != report["model_sha256"] or count != report["modified_coordinates"]:
                raise ValueError("final reconstruction mismatch")
            if repair_patch.model_id(source) != root_hash:
                raise ValueError("source changed during replay")
            current.rename(published / "model")
        result = dict(passed=True, source_sha256=root_hash, model_sha256=fingerprint,
                      modified_coordinates=count, stages=stats, exact_replay=True)
        write_json(published / "report.json", result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--archive", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(replay(a.model, a.archive, a.out), flush=True)


if __name__ == "__main__":
    main()
