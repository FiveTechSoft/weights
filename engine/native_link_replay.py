"""Reconstruct the accepted sequential native linker checkpoint, fail closed.

The reference report and its patch archive must come from the accepted run.
Exact fingerprints validate replay, not the authenticity of an arbitrary report.
"""
import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
import zipfile

from engine import repair_patch
from engine.verified_model import publication, read_json, write_json


@contextmanager
def verified_archive(path, expected_sha256, *, max_bytes=128*1024*1024):
    """Extract a pinned CI ZIP into private storage, rejecting unsafe members."""
    path = Path(path)
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", expected_sha256):
        raise ValueError("expected lowercase SHA256 for ZIP")
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("invalid extraction limit")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        local = root / "archive.zip"
        digest = hashlib.sha256()
        with path.open("rb") as src, local.open("xb") as dst:
            total = 0
            for block in iter(lambda: src.read(1024*1024), b""):
                total += len(block)
                if total > max_bytes:
                    raise ValueError("compressed archive exceeds limit")
                digest.update(block)
                dst.write(block)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("archive SHA256 mismatch")
        with zipfile.ZipFile(local) as z:
            seen = set()
            total = 0
            for member in z.infolist():
                name = member.filename
                p = PurePosixPath(name)
                mode = stat.S_IFMT(member.external_attr >> 16)
                if (name != p.as_posix() or p.is_absolute() or "\\" in name
                        or any(part in (".", "..") for part in p.parts)
                        or mode not in (0, stat.S_IFREG) or member.is_dir()
                        or name in seen or not re.fullmatch(
                            r"report\.json|stage-[0-9]+/(?:spec\.json|bundle\.json|patches/tensor-[0-9]+\.(?:npz|weightpatch\.json))",
                            name)):
                    raise ValueError("unsafe or unexpected ZIP member: " + name)
                seen.add(name)
                total += member.file_size
                if total > max_bytes:
                    raise ValueError("uncompressed archive exceeds limit")
                dst = root / p
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, dst.open("xb") as fd:
                    shutil.copyfileobj(src, fd)
            if "report.json" not in seen:
                raise ValueError("archive missing report")
        local.unlink()
        yield root


def checked_patch(folder, name):
    """Restrict bundle descriptors and their payloads to their own stage."""
    if not isinstance(name, str) or not re.fullmatch(r"patches/tensor-[0-9]+\.weightpatch\.json", name):
        raise ValueError("invalid stage patch path")
    path = folder / name
    if path.resolve().parent != (folder / "patches").resolve() or path.is_symlink():
        raise ValueError("patch escapes stage")
    descriptor = read_json(path)
    payload = descriptor["delta_compact"]["path"]
    if not isinstance(payload, str) or not re.fullmatch(r"tensor-[0-9]+\.npz", payload):
        raise ValueError("invalid patch payload path")
    data = path.parent / payload
    if data.is_symlink() or data.resolve().parent != path.parent.resolve():
        raise ValueError("payload escapes stage")
    return path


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
                if (not units or any(type(u) is not int or u < 0 for u in units)
                        or len(set(units)) != len(units) or set(units) & seen):
                    raise ValueError("invalid or reused unit allocation")
                seen.update(units)
                groups = bundle["groups"]
                if len(groups) != 1 or not groups[0]["patches"]:
                    raise ValueError("one nonempty group per native stage required")
                new = Path(tmp) / f"model-{i}"
                repair_patch.clone_model(current, new)
                session = repair_patch.PatchSession(current, new, {"max_modified_weights": limit-count})
                step = [session.apply(checked_patch(folder, name)) for name in groups[0]["patches"]]
                count += step[-1]["cumulative_coordinates"]
                fingerprint = repair_patch.model_id(new)
                if fingerprint != stage["model_sha256"] or count > limit:
                    raise ValueError("stage reconstruction mismatch")
                stats.append(dict(stage=i, fingerprint=fingerprint, patches=step))
                if current != source:
                    shutil.rmtree(current)
                current = new
            fingerprint = repair_patch.model_id(current)
            if (fingerprint != report["model_sha256"] or count != report["modified_coordinates"]
                    or sorted(seen) != sorted(report["allocated_units"])):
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
    p.add_argument("--archive-sha256", help="required for a ZIP archive")
    a = p.parse_args()
    if Path(a.archive).is_file():
        if Path(a.out).resolve() == Path(a.archive).resolve():
            raise ValueError("output must not replace the archive")
        with verified_archive(a.archive, a.archive_sha256) as extracted:
            print(replay(a.model, extracted, a.out), flush=True)
    else:
        if a.archive_sha256 is not None:
            raise ValueError("archive SHA256 applies to ZIP files only")
        print(replay(a.model, a.archive, a.out), flush=True)


if __name__ == "__main__":
    main()
