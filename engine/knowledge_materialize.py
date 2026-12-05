"""Rebuild one source-bound knowledge bundle from its immutable HF base.

The requested batch set is declarative, not an incremental subtraction.
The output is a native SafeTensors candidate, not behavioral certification.
"""
import json
from pathlib import Path
import re
import shutil
import tempfile

from engine.repair_patch import hf_dir, model_id
from engine.wsplpatch import sha256_file

STATE_FILE = "knowledge_state.json"


def preflight(base, delta, out, active_batches):
    base, delta, out = (Path(p).resolve() for p in (base, delta, out))
    if not base.is_dir() or not hf_dir(base):
        raise ValueError("local HF SafeTensors base required")
    if (base / STATE_FILE).exists():
        raise ValueError("use the immutable base, not a materialized candidate")
    if any(p.is_dir() for p in base.iterdir()):
        raise ValueError("only flat HF checkpoint directories are supported")
    if not delta.is_dir():
        raise ValueError("local delta bundle directory required")
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if any(out == p or p in out.parents for p in (base, delta)):
        raise ValueError("output must be outside inputs")
    manifest = delta / "knowledge_deltas.json"
    manifest_sha = sha256_file(manifest)
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    if sha256_file(manifest) != manifest_sha:
        raise ValueError("manifest changed during read")
    expected = doc.get("base_sha256")
    if doc.get("version") != "1.0" or not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("source-bound version 1.0 knowledge manifest required")
    if model_id(base) != expected:
        raise ValueError("base fingerprint mismatch")
    filename = doc["deltas_file"]
    if not isinstance(filename, str) or Path(filename).name != filename or filename in ("", ".", ".."):
        raise ValueError("invalid delta filename")
    payload = delta / filename
    if payload.resolve().parent != delta:
        raise ValueError("delta payload outside bundle")
    payload_sha = sha256_file(payload)
    if payload_sha != doc.get("deltas_sha256"):
        raise ValueError("delta fingerprint mismatch")
    ids = [b["batch_id"] for b in doc["batches"]]
    if not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("invalid manifest batches")
    if not isinstance(active_batches, (list, tuple)) or any(not isinstance(i, str) for i in active_batches):
        raise ValueError("explicit list of active batches required")
    if len(set(active_batches)) != len(active_batches):
        raise ValueError("duplicate active batch")
    if not set(active_batches).issubset(ids):
        raise ValueError("unknown active batch")
    # Manifest order is canonical; caller ordering cannot change the sum.
    active = [i for i in ids if i in active_batches]
    return base, delta, out, manifest, payload, {
        "version": 1,
        "base_sha256": expected,
        "manifest_sha256": manifest_sha,
        "deltas_sha256": payload_sha,
        "active_batches": active,
        "behavior_certified": False,
    }


def preview_knowledge_budget(base, delta, out, *, active_batches, max_relative_weight_delta):
    """Check proposed canonical weights without creating the candidate directory."""
    from engine.knowledge_weight_budget import preview_weight_budget, validate_relative_cap

    cap = validate_relative_cap(max_relative_weight_delta)
    base, delta, out, manifest, payload, state = preflight(base, delta, out, active_batches)
    report = preview_weight_budget(base, json.loads(manifest.read_text(encoding="utf-8")),
                                   payload, state["active_batches"], cap)
    if (model_id(base) != state["base_sha256"]
            or sha256_file(manifest) != state["manifest_sha256"]
            or sha256_file(payload) != state["deltas_sha256"]):
        raise RuntimeError("materialization input changed during preview")
    return dict(state, weight_budget=report, written_to_disk=False)


def materialize_knowledge(base, delta, out, *, active_batches, max_relative_weight_delta=None):
    """Materialize a fresh candidate from the base; empty selection copies it exactly."""
    from engine.nullspace_write import apply_knowledge_delta
    from engine.knowledge_weight_budget import audit_weight_budget, validate_relative_cap

    cap = None if max_relative_weight_delta is None else validate_relative_cap(max_relative_weight_delta)
    base, delta, out, manifest, payload, state = preflight(base, delta, out, active_batches)
    if cap is not None:
        from engine.knowledge_weight_budget import preview_weight_budget
        preview = preview_weight_budget(base, json.loads(manifest.read_text(encoding="utf-8")),
                                        payload, state["active_batches"], cap)
        if (model_id(base) != state["base_sha256"]
                or sha256_file(manifest) != state["manifest_sha256"]
                or sha256_file(payload) != state["deltas_sha256"]):
            raise RuntimeError("materialization input changed during preview")
        if not preview["passed"]:
            failed = [name for name, result in preview["matrices"].items() if not result["passed"]]
            raise ValueError(f"actual stored weight budget exceeded (preview): {', '.join(failed)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".knowledge-materialize-", dir=out.parent) as tmp:
        stage = Path(tmp) / "model"
        if state["active_batches"]:
            apply_knowledge_delta(base, delta, stage, batch_ids=state["active_batches"])
            # This internal report contains temporary paths; the state below is authoritative.
            (stage / "apply_knowledge_delta_report.json").unlink()
        else:
            stage.mkdir()
            for item in base.iterdir():
                if item.is_file():
                    shutil.copy2(item, stage / item.name)
        if cap is not None:
            audit = audit_weight_budget(base, stage, json.loads(manifest.read_text(encoding="utf-8")), cap)
            if not audit["passed"]:
                failed = [name for name, result in audit["matrices"].items() if not result["passed"]]
                raise ValueError(f"actual stored weight budget exceeded: {', '.join(failed)}")
            state["weight_budget"] = audit
        if (model_id(base) != state["base_sha256"]
                or sha256_file(manifest) != state["manifest_sha256"]
                or sha256_file(payload) != state["deltas_sha256"]):
            raise RuntimeError("materialization input changed")
        state["candidate_sha256"] = model_id(stage)
        if not state["active_batches"] and state["candidate_sha256"] != state["base_sha256"]:
            raise RuntimeError("empty selection failed exact base restoration")
        state["written_to_disk"] = True
        (stage / STATE_FILE).write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if out.exists():
            raise FileExistsError(f"output already exists: {out}")
        stage.rename(out)
    return state
