"""Materialize probe candidate edit/placebo GGUF arms and emit arms.json for freeze_evaluation.

Closes the gap between `step probe_columns` (sparse SafeTensors/GGUF programs) and
`step freeze_evaluation` (which requires materialized or frozen GGUF arms and wsp_edit
provenance manifests). Never overwrites the base GGUF or an existing output directory.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any


MATERIALIZE_PROTOCOL = "wsplang-materialize-v1"
ARMS_PROTOCOL = "wsplang-arms-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(value: str | Path, base: Path, root: Path) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path.resolve()
    local = (base / path).resolve()
    if local.exists():
        return local
    return (root / path).resolve()


def _read_json(path: Path, what: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{what} does not exist: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {what} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{what} must contain a JSON object: {path}")
    return data


def _validate_candidates(manifest_path: Path, root: Path, ids: list[str] | None,
                         limit: int | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = _read_json(manifest_path, "candidate manifest")
    if manifest.get("protocol") != "wsplang-candidates-v1":
        raise ValueError("candidate manifest needs protocol='wsplang-candidates-v1'")
    raw = manifest.get("candidates")
    if not isinstance(raw, list) or not raw or len(raw) > 30:
        raise ValueError("candidate manifest must contain 1 to 30 candidates")

    by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each candidate must be a JSON object")
        cid = item.get("id")
        if not isinstance(cid, str) or not cid.strip() or cid in by_id:
            raise ValueError(f"invalid or duplicate candidate id: {cid!r}")
        cid = cid.strip()
        by_id[cid] = item
        ordered.append(item)

    if ids:
        missing = [cid for cid in ids if cid not in by_id]
        if missing:
            raise ValueError(f"requested candidate ids not in manifest: {missing}")
        selected_raw = [by_id[cid] for cid in ids]
    else:
        selected_raw = ordered

    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        selected_raw = selected_raw[:limit]

    prepared: list[dict[str, Any]] = []
    for item in selected_raw:
        cid = item["id"].strip()
        manifest_file = _resolve(str(item.get("edit_manifest", "")), manifest_path.parent, root)
        edit_manifest = _read_json(manifest_file, f"edit manifest for {cid}")
        if edit_manifest.get("op") not in ("edit_column", "edit_neurons"):
            raise ValueError(f"candidate {cid}: unsupported edit manifest op {edit_manifest.get('op')!r}")
        program = edit_manifest.get("program") or {}
        for key in ("program", "program_placebo", "npz", "npz_placebo"):
            if not program.get(key):
                raise ValueError(f"candidate {cid}: edit manifest lacks {key} (GGUF tensor mapping required)")
        prog_paths = {key: _resolve(program[key], manifest_file.parent, root)
                      for key in ("program", "program_placebo", "npz", "npz_placebo")}
        for key, path in prog_paths.items():
            if not path.is_file():
                raise ValueError(f"candidate {cid}: missing {key} artifact: {path}")

        patches = edit_manifest.get("patches") or {}
        for label, npz_key in (("edit", "npz"), ("placebo", "npz_placebo")):
            patch_path = _resolve(str(patches.get(label, "")), manifest_file.parent, root)
            patch_doc = _read_json(patch_path, f"{label} patch for {cid}")
            if _sha256(prog_paths[npz_key]) != patch_doc.get("delta_full_hash"):
                raise ValueError(f"candidate {cid}: {label} delta sha256 mismatch")

        prepared.append({
            "id": cid,
            "raw": item,
            "edit_manifest": manifest_file,
            "program_edit": prog_paths["program"],
            "program_placebo": prog_paths["program_placebo"],
            "npz_edit": prog_paths["npz"],
            "npz_placebo": prog_paths["npz_placebo"],
        })
    return manifest, prepared


def materialize_candidates(candidate_manifest: Path, base_gguf: Path, out: Path, *,
                           ids: list[str] | None = None, limit: int | None = None,
                           write: bool = True, root: Path | None = None) -> dict[str, Any]:
    """Materialize edit and structural-placebo GGUFs for probe candidates via wsp.py.

    Writes `<out>/<candidate_id>/{edit,edit_placebo}.gguf` plus their `.manifest.json`
    provenance files and `<out>/arms.json` directly consumable by `freeze_evaluation`.
    """
    from engine import wsplang_bench as bench

    root = Path(root).resolve() if root else Path(__file__).resolve().parents[1]
    manifest_path = Path(candidate_manifest).resolve()
    base_path = Path(base_gguf).resolve()
    out_dir = Path(out).resolve()

    if not base_path.is_file() or base_path.suffix.lower() != ".gguf":
        raise ValueError(f"materialize_candidates requires an existing .gguf base model: {base_path}")
    if out_dir == base_path or out_dir == base_path.parent:
        raise ValueError("materialize_candidates out= must be a dedicated new directory")
    if write and out_dir.exists():
        raise FileExistsError(f"materialize_candidates output already exists: {out_dir}")

    manifest_doc, selected = _validate_candidates(manifest_path, root, ids, limit)
    planned = {
        c["id"]: {
            "edit_model": str(out_dir / c["id"] / "edit.gguf"),
            "edit_provenance": str(out_dir / c["id"] / "edit.gguf.manifest.json"),
            "placebo_model": str(out_dir / c["id"] / "edit_placebo.gguf"),
            "placebo_provenance": str(out_dir / c["id"] / "edit_placebo.gguf.manifest.json"),
        }
        for c in selected
    }
    if not write:
        return {
            "protocol": MATERIALIZE_PROTOCOL,
            "materialized": False,
            "base_model": str(base_path),
            "candidate_manifest": str(manifest_path),
            "candidate_count": len(selected),
            "candidate_ids": [c["id"] for c in selected],
            "out": str(out_dir),
            "arms_manifest": None,
            "planned_arms": planned,
        }

    import wsp

    base_sha = bench.sha_file(base_path)
    out_dir.mkdir(parents=True, exist_ok=False)
    arms_candidates: dict[str, dict[str, Any]] = {}
    try:
        for cand in selected:
            cid = cand["id"]
            cdir = out_dir / cid
            cdir.mkdir(parents=True, exist_ok=False)
            arm_entry: dict[str, Any] = {}
            for kind, prog_key in (("edit", "program_edit"), ("placebo", "program_placebo")):
                gguf_out = cdir / f"{'edit' if kind == 'edit' else 'edit_placebo'}.gguf"
                wsp.cmd_edit(SimpleNamespace(gguf=str(base_path), prog=str(cand[prog_key]), out=str(gguf_out)))
                prov_path = Path(str(gguf_out) + ".manifest.json")
                if not gguf_out.is_file() or not prov_path.is_file():
                    raise RuntimeError(f"wsp.cmd_edit did not emit expected artifacts for {cid}/{kind}")
                arm_entry[f"{kind}_model"] = str(gguf_out.resolve())
                arm_entry[f"{kind}_provenance"] = str(prov_path.resolve())
                arm_entry[f"{kind}_model_sha256"] = bench.sha_file(gguf_out)
            arms_candidates[cid] = arm_entry
    finally:
        if hasattr(wsp, "close_readers"):
            wsp.close_readers()

    effective_manifest = manifest_path
    if len(selected) < len(manifest_doc["candidates"]):
        subset_doc = dict(manifest_doc)
        subset_doc["candidates"] = [
            {
                **c["raw"],
                "edit_manifest": str(c["edit_manifest"]),
                "patch": str(_resolve(str(c["raw"]["patch"]), manifest_path.parent, root)),
                "comparison": str(_resolve(str(c["raw"]["comparison"]), manifest_path.parent, root)),
            }
            for c in selected
        ]
        effective_manifest = out_dir / "candidates_subset.json"
        effective_manifest.write_text(json.dumps(subset_doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    arms_doc = {
        "protocol": ARMS_PROTOCOL,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": str(base_path),
        "base_model_sha256": base_sha,
        "candidate_manifest": str(effective_manifest),
        "candidate_manifest_sha256": _sha256(effective_manifest),
        "candidates": {
            cid: {
                "edit_model": entry["edit_model"],
                "edit_provenance": entry["edit_provenance"],
                "placebo_model": entry["placebo_model"],
                "placebo_provenance": entry["placebo_provenance"],
            }
            for cid, entry in arms_candidates.items()
        },
    }
    arms_path = out_dir / "arms.json"
    arms_path.write_text(json.dumps(arms_doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "protocol": MATERIALIZE_PROTOCOL,
        "materialized": True,
        "base_model": str(base_path),
        "base_model_sha256": base_sha,
        "candidate_manifest": str(effective_manifest),
        "arms_manifest": str(arms_path),
        "candidate_count": len(selected),
        "candidate_ids": [c["id"] for c in selected],
        "out": str(out_dir),
        "candidates": arms_candidates,
    }


def export_patch_gguf(patch_path: Path, base_gguf: Path, out: Path, *,
                      write: bool = True, root: Path | None = None) -> dict[str, Any]:
    """Export any standalone or composed v1.0 .weightpatch.json directly to a new GGUF via wsp.py."""
    from engine import column_edit as ce
    from engine import wsplang_bench as bench

    patch_file = Path(patch_path).resolve()
    base_path = Path(base_gguf).resolve()
    out_dir = Path(out).resolve()

    if not base_path.is_file() or base_path.suffix.lower() != ".gguf":
        raise ValueError(f"export_patch_gguf requires an existing .gguf base model: {base_path}")
    if out_dir == base_path or out_dir == base_path.parent:
        raise ValueError("export_patch_gguf out= must be a dedicated new directory")
    if write and out_dir.exists():
        raise FileExistsError(f"export_patch_gguf output already exists: {out_dir}")

    patch_doc = _read_json(patch_file, "weight patch")
    if patch_doc.get("wsplang_patch_version") != "1.0":
        raise ValueError(f"export_patch_gguf requires v1.0 patch, got {patch_doc.get('wsplang_patch_version')!r}")
    delta_info = patch_doc.get("delta_compact") or {}
    npz_path = Path(str(delta_info.get("path", "")))
    if not npz_path.is_absolute():
        npz_path = (patch_file.parent / npz_path).resolve()
    if not npz_path.is_file() or _sha256(npz_path) != patch_doc.get("delta_full_hash"):
        raise ValueError(f"export_patch_gguf: delta missing or hash mismatch: {npz_path}")

    tensor_name = str(patch_doc.get("tensor_name", ""))
    gguf_tensor = ce.gguf_name(tensor_name)
    gguf_out = out_dir / "edit.gguf"
    prov_out = Path(str(gguf_out) + ".manifest.json")
    prog_out = out_dir / "edit.json"

    if not write:
        return {
            "protocol": MATERIALIZE_PROTOCOL,
            "mode": "patch",
            "materialized": False,
            "patch": str(patch_file),
            "tensor": tensor_name,
            "gguf_tensor": gguf_tensor,
            "base_model": str(base_path),
            "out": str(out_dir),
            "gguf_out": str(gguf_out),
            "provenance_out": str(prov_out),
        }

    import wsp

    base_sha = bench.sha_file(base_path)
    out_dir.mkdir(parents=True, exist_ok=False)
    prog_doc = {
        "out": str(gguf_out),
        "ops": [{
            "type": "add-cols-vectors",
            "tensor": gguf_tensor,
            "vec_file": str(npz_path.resolve()),
            "key": delta_info.get("key", "vec_0"),
            "cols_key": delta_info.get("cols_key", "cols_0"),
            "scale": 1.0,
        }],
    }
    prog_out.write_text(json.dumps(prog_doc, indent=2), encoding="utf-8")
    try:
        wsp.cmd_edit(SimpleNamespace(gguf=str(base_path), prog=str(prog_out), out=str(gguf_out)))
    finally:
        if hasattr(wsp, "close_readers"):
            wsp.close_readers()

    if not gguf_out.is_file() or not prov_out.is_file():
        raise RuntimeError(f"wsp.cmd_edit did not emit expected artifacts in {out_dir}")
    return {
        "protocol": MATERIALIZE_PROTOCOL,
        "mode": "patch",
        "materialized": True,
        "patch": str(patch_file),
        "tensor": tensor_name,
        "gguf_tensor": gguf_tensor,
        "base_model": str(base_path),
        "base_model_sha256": base_sha,
        "out": str(out_dir),
        "program_out": str(prog_out),
        "gguf_out": str(gguf_out),
        "gguf_sha256": bench.sha_file(gguf_out),
        "provenance_out": str(prov_out),
    }
