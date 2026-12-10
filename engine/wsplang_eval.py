"""Preregistered paired evaluation gates for WSP-Lang edit candidates.

This module runs the existing bench protocol against three already-served arms:
base, edit, and structural placebo. It controls stage order, seals, model identity,
and exact rollback after a failed confirmation. It never starts or reconfigures a model server.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROTOCOL = "wsplang-evaluation-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(data: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                  ensure_ascii=False).encode("utf-8")).hexdigest()


def _read_json(path: Path, what: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{what} does not exist: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {what} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be a JSON object: {path}")
    return data


def _resolve(value: str | Path, base: Path, root: Path) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path.resolve()
    local = (base / path).resolve()
    if local.exists():
        return local
    return (root / path).resolve()


def _suite_record(reference: str, root: Path, *, must_be_dev: bool = False,
                  must_be_single_use: bool = False) -> dict[str, Any]:
    from engine import wsplang_bench as bench

    suite = bench.resolve_suite(reference)
    name = str(suite.get("name", ""))
    if must_be_dev and not name.startswith("dev-"):
        raise ValueError(f"development stage requires a dev-* suite, got {name!r}")
    if must_be_dev and (suite.get("single_use") or suite.get("sealed_use")):
        raise ValueError(f"development stage requires a reusable dev suite, got {name!r}")
    if must_be_single_use and suite.get("single_use") is not True:
        raise ValueError(f"confirmation stage requires a single-use sealed suite, got {name!r}")
    if must_be_single_use and suite.get("sealed_use"):
        raise ValueError(f"sealed suite {name!r} already has a use record: {suite['sealed_use']}")
    if must_be_single_use:
        sealed_data_sha = suite.get("sealed_sha256")
        if not isinstance(sealed_data_sha, str) or len(sealed_data_sha) != 64:
            raise ValueError(f"single-use suite {name!r} lacks its sealed-data sha256")
        ledger = root / "lab" / "runs" / "sealed" / "usage" / f"{sealed_data_sha}.json"
        if ledger.exists():
            raise ValueError(f"sealed suite {name!r} already has a reservation/use ledger: {ledger}")
    return {"reference": str(reference), "name": name, "suite_sha": suite["sha256"],
            "single_use": bool(suite.get("single_use")), "sealed_use": suite.get("sealed_use") or "",
            "sealed_sha256": suite.get("sealed_sha256")}


def _candidate_batch(path: Path, root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    batch = _read_json(path, "probe candidate manifest")
    if batch.get("protocol") != "wsplang-candidates-v1":
        raise ValueError("candidate manifest needs protocol='wsplang-candidates-v1'")
    candidates = batch.get("candidates")
    if not isinstance(candidates, list) or not candidates or len(candidates) > 30:
        raise ValueError("candidate manifest must contain 1 to 30 candidates")
    seen: set[str] = set()
    prepared = []
    for item in candidates:
        if not isinstance(item, dict):
            raise ValueError("each candidate must be a JSON object")
        candidate_id = item.get("id")
        if not isinstance(candidate_id, str) or not candidate_id.strip() or candidate_id in seen:
            raise ValueError(f"invalid or duplicate candidate id: {candidate_id!r}")
        seen.add(candidate_id)
        for key in ("edit_manifest", "patch", "comparison"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"candidate {candidate_id} needs {key}=<path>")
        comparison = _resolve(item["comparison"], path.parent, root)
        if comparison.exists():
            raise ValueError(f"candidate comparison already exists; freeze before dev results: {comparison}")
        manifest_path = _resolve(item["edit_manifest"], path.parent, root)
        patch_path = _resolve(item["patch"], path.parent, root)
        manifest = _read_json(manifest_path, f"edit manifest for {candidate_id}")
        patch_obj = _read_json(patch_path, f"edit patch for {candidate_id}")
        if manifest.get("op") not in ("edit_column", "edit_neurons"):
            raise ValueError(f"candidate {candidate_id} has an unsupported edit manifest")
        paths = manifest.get("patches") or {}
        if _resolve(str(paths.get("edit", "")), manifest_path.parent, root) != patch_path:
            raise ValueError(f"candidate {candidate_id}: edit patch does not match its manifest")
        placebo_patch_path = _resolve(str(paths.get("placebo", "")), manifest_path.parent, root)
        placebo_patch_obj = _read_json(placebo_patch_path, f"placebo patch for {candidate_id}")
        if placebo_patch_obj.get("wsplang_patch_version") != "1.0":
            raise ValueError(f"candidate {candidate_id}: unsupported placebo patch version")
        if patch_obj.get("wsplang_patch_version") != "1.0":
            raise ValueError(f"candidate {candidate_id}: unsupported weight patch version")
        delta_paths = {}
        for label, obj, obj_path in (("edit", patch_obj, patch_path), ("placebo", placebo_patch_obj, placebo_patch_path)):
            delta = Path(str((obj.get("delta_compact") or {}).get("path", "")))
            if not delta.is_absolute():
                delta = (obj_path.parent / delta).resolve()
            if not delta.is_file() or _sha256(delta) != obj.get("delta_full_hash"):
                raise ValueError(f"candidate {candidate_id}: {label} patch delta missing or hash mismatch")
            delta_paths[label] = delta
        if (placebo_patch_obj.get("base_tensor_hash") != patch_obj.get("base_tensor_hash")
                or placebo_patch_obj.get("tensor_name") != patch_obj.get("tensor_name")):
            raise ValueError(f"candidate {candidate_id}: placebo patch is not on the edit patch's tensor base")
        program = manifest.get("program") or {}
        if not all(program.get(key) for key in ("program", "program_placebo", "npz", "npz_placebo")):
            raise ValueError(f"candidate {candidate_id}: edit manifest lacks reconstructible GGUF programs")
        program_paths = {key: _resolve(program[key], manifest_path.parent, root)
                         for key in ("program", "program_placebo", "npz", "npz_placebo")}
        if (program_paths["npz"] != delta_paths["edit"]
                or program_paths["npz_placebo"] != delta_paths["placebo"]):
            raise ValueError(f"candidate {candidate_id}: patch deltas do not match the edit programs")
        prepared.append({"id": candidate_id, "edit_manifest": str(manifest_path),
                         "edit_manifest_sha256": _sha256(manifest_path), "patch": str(patch_path),
                         "patch_sha256": _sha256(patch_path), "comparison": str(comparison),
                         "placebo_patch": str(placebo_patch_path), "placebo_patch_sha256": _sha256(placebo_patch_path),
                         "programs": {key: str(value) for key, value in program_paths.items()},
                         "program_hashes": {key: _sha256(value) for key, value in program_paths.items()},
                         "deltas": {key: {"path": str(value), "sha256": _sha256(value)}
                                    for key, value in delta_paths.items()},
                         "tensor": patch_obj.get("tensor_name"), "base_tensor_sha256": patch_obj.get("base_tensor_hash")})
    return batch, prepared


def _materialized_arm(candidate_id: str, arm: dict[str, Any], base_sha: str,
                      root: Path, bench) -> dict[str, str]:
    """Verify a materialized GGUF arm against its preregistered program and provenance."""
    result = {}
    for key in ("edit", "placebo"):
        model_path = Path(arm[f"{key}_model"])
        provenance_path = Path(arm[f"{key}_provenance"])
        if not model_path.is_file() or not provenance_path.is_file():
            raise ValueError(f"candidate {candidate_id}: {key} GGUF arm has not been materialized")
        model_sha = bench.sha_file(model_path)
        raw_prov = _read_json(provenance_path, f"{key} model provenance")
        normalized = bench.read_provenance(provenance_path)
        bench.check_provenance(normalized, {"model_sha": model_sha})
        if not bench.sha_match(normalized.get("base_sha"), base_sha):
            raise ValueError(f"candidate {candidate_id}: {key} provenance is not based on the frozen model")
        expected_program = Path(arm["programs"]["program" if key == "edit" else "program_placebo"]).resolve()
        if _resolve(raw_prov.get("program", ""), provenance_path.parent, root) != expected_program:
            raise ValueError(f"candidate {candidate_id}: {key} provenance uses a different edit program")
        delta_key = "npz" if key == "edit" else "npz_placebo"
        expected_delta = Path(arm["programs"][delta_key]).resolve()
        used_deltas = [_resolve(op.get("vec_file", ""), provenance_path.parent, root)
                       for op in (raw_prov.get("ops") or [])
                       if isinstance(op, dict) and op.get("vec_file")]
        if expected_delta not in used_deltas:
            raise ValueError(f"candidate {candidate_id}: {key} provenance uses a different sparse delta")
        expected_sha = arm.get(f"{key}_model_sha256")
        if expected_sha and expected_sha != model_sha:
            raise ValueError(f"candidate {candidate_id}: {key} GGUF changed after preregistration")
        expected_prov_sha = arm.get(f"{key}_provenance_sha256")
        if expected_prov_sha and expected_prov_sha != _sha256(provenance_path):
            raise ValueError(f"candidate {candidate_id}: {key} provenance changed after preregistration")
        result[f"{key}_model_sha256"] = model_sha
        result[f"{key}_provenance_sha256"] = _sha256(provenance_path)
    return result


def freeze_preregistration(candidate_manifest: Path, arm_manifest: Path, base_model: Path,
                           behavior: str, dev_suite: str, heldout_suite: str,
                           confirm_suite: str, out: Path, *, write: bool = True,
                           root: Path | None = None) -> dict[str, Any]:
    """Freeze candidate ids, model/provenance identities, suites, and a fixed promotion criterion.

    The output is create-only. Candidate comparison files must not exist yet. Commit this
    file before running development benchmarks to establish external timestamp evidence.
    """
    root = Path(root).resolve() if root else Path(__file__).resolve().parents[1]
    candidate_manifest, arm_manifest = Path(candidate_manifest).resolve(), Path(arm_manifest).resolve()
    base_model, out = Path(base_model).resolve(), Path(out).resolve()
    if not behavior.strip():
        raise ValueError("behavior must state the preregistered target")
    if not base_model.is_file():
        raise ValueError(f"base_model must be an existing model file (normally GGUF): {base_model}")
    if out.exists():
        raise FileExistsError(f"registration output already exists: {out}")

    batch, candidates = _candidate_batch(candidate_manifest, root)
    arms_doc = _read_json(arm_manifest, "candidate arm manifest")
    arms = arms_doc.get("candidates")
    if not isinstance(arms, dict):
        raise ValueError("arm manifest needs candidates: {candidate_id: {edit_model, edit_provenance, placebo_model, placebo_provenance}}")

    from engine import wsplang_bench as bench
    base_sha = bench.sha_file(base_model)
    prepared_arms = {}
    candidate_ids = {candidate["id"] for candidate in candidates}
    if set(arms) != candidate_ids:
        raise ValueError("arm manifest candidate ids must exactly match the frozen probe candidates")
    for candidate in candidates:
        candidate_id = candidate["id"]
        arm = arms[candidate_id]
        if not isinstance(arm, dict):
            raise ValueError(f"candidate {candidate_id}: arm entry must be a JSON object")
        entry = {}
        materialized = []
        source_manifest = _read_json(Path(candidate["edit_manifest"]), f"edit manifest for {candidate_id}")
        program = source_manifest.get("program") or {}
        for key, prog_key in (("edit", "program"), ("placebo", "program_placebo")):
            model_key, provenance_key = f"{key}_model", f"{key}_provenance"
            if (not isinstance(arm.get(model_key), str) or not arm[model_key].strip()
                    or not isinstance(arm.get(provenance_key), str) or not arm[provenance_key].strip()):
                raise ValueError(f"candidate {candidate_id}: arm manifest needs non-empty {model_key} and {provenance_key}")
            model_path = _resolve(arm.get(model_key, ""), arm_manifest.parent, root)
            provenance_path = _resolve(arm.get(provenance_key, ""), arm_manifest.parent, root)
            if not program.get(prog_key):
                raise ValueError(f"candidate {candidate_id}: probe manifest lacks {prog_key}")
            expected_program = _resolve(program[prog_key], Path(candidate["edit_manifest"]).parent, root)
            expected_delta = Path(candidate["programs"]["npz" if key == "edit" else "npz_placebo"])
            if expected_program != Path(candidate["programs"][prog_key]).resolve() or expected_delta.resolve() != Path(candidate["programs"]["npz" if key == "edit" else "npz_placebo"]).resolve():
                raise ValueError(f"candidate {candidate_id}: arm program paths differ from the frozen probe artifacts")
            exists_model, exists_prov = model_path.is_file(), provenance_path.is_file()
            if exists_model != exists_prov:
                raise ValueError(f"candidate {candidate_id}: {key} GGUF/provenance pair is incomplete")
            materialized.append(exists_model)
            entry[model_key] = str(model_path)
            entry[f"{key}_model_sha256"] = bench.sha_file(model_path) if exists_model else None
            entry[provenance_key] = str(provenance_path)
            entry[f"{key}_provenance_sha256"] = _sha256(provenance_path) if exists_prov else None
        entry.update({"patch": candidate["patch"], "patch_sha256": candidate["patch_sha256"],
                      "placebo_patch": candidate["placebo_patch"],
                      "placebo_patch_sha256": candidate["placebo_patch_sha256"],
                      "edit_manifest": candidate["edit_manifest"],
                      "edit_manifest_sha256": candidate["edit_manifest_sha256"],
                      "programs": candidate["programs"], "program_hashes": candidate["program_hashes"],
                      "deltas": candidate["deltas"],
                      "comparison": candidate["comparison"], "tensor": candidate["tensor"]})
        if any(materialized) and not all(materialized):
            raise ValueError(f"candidate {candidate_id}: materialize both edit and placebo GGUF arms before freezing")
        if all(materialized):
            _materialized_arm(candidate_id, entry, base_sha, root, bench)
        prepared_arms[candidate_id] = entry

    suites = {"dev": _suite_record(dev_suite, root, must_be_dev=True),
              "sealed_1": _suite_record(heldout_suite, root, must_be_single_use=True),
              "sealed_2": _suite_record(confirm_suite, root, must_be_single_use=True)}
    if suites["sealed_1"]["name"] != "sealed-1" or suites["sealed_2"]["name"] != "sealed-2":
        raise ValueError("promotion requires the independent sealed-1 and sealed-2 suites")
    if suites["sealed_1"]["suite_sha"] == suites["sealed_2"]["suite_sha"]:
        raise ValueError("heldout and confirmation suites must be independent and have different hashes")
    prereg = {"protocol": PROTOCOL, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "behavior": behavior.strip(), "candidate_manifest": str(candidate_manifest),
              "candidate_manifest_sha256": _sha256(candidate_manifest),
              "arm_manifest": str(arm_manifest), "arm_manifest_sha256": _sha256(arm_manifest),
              "base_model": str(base_model), "base_model_sha256": base_sha,
              "suites": suites, "criterion": {"verdict": "improves", "both_graders_p_lt": 0.05,
                                               "noise_band_multiple": 2, "placebo_must_not_gain": True,
                                               "preservation_required": True},
              "candidate_count": len(candidates), "candidate_ids": [c["id"] for c in candidates],
              "candidates": prepared_arms,
              "preregistration_note": "Commit this file before any dev comparison is generated."}
    prereg["registration_id"] = _canonical_sha(prereg)
    if write:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(prereg, stream, indent=1, ensure_ascii=False)
            stream.write("\n")
    return {"registration_id": prereg["registration_id"], "out": str(out) if write else None,
            "created": prereg["created"], "candidate_count": len(candidates),
            "candidate_ids": prereg["candidate_ids"], "suites": suites,
            "frozen": bool(write), "candidate_manifest_sha256": prereg["candidate_manifest_sha256"]}


def _verify_registration(path: Path, root: Path) -> tuple[dict[str, Any], str]:
    prereg = _read_json(path, "evaluation preregistration")
    if prereg.get("protocol") != PROTOCOL:
        raise ValueError(f"registration needs protocol={PROTOCOL!r}")
    claimed_id = prereg.get("registration_id")
    body = dict(prereg)
    body.pop("registration_id", None)
    if claimed_id != _canonical_sha(body):
        raise ValueError("evaluation preregistration content changed after freezing")
    if _sha256(Path(prereg["candidate_manifest"])) != prereg.get("candidate_manifest_sha256"):
        raise ValueError("candidate manifest changed after preregistration")
    if _sha256(Path(prereg["arm_manifest"])) != prereg.get("arm_manifest_sha256"):
        raise ValueError("arm manifest changed after preregistration")
    if _sha256(Path(prereg["base_model"])) != prereg.get("base_model_sha256"):
        raise ValueError("base model changed after preregistration")
    for candidate_id, arm in prereg.get("candidates", {}).items():
        for path_key, hash_key in (("patch", "patch_sha256"), ("placebo_patch", "placebo_patch_sha256"),
                                   ("edit_manifest", "edit_manifest_sha256"),
                                   ("edit_model", "edit_model_sha256"), ("edit_provenance", "edit_provenance_sha256"),
                                   ("placebo_model", "placebo_model_sha256"),
                                   ("placebo_provenance", "placebo_provenance_sha256")):
            artifact = Path(arm[path_key])
            expected_hash = arm.get(hash_key)
            if expected_hash is None:
                if path_key in ("edit_model", "edit_provenance", "placebo_model", "placebo_provenance"):
                    continue
                raise ValueError(f"candidate {candidate_id}: missing preregistered artifact hash: {artifact}")
            if not artifact.is_file() or _sha256(artifact) != expected_hash:
                raise ValueError(f"candidate {candidate_id}: preregistered artifact changed: {artifact}")
        for program_key, program_path in arm.get("programs", {}).items():
            artifact = Path(program_path)
            if not artifact.is_file() or _sha256(artifact) != arm["program_hashes"].get(program_key):
                raise ValueError(f"candidate {candidate_id}: preregistered edit program changed: {artifact}")
        for delta in arm.get("deltas", {}).values():
            artifact = Path(delta["path"])
            if not artifact.is_file() or _sha256(artifact) != delta["sha256"]:
                raise ValueError(f"candidate {candidate_id}: preregistered sparse delta changed: {artifact}")
    return prereg, claimed_id


def _check_served_model(port: int, expected_sha: str, label: str, bench) -> None:
    identity = bench.server_identity(int(port))
    if identity.get("model_sha") != expected_sha:
        raise ValueError(f"{label} server identity mismatch: expected {expected_sha}, got {identity.get('model_sha')}")


def _check_gate(comparison: dict[str, Any]) -> list[str]:
    reasons = []
    if comparison.get("relation") != "edit vs its base":
        reasons.append("comparison is not linked to the preregistered base model")
    if comparison.get("verdict") != "improves":
        reasons.append(f"comparison verdict is {comparison.get('verdict')!r}")
    if not comparison.get("placebo") or not isinstance(comparison.get("placebo_benchmarks"), dict):
        reasons.append("paired structural-placebo comparison is missing")
    preservation = comparison.get("preservation")
    if not isinstance(preservation, dict) or preservation.get("preserves") is not True:
        reasons.append("preservation battery did not pass")
    if not comparison.get("significant_up"):
        reasons.append("no benchmark passed both graders at the preregistered threshold")
    if not isinstance(comparison.get("band"), dict) or not comparison["band"]:
        reasons.append("measured development noise band is missing")
    return reasons


def _reservation_path(root: Path, sealed_data_sha: str) -> Path:
    return root / "lab" / "runs" / "sealed" / "usage" / f"{sealed_data_sha}.json"


def _reserve_seal(path: Path, registration_id: str, stage: str, suite: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"suite": suite["name"], "suite_sha": suite["suite_sha"],
              "registration_id": registration_id, "stage": stage, "status": "reserved",
              "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=1, ensure_ascii=False)
            stream.write("\n")
    except FileExistsError as exc:
        previous = _read_json(path, "sealed usage reservation")
        raise ValueError(f"single-use suite already reserved/spent: {previous}") from exc


def _finish_seal(path: Path, record: dict[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _session_patch_matches(session: Path, patch_path: Path, patch_sha: str) -> None:
    stack_path = session / "stack.json"
    stack = _read_json(stack_path, "patch session stack")
    applied = stack.get("applied") or []
    if not applied:
        raise ValueError("confirmation needs an applied patch in the supplied session")
    top = applied[-1]
    recorded_patch = top.get("patch")
    if not recorded_patch or Path(recorded_patch).resolve() != patch_path.resolve():
        raise ValueError("session top patch is not the preregistered candidate patch")
    if _sha256(patch_path) != patch_sha:
        raise ValueError("candidate patch changed after preregistration")
    if (top.get("exact_rollback") or {}).get("scheme") != "tree-sha256-v1":
        raise ValueError("candidate patch was not applied with exact=true; rollback cannot be proven")


def evaluate_candidate(registration: Path, candidate_id: str, stage: str, base_port: int | None,
                       edit_port: int | None, placebo_port: int | None, out: Path, *,
                       base2_port: int | None = None, rank_report: Path | None = None,
                       previous_gate: Path | None = None, session: Path | None = None,
                       execute: bool = True, root: Path | None = None,
                       manage_servers: bool = False, server_port: int | None = None,
                       server_binary: Path | None = None, server_launcher=None) -> dict[str, Any]:
    """Run one registered candidate's paired benchmark and write a promotion-gate report.

    Dev uses an independent base repeat to measure noise. Each single-use confirmation
    suite uses base/edit/placebo once and reuses the frozen dev noise band. A failed
    confirmation automatically performs and records exact rollback from `session`.
    When `manage_servers=True`, arms are launched sequentially on a single GPU/port and
    torn down cleanly after each arm.
    """
    from engine import wsplang_bench as bench
    from engine import wsplpatch as patch

    root = Path(root).resolve() if root else Path(__file__).resolve().parents[1]
    registration, out = Path(registration).resolve(), Path(out).resolve()
    prereg, registration_id = _verify_registration(registration, root)
    if candidate_id not in prereg["candidates"]:
        raise ValueError(f"candidate id is not in the preregistration: {candidate_id}")
    if stage not in ("dev", "sealed-1", "sealed-2"):
        raise ValueError("stage must be dev, sealed-1, or sealed-2")
    arm = prereg["candidates"][candidate_id]
    arm_identity = _materialized_arm(candidate_id, arm, prereg["base_model_sha256"], root, bench)
    is_sealed = stage.startswith("sealed-")
    if out.exists():
        raise FileExistsError(f"evaluation output already exists: {out}")

    if manage_servers:
        shared_port = int(server_port or base_port or 8095)
        base_port = int(base_port or shared_port)
        edit_port = int(edit_port or shared_port)
        placebo_port = int(placebo_port or shared_port)
        if stage == "dev" and base2_port is None:
            base2_port = int(shared_port)
    else:
        if base_port is None or edit_port is None or placebo_port is None:
            raise ValueError("evaluate_candidate requires base_port, edit_port, placebo_port (or manage_servers=true)")

    selected_report = None
    dev_comparison = None
    if stage == "dev":
        if base2_port is None:
            raise ValueError("dev stage requires base2_port for the measured noise band")
        suite_record = prereg["suites"]["dev"]
        if Path(arm["comparison"]).exists():
            raise FileExistsError(f"dev comparison already exists: {arm['comparison']}")
    elif stage == "sealed-1":
        if base2_port is not None:
            raise ValueError("single-use sealed evaluation must not repeat the base arm")
        if not rank_report:
            raise ValueError("sealed-1 requires the development rank_report")
        selected_report = _read_json(Path(rank_report).resolve(), "candidate rank report")
        selected = selected_report.get("selected") or {}
        if selected.get("id") != candidate_id or selected.get("eligible") is not True:
            raise ValueError("sealed-1 is allowed only for the eligible candidate selected by the dev ranking")
        if (selected_report.get("manifest_sha256") != prereg.get("candidate_manifest_sha256")
                or selected.get("patch_sha256") != arm.get("patch_sha256")
                or selected_report.get("base_model_sha") != prereg.get("base_model_sha256")):
            raise ValueError("rank report does not match the frozen candidate manifest and patch")
        comparison_path = Path(selected.get("comparison", "")).resolve()
        if not comparison_path.is_file() or _sha256(comparison_path) != selected.get("comparison_sha256"):
            raise ValueError("selected dev comparison is missing or differs from the rank report")
        dev_comparison = _read_json(comparison_path, "selected dev comparison")
        if (dev_comparison.get("arm_model_sha_full") != arm_identity["edit_model_sha256"]
                or dev_comparison.get("placebo_model_sha_full") != arm_identity["placebo_model_sha256"]
                or dev_comparison.get("base_model_sha_full") != prereg["base_model_sha256"]):
            raise ValueError("ranked development comparison was measured on different model files")
        suite_record = prereg["suites"]["sealed_1"]
    else:
        if base2_port is not None:
            raise ValueError("single-use sealed evaluation must not repeat the base arm")
        if not rank_report or not previous_gate:
            raise ValueError("sealed-2 requires rank_report and a passing sealed-1 gate")
        selected_report = _read_json(Path(rank_report).resolve(), "candidate rank report")
        selected = selected_report.get("selected") or {}
        if selected.get("id") != candidate_id or selected.get("eligible") is not True:
            raise ValueError("sealed-2 candidate differs from the eligible dev selection")
        if (selected_report.get("manifest_sha256") != prereg.get("candidate_manifest_sha256")
                or selected.get("patch_sha256") != arm.get("patch_sha256")
                or selected_report.get("base_model_sha") != prereg.get("base_model_sha256")):
            raise ValueError("rank report does not match the frozen candidate manifest and patch")
        previous = _read_json(Path(previous_gate).resolve(), "sealed-1 gate")
        if (previous.get("stage") != "sealed-1" or previous.get("candidate_id") != candidate_id
                or previous.get("passed") is not True or previous.get("registration_id") != registration_id
                or previous.get("registration_sha256") != _sha256(registration)
                or previous.get("suite_sha") != prereg["suites"]["sealed_1"]["suite_sha"]):
            raise ValueError("sealed-2 requires a passing sealed-1 gate for this candidate")
        previous_path = Path(previous_gate).resolve()
        previous_ledger = _read_json(
            _reservation_path(root, prereg["suites"]["sealed_1"]["sealed_sha256"]),
            "sealed-1 usage ledger")
        if (previous_ledger.get("status") != "spent"
                or previous_ledger.get("registration_id") != registration_id
                or previous_ledger.get("stage") != "sealed-1"
                or Path(previous_ledger.get("gate", "")).resolve() != previous_path
                or previous_ledger.get("gate_sha256") != _sha256(previous_path)):
            raise ValueError("sealed-1 usage ledger does not certify the supplied passing gate")
        prev_compare = Path(previous.get("comparison", "")).resolve()
        if not prev_compare.is_file() or _sha256(prev_compare) != previous.get("comparison_sha256"):
            raise ValueError("sealed-1 comparison is missing or differs from its gate report")
        comparison_path = Path(selected.get("comparison", "")).resolve()
        if not comparison_path.is_file() or _sha256(comparison_path) != selected.get("comparison_sha256"):
            raise ValueError("selected dev comparison is missing or differs from the rank report")
        dev_comparison = _read_json(comparison_path, "selected dev comparison")
        if (dev_comparison.get("arm_model_sha_full") != arm_identity["edit_model_sha256"]
                or dev_comparison.get("placebo_model_sha_full") != arm_identity["placebo_model_sha256"]
                or dev_comparison.get("base_model_sha_full") != prereg["base_model_sha256"]):
            raise ValueError("ranked development comparison was measured on different model files")
        suite_record = prereg["suites"]["sealed_2"]

    suite = bench.resolve_suite(suite_record["reference"])
    if suite.get("sha256") != suite_record["suite_sha"]:
        raise ValueError(f"suite digest changed since preregistration: {suite_record['name']}")
    if is_sealed and (not suite.get("single_use") or suite.get("sealed_use")):
        raise ValueError(f"sealed suite is not available for this registered run: {suite_record['name']}")

    if not manage_servers:
        _check_served_model(base_port, prereg["base_model_sha256"], "base", bench)
        _check_served_model(edit_port, arm_identity["edit_model_sha256"], "edit", bench)
        _check_served_model(placebo_port, arm_identity["placebo_model_sha256"], "placebo", bench)
        if base2_port is not None:
            _check_served_model(base2_port, prereg["base_model_sha256"], "base repeat", bench)

    session = Path(session).resolve() if session else None
    if is_sealed:
        if session is None:
            raise ValueError("sealed confirmation requires session=<dir> for automatic exact rollback on failure")
        _session_patch_matches(session, Path(arm["patch"]), arm["patch_sha256"])
        dev_band = (dev_comparison or {}).get("band")
        if not isinstance(dev_band, dict) or not dev_band:
            raise ValueError("sealed confirmation requires the measured dev noise band")
    else:
        dev_band = None

    if not execute:
        return {"registration_id": registration_id, "candidate_id": candidate_id, "stage": stage,
                "suite": suite_record["name"], "suite_sha": suite_record["suite_sha"],
                "manage_servers": bool(manage_servers),
                "ports": {"base": int(base_port), "edit": int(edit_port), "placebo": int(placebo_port),
                          "base2": int(base2_port) if base2_port is not None else None},
                "would_execute": True, "executed": False}

    reservation = None
    ledger_path = None
    out.mkdir(parents=True, exist_ok=False)
    if is_sealed:
        ledger_path = _reservation_path(root, suite_record["sealed_sha256"])
        reservation = {"suite": suite_record["name"], "suite_sha": suite_record["suite_sha"],
                       "registration_id": registration_id, "candidate_id": candidate_id,
                       "stage": stage, "status": "reserved",
                       "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _reserve_seal(ledger_path, registration_id, stage, suite_record)

    def _run_arm(key: str, model_file: Path, expected_sha: str, port: int,
                 provenance_file: Path | None, use_sealed: str | None) -> dict[str, Any]:
        if manage_servers:
            from engine.wsplang_servers import ManagedLlamaServer
            with ManagedLlamaServer(model_file, int(port), binary=server_binary, launcher=server_launcher):
                _check_served_model(int(port), expected_sha, key, bench)
                return bench.bench_run(
                    suite, port=int(port), arm=f"{candidate_id}-{stage}-{key}",
                    out=out / f"{key}.json", work_dir=out / f"{key}_work",
                    provenance=provenance_file, use_id=use_sealed, sealed_reservation=use_sealed,
                )
        return bench.bench_run(
            suite, port=int(port), arm=f"{candidate_id}-{stage}-{key}",
            out=out / f"{key}.json", work_dir=out / f"{key}_work",
            provenance=provenance_file, use_id=use_sealed, sealed_reservation=use_sealed,
        )

    runs = {}
    rollback = None
    try:
        sealed_id = registration_id if is_sealed else None
        runs["base"] = _run_arm("base", Path(prereg["base_model"]), prereg["base_model_sha256"],
                                int(base_port), None, sealed_id)
        runs["edit"] = _run_arm("edit", Path(arm["edit_model"]), arm_identity["edit_model_sha256"],
                                int(edit_port), Path(arm["edit_provenance"]), sealed_id)
        runs["placebo"] = _run_arm("placebo", Path(arm["placebo_model"]), arm_identity["placebo_model_sha256"],
                                   int(placebo_port), Path(arm["placebo_provenance"]), sealed_id)
        if base2_port is not None:
            runs["base2"] = _run_arm("base2", Path(prereg["base_model"]), prereg["base_model_sha256"],
                                     int(base2_port), None, None)
            band = bench.noise_band(runs["base"], runs["base2"])
        else:
            band = dev_band
        comparison = bench.bench_compare(runs["base"], runs["edit"], placebo=runs["placebo"], band=band)
        reasons = _check_gate(comparison)
        passed = not reasons

        comparison_out = Path(arm["comparison"]) if stage == "dev" else out / "comparison.json"
        comparison_out.parent.mkdir(parents=True, exist_ok=True)
        with comparison_out.open("x", encoding="utf-8") as stream:
            json.dump(comparison, stream, indent=1, ensure_ascii=False)
            stream.write("\n")
        gate = {"protocol": PROTOCOL, "registration_id": registration_id,
                "registration_sha256": _sha256(registration), "candidate_id": candidate_id,
                "stage": stage, "suite": suite_record["name"], "suite_sha": suite_record["suite_sha"],
                "passed": passed, "reasons": reasons, "comparison": str(comparison_out.resolve()),
                "comparison_sha256": _sha256(comparison_out),
                "runs": {key: str((out / f"{key}.json").resolve()) for key in runs},
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "rollback": None}
        if is_sealed and not passed:
            gate["rollback"] = patch.PatchManager(session).rollback_last_verified()
            rollback = gate["rollback"]
        with (out / "gate.json").open("x", encoding="utf-8") as stream:
            json.dump(gate, stream, indent=1, ensure_ascii=False)
            stream.write("\n")
        if ledger_path:
            reservation.update({"status": "spent" if passed else "spent_failed_gate",
                                "gate": str((out / "gate.json").resolve()),
                                "gate_sha256": _sha256(out / "gate.json"),
                                "comparison_sha256": gate["comparison_sha256"],
                                "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            _finish_seal(ledger_path, reservation)
        return gate
    except Exception as exc:
        if is_sealed and session is not None and rollback is None:
            try:
                rollback = patch.PatchManager(session).rollback_last_verified()
            except Exception as rollback_exc:
                rollback = {"exact": False, "error": str(rollback_exc)}
        failure = {"protocol": PROTOCOL, "registration_id": registration_id,
                   "candidate_id": candidate_id, "stage": stage, "suite": suite_record["name"],
                   "suite_sha": suite_record["suite_sha"], "passed": False,
                   "reasons": [f"evaluation execution failed: {exc}"], "runs":
                   {key: str(out / f"{key}.json") for key in runs}, "rollback": rollback,
                   "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        failure_path = out / "gate.json"
        if out.exists() and not failure_path.exists():
            failure_path.write_text(json.dumps(failure, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        if ledger_path and reservation is not None:
            reservation.update({"status": "spent_partial", "gate": str(failure_path.resolve()),
                                "gate_sha256": _sha256(failure_path) if failure_path.is_file() else None,
                                "error": str(exc), "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            _finish_seal(ledger_path, reservation)
        raise
