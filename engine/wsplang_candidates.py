"""Rank pre-registered WSP-Lang edit candidates using development comparisons only.

The input is a JSON manifest containing candidate ids, `bench_compare` reports, and
reconstructible `.weightpatch.json` files. This module never opens a sealed suite or
writes model weights. The selected candidate still needs independent confirmation.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(value: str, manifest_dir: Path, root: Path) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path.resolve()
    for base in (manifest_dir, root):
        candidate = (base / path).resolve()
        if candidate.exists():
            return candidate
    return (root / path).resolve()


def _read_json(path: Path, what: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{what} does not exist or is not a file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {what} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{what} must contain a JSON object: {path}")
    return data


def _patch_info(path: Path) -> dict[str, Any]:
    patch = _read_json(path, "candidate patch")
    if patch.get("wsplang_patch_version") != "1.0":
        raise ValueError(f"unsupported patch version in {path}")
    delta = patch.get("delta_compact") or {}
    delta_path = Path(str(delta.get("path", "")))
    if not delta_path.is_absolute():
        delta_path = (path.parent / delta_path).resolve()
    if not delta_path.is_file():
        raise ValueError(f"candidate patch delta does not exist: {delta_path}")
    actual = _sha256(delta_path)
    if actual != patch.get("delta_full_hash"):
        raise ValueError(f"candidate patch delta hash mismatch: {delta_path}")
    if not patch.get("base_tensor_hash") or not patch.get("tensor_name"):
        raise ValueError(f"candidate patch lacks base tensor identity: {path}")
    return {"patch": str(path), "patch_sha256": _sha256(path), "delta": str(delta_path),
            "delta_sha256": actual, "tensor": patch["tensor_name"],
            "base_tensor_hash": patch["base_tensor_hash"]}


def load_manifest(manifest_path: Path, root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate all referenced artifacts and the shared development protocol."""
    manifest_path = Path(manifest_path).resolve()
    manifest = _read_json(manifest_path, "candidate manifest")
    if manifest.get("protocol") != "wsplang-candidates-v1":
        raise ValueError("candidate manifest needs protocol='wsplang-candidates-v1'")
    raw = manifest.get("candidates")
    if not isinstance(raw, list) or not raw:
        raise ValueError("candidate manifest needs a non-empty candidates list")
    if len(raw) > 30:
        raise ValueError("candidate manifest is limited to 30 pre-registered candidates")

    seen: set[str] = set()
    prepared: list[dict[str, Any]] = []
    shared_base = None
    shared_suite = None
    shared_suite_sha = None
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each candidate must be a JSON object")
        candidate_id = item.get("id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("each candidate needs a non-empty string id")
        candidate_id = candidate_id.strip()
        if candidate_id in seen:
            raise ValueError(f"duplicate candidate id: {candidate_id}")
        seen.add(candidate_id)
        unknown = set(item) - {"id", "comparison", "patch", "edit_manifest", "notes"}
        if unknown:
            raise ValueError(f"candidate {candidate_id}: unsupported fields {sorted(unknown)}")
        for key in ("comparison", "patch", "edit_manifest"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"candidate {candidate_id} needs {key}=<path>")

        comparison_path = _resolve(item["comparison"], manifest_path.parent, root)
        comparison = _read_json(comparison_path, f"comparison for {candidate_id}")
        suite = comparison.get("suite")
        suite_sha = comparison.get("suite_sha")
        base_suite_sha = comparison.get("base_suite_sha")
        arm_suite_sha = comparison.get("arm_suite_sha")
        base_sha = comparison.get("base_model_sha_full")
        arm_sha = comparison.get("arm_model_sha_full")
        if not isinstance(suite, str) or not suite.startswith("dev-"):
            raise ValueError(f"candidate {candidate_id}: ranking accepts development suites only, got {suite!r}")
        if not isinstance(suite_sha, str) or len(suite_sha) != 64:
            raise ValueError(f"candidate {candidate_id}: comparison lacks a full suite_sha")
        if base_suite_sha != suite_sha or arm_suite_sha != suite_sha:
            raise ValueError(f"candidate {candidate_id}: base and edit suite hashes are missing or inconsistent")
        if not isinstance(base_sha, str) or len(base_sha) != 64 or not isinstance(arm_sha, str) or len(arm_sha) != 64:
            raise ValueError(f"candidate {candidate_id}: comparison lacks full base/arm model hashes")
        if comparison.get("relation") != "edit vs its base":
            raise ValueError(f"candidate {candidate_id}: comparison is not linked to its base model")
        if shared_base is None:
            shared_base, shared_suite, shared_suite_sha = base_sha, suite, suite_sha
        elif (base_sha, suite, suite_sha) != (shared_base, shared_suite, shared_suite_sha):
            raise ValueError("all candidates must share the same base model and development suite hash")

        patch_path = _resolve(item["patch"], manifest_path.parent, root)
        patch = _patch_info(patch_path)
        edit_manifest_path = _resolve(item["edit_manifest"], manifest_path.parent, root)
        edit_manifest = _read_json(edit_manifest_path, f"edit manifest for {candidate_id}")
        if edit_manifest.get("op") not in ("edit_column", "edit_neurons"):
            raise ValueError(f"candidate {candidate_id}: edit manifest is not an edit_column/edit_neurons result")
        report = edit_manifest.get("report") or {}
        if edit_manifest.get("params_touched_identical") is not True:
            raise ValueError(f"candidate {candidate_id}: manifest does not certify equal edit/placebo support")
        if report.get("placebo_params_touched") != report.get("params_touched"):
            raise ValueError(f"candidate {candidate_id}: edit and placebo touch counts differ")
        edit_norm, placebo_norm = report.get("delta_norm"), report.get("placebo_delta_norm")
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (edit_norm, placebo_norm)):
            raise ValueError(f"candidate {candidate_id}: edit manifest lacks finite edit/placebo norms")
        if abs(edit_norm - placebo_norm) > max(1e-6, 1e-5 * max(edit_norm, placebo_norm)):
            raise ValueError(f"candidate {candidate_id}: edit and placebo norms differ")
        patch_paths = edit_manifest.get("patches") or {}
        manifest_edit_patch = _resolve(str(patch_paths.get("edit", "")), edit_manifest_path.parent, root)
        placebo_patch = _resolve(str(patch_paths.get("placebo", "")), edit_manifest_path.parent, root)
        if manifest_edit_patch != patch_path:
            raise ValueError(f"candidate {candidate_id}: patch path does not match edit manifest")
        placebo_patch_info = _patch_info(placebo_patch)
        if (placebo_patch_info["base_tensor_hash"] != patch["base_tensor_hash"]
                or placebo_patch_info["tensor"] != patch["tensor"]):
            raise ValueError(f"candidate {candidate_id}: placebo and edit patches have different tensor bases")
        if edit_manifest.get("tensor_hashes", {}).get("base") != patch["base_tensor_hash"]:
            raise ValueError(f"candidate {candidate_id}: patch base does not match the edit manifest")
        prepared.append({"id": candidate_id, "comparison_path": str(comparison_path),
                         "comparison_sha256": _sha256(comparison_path), "comparison": comparison,
                         "patch_info": patch, "edit_manifest": str(edit_manifest_path),
                         "edit_manifest_sha256": _sha256(edit_manifest_path),
                         "placebo_patch": placebo_patch_info, "notes": item.get("notes")})

    context = {"manifest": str(manifest_path), "manifest_sha256": _sha256(manifest_path),
               "base_model_sha": shared_base, "suite": shared_suite, "suite_sha": shared_suite_sha}
    return context, prepared


def _candidate_score(comparison: dict[str, Any]) -> tuple[bool, float | None, list[str]]:
    reasons: list[str] = []
    if comparison.get("verdict") != "improves":
        reasons.append(f"development verdict is {comparison.get('verdict')!r}, not 'improves'")
    if (comparison.get("placebo") is None or comparison.get("placebo_benchmarks") is None
            or comparison.get("placebo_suite_sha") != comparison.get("suite_sha")
            or not comparison.get("placebo_model_sha_full")):
        reasons.append("same-norm placebo comparison is required")
    if not isinstance(comparison.get("band"), dict) or not comparison["band"]:
        reasons.append("a measured base-repeat noise band is required")
    preservation = comparison.get("preservation")
    if not isinstance(preservation, dict) or preservation.get("preserves") is not True:
        reasons.append("a passing preservation result is required")

    scores = []
    significant = comparison.get("significant_up") or []
    cells = comparison.get("benchmarks") or {}
    band = comparison.get("band") or {}
    for benchmark in significant:
        cell = cells.get(benchmark) or {}
        graders = [cell.get(name) or {} for name in ("g1", "g2")]
        measured_band = band.get(benchmark) or {}
        noise = measured_band.get("abs_delta")
        if (len(graders) != 2 or not isinstance(noise, (int, float)) or isinstance(noise, bool)
                or not math.isfinite(noise) or noise < 0):
            continue
        if not all(isinstance(g.get("arm"), (int, float)) and not isinstance(g.get("arm"), bool)
                   and isinstance(g.get("base"), (int, float)) and not isinstance(g.get("base"), bool)
                   and isinstance(g.get("p"), (int, float)) and not isinstance(g.get("p"), bool)
                   and math.isfinite(g["arm"]) and math.isfinite(g["base"]) and math.isfinite(g["p"])
                   and g["arm"] > g["base"] and g["p"] < 0.05 for g in graders):
            continue
        if (cell["g1"]["arm"] - cell["g1"]["base"]) < 2 * noise:
            continue
        scores.append(min(g["arm"] - g["base"] for g in graders))
    if not scores:
        reasons.append("no benchmark passes both graders at p < 0.05 and clears its measured 2x noise band")

    placebo_cells = comparison.get("placebo_benchmarks") or {}
    placebo_gains = any(
        isinstance(cell, dict)
        and any(isinstance(cell.get(grader), dict)
                and isinstance(cell[grader].get("arm"), (int, float))
                and isinstance(cell[grader].get("base"), (int, float))
                and isinstance(cell[grader].get("p"), (int, float))
                and cell[grader]["arm"] > cell[grader]["base"]
                and cell[grader]["p"] < 0.05
                for grader in ("g1", "g2"))
        for cell in placebo_cells.values()
    )
    if placebo_gains:
        reasons.append("same-norm placebo gains significantly on at least one benchmark / grader")

    eligible = not reasons
    return eligible, max(scores) if scores else None, reasons


def rank_candidates(manifest_path: Path, root: Path) -> dict[str, Any]:
    """Rank candidates by their best two-grader development margin; never reads sealed data."""
    context, candidates = load_manifest(manifest_path, root)
    ranked = []
    for candidate in candidates:
        eligible, score, reasons = _candidate_score(candidate["comparison"])
        ranked.append({"id": candidate["id"], "eligible": eligible, "score": score,
                       "comparison": candidate["comparison_path"],
                       "comparison_sha256": candidate["comparison_sha256"],
                       "patch": candidate["patch_info"]["patch"],
                       "patch_sha256": candidate["patch_info"]["patch_sha256"],
                       "edit_manifest": candidate["edit_manifest"],
                       "edit_manifest_sha256": candidate["edit_manifest_sha256"],
                       "placebo_patch": candidate["placebo_patch"]["patch"],
                       "placebo_patch_sha256": candidate["placebo_patch"]["patch_sha256"],
                       "tensor": candidate["patch_info"]["tensor"], "reasons": reasons,
                       "notes": candidate.get("notes")})
    ranked.sort(key=lambda row: (not row["eligible"], -(row["score"] or 0.0), row["id"]))
    selected = next((row for row in ranked if row["eligible"]), None)
    return {"wsplang_candidates_version": "0.9.0", "stage": "development_rank_only",
            "promotion": "selected candidate requires an untouched held-out run and an independent sealed confirmation",
            **context, "candidate_count": len(ranked), "selected": selected, "ranked": ranked}


def validate_manifest_file(manifest_path: Path, root: Path) -> None:
    """Preflight helper: validate inputs before any preceding program step can write."""
    load_manifest(manifest_path, root)
