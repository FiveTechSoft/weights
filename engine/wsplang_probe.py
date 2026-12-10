"""Bounded, report-only column discovery for WSP-Lang candidate batches.

The probe scores tensor columns against a preregistered direction. It does not claim
that a high-scoring column changes behavior. With write enabled it emits sparse edit
and structural-placebo patches plus the manifest consumed by rank_candidates; it
never copies or overwrites the source checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


MAX_CANDIDATES = 30
PROBE_PROTOCOL = "wsplang-probe-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _score_columns(reader, tensor: str, direction: np.ndarray, rows: int, columns: int,
                   *, max_chunk_elements: int = 1_000_000) -> tuple[list[dict[str, Any]], str, float]:
    """Score columns in row blocks and hash their source bytes without loading the tensor whole."""
    import torch

    direction64 = np.asarray(direction, dtype=np.float64)
    dots = np.zeros(columns, dtype=np.float64)
    norm_sq = np.zeros(columns, dtype=np.float64)
    digest = hashlib.sha256()
    total_sq = 0.0
    rows_per_chunk = max(1, min(rows, max_chunk_elements // max(columns, 1)))
    for start in range(0, rows, rows_per_chunk):
        count = min(rows_per_chunk, rows - start)
        raw = reader.get_rows(tensor, start, count).contiguous()
        digest.update(raw.view(torch.uint8).numpy().tobytes())
        values = raw.float().numpy().astype(np.float64, copy=False)
        dpart = direction64[start:start + count]
        dots += dpart @ values
        chunk_norm_sq = np.einsum("ij,ij->j", values, values, optimize=True)
        norm_sq += chunk_norm_sq
        total_sq += float(chunk_norm_sq.sum())
    denom = np.linalg.norm(direction64) * np.sqrt(norm_sq)
    cosine = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
    scores = [{"column": int(i), "signed_cosine": float(cosine[i]), "score": float(abs(cosine[i]))}
              for i in range(columns)]
    return sorted(scores, key=lambda row: (-row["score"], row["column"])), digest.hexdigest(), total_sq


def _write_sparse_program(directory: Path, name: str, column: int, delta: np.ndarray,
                          gguf_tensor: str | None, gguf_out: Path) -> tuple[Path, Path | None]:
    npz_path = directory / f"{name}.npz"
    np.savez(npz_path, cols_0=np.asarray([column], dtype=np.int64),
             vec_0=np.asarray(delta, dtype=np.float32).reshape(-1, 1))
    if not gguf_tensor:
        return npz_path, None
    program_path = directory / f"{name}.json"
    program_path.write_text(json.dumps({"out": str(gguf_out), "ops": [{
        "type": "add-cols-vectors", "tensor": gguf_tensor, "vec_file": str(npz_path.resolve()),
        "key": "vec_0", "cols_key": "cols_0", "scale": 1.0}]}, indent=2), encoding="utf-8")
    return npz_path, program_path


def probe_columns(model: Path, tensor: str, direction_path: Path, out: Path, *, top_k: int = 12,
                  alpha: float = 1.0, mode: str = "add", placebo_seed: int = 42,
                  budget_params: int | None = None, normalize_direction: bool = True,
                  experiment_id: str | None = None, op: str = "probe_columns", write: bool = True,
                  root: Path | None = None) -> dict[str, Any]:
    """Find the top-k columns by absolute cosine with `direction`; optionally emit sparse edit artifacts.

    Candidate generation is deterministic. `top_k` is capped at 30 because the paired
    development search must remain bounded. This is a localization heuristic only.
    """
    from engine import column_edit as ce
    from engine import safety
    from engine import wsplpatch as wp
    from engine.weight_diff import LocalSafetensors

    model, direction_path, out = Path(model).resolve(), Path(direction_path).resolve(), Path(out).resolve()
    root = Path(root).resolve() if root else Path(__file__).resolve().parents[1]
    if op not in ("probe_columns", "probe_neurons"):
        raise ValueError(f"unsupported probe op: {op}")
    if safety.is_protected_tensor(tensor):
        raise ValueError(f"{op}: protected tensor {tensor} cannot be probed for edits")
    if not model.is_dir():
        raise ValueError(f"probe requires a SafeTensors model directory: {model}")
    if not direction_path.is_file():
        raise FileNotFoundError(f"direction file does not exist: {direction_path}")
    if out == model or model in out.parents:
        raise ValueError("probe output must be outside the source model directory")
    if write and out.exists():
        raise FileExistsError(f"probe output already exists: {out}")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_CANDIDATES:
        raise ValueError(f"top_k must be an integer from 1 to {MAX_CANDIDATES}")
    if mode not in ("add", "subtract", "subtract_direction"):
        raise ValueError("probe mode must be add, subtract, or subtract_direction")
    if not math.isfinite(float(alpha)):
        raise ValueError("alpha must be finite")
    if budget_params is not None and int(budget_params) < 1:
        raise ValueError("budget_params must be a positive integer")

    reader = LocalSafetensors(model)
    shape = reader.shape(tensor)
    if len(shape) != 2:
        raise ValueError(f"probe tensor must be 2-D, got shape {tuple(shape)}")
    rows, columns = shape
    if rows < 1 or columns < 1:
        raise ValueError(f"probe tensor dimensions must be positive, got shape {tuple(shape)}")
    direction = np.asarray(ce.load_direction(direction_path), dtype=np.float32)
    if direction.ndim != 1 or direction.shape[0] != rows:
        raise ValueError(f"direction must have shape ({rows},), got {direction.shape}")
    if not np.isfinite(direction).all() or float(np.linalg.norm(direction)) == 0:
        raise ValueError("direction must contain finite values and have non-zero norm")
    if normalize_direction:
        direction = direction / np.linalg.norm(direction)

    scored, base_hash, total_norm_sq = _score_columns(reader, tensor, direction, rows, columns)
    candidates = scored[:top_k]
    checkpoint_hash = wp.sha256_file(wp.tensor_file(model, tensor))
    result = {"protocol": PROBE_PROTOCOL, "op": op, "strategy": "absolute_column_direction_cosine",
              "model": str(model), "tensor": tensor, "shape": list(shape),
              "base_tensor_sha256": base_hash, "base_checkpoint_sha256": checkpoint_hash,
              "direction": str(direction_path), "direction_sha256": _sha256(direction_path),
              "direction_normalized": bool(normalize_direction), "mode": mode, "alpha": float(alpha),
              "top_k": top_k, "columns_scored": int(columns), "candidates": candidates,
              "behavior_claim": "none: structural localization heuristic only",
              "artifacts_written": False}
    if not write:
        return result

    selected_values = np.empty((rows, len(candidates)), dtype=np.float32)
    selected_columns = [int(row["column"]) for row in candidates]
    rows_per_chunk = max(1, min(rows, 1_000_000 // max(columns, 1)))
    for start in range(0, rows, rows_per_chunk):
        count = min(rows_per_chunk, rows - start)
        chunk = reader.get_rows(tensor, start, count).float().numpy()
        selected_values[start:start + count, :] = chunk[:, selected_columns]

    # Check every edit/placebo and budget before creating the output directory.
    for rank in range(1, len(candidates) + 1):
        base_column = selected_values[:, rank - 1:rank]
        dW = ce.plan_edit(base_column, [0], direction, alpha, mode, normalize_direction)
        touched = ce.check_budget(dW, budget_params)
        placebo = ce.structural_placebo(dW, [0], direction, int(placebo_seed) + rank - 1)
        if int(np.count_nonzero(placebo)) != touched:
            raise ValueError(f"candidate {candidates[rank - 1]['column']}: placebo support differs from edit")

    out.mkdir(parents=True, exist_ok=False)
    candidate_rows = []
    for rank, score_row in enumerate(candidates, start=1):
        column = score_row["column"]
        candidate_id = f"column-{column}" if op == "probe_columns" else f"neuron-{column}"
        candidate_dir = out / f"candidate_{rank:02d}_{column}"
        candidate_dir.mkdir()
        base_column = selected_values[:, rank - 1:rank]
        dW = ce.plan_edit(base_column, [0], direction, alpha, mode, normalize_direction)
        touched = ce.check_budget(dW, budget_params)
        placebo = ce.structural_placebo(dW, [0], direction, int(placebo_seed) + rank - 1)
        if int(np.count_nonzero(placebo)) != touched:
            raise ValueError(f"candidate {candidate_id}: placebo support differs from edit")
        report = ce.report(base_column, dW, direction, [0], float(alpha), mode, tensor, placebo,
                           int(placebo_seed) + rank - 1, budget_params, op="edit_neurons" if op == "probe_neurons" else "edit_column")
        report.update({"column": [column], "shape": list(shape),
                       "rel_delta_norm": report["delta_norm"] / max(math.sqrt(total_norm_sq), 1e-30)})
        report["col_norms"] = {str(column): report["col_norms"].get("0", 0.0)}
        try:
            gguf_tensor = ce.gguf_name(tensor)
        except ValueError:
            gguf_tensor = None
        npz_path, program_path = _write_sparse_program(
            candidate_dir, "edit", column, dW[:, 0], gguf_tensor, candidate_dir / "edit.gguf")
        npz_placebo_path, program_placebo_path = _write_sparse_program(
            candidate_dir, "edit_placebo", column, placebo[:, 0], gguf_tensor,
            candidate_dir / "edit_placebo.gguf")
        program = {"npz": str(npz_path), "program": str(program_path) if program_path else None,
                   "npz_placebo": str(npz_placebo_path),
                   "program_placebo": str(program_placebo_path) if program_placebo_path else None}
        direction_hash = ce._sha_array(direction)
        edit_patch = wp.make_patch(model, tensor, [column], program["npz"], alpha, mode,
                                   direction_hash=direction_hash, normalize_direction=normalize_direction,
                                   experiment_id=experiment_id or candidate_id,
                                   notes="probe candidate; not behaviorally evaluated",
                                   op="edit_neurons" if op == "probe_neurons" else "edit_column",
                                   base_tensor_sha256=base_hash, base_checkpoint_sha256=checkpoint_hash)
        placebo_patch = wp.make_patch(model, tensor, [column], program["npz_placebo"], alpha, mode,
                                      direction_hash=direction_hash, normalize_direction=normalize_direction,
                                      experiment_id=experiment_id or candidate_id,
                                      notes="structural placebo generated by probe",
                                      op="edit_neurons" if op == "probe_neurons" else "edit_column",
                                      base_tensor_sha256=base_hash, base_checkpoint_sha256=checkpoint_hash)
        edit_patch_path = candidate_dir / "edit.weightpatch.json"
        placebo_patch_path = candidate_dir / "edit_placebo.weightpatch.json"
        edit_patch_path.write_text(json.dumps(edit_patch, indent=1, ensure_ascii=False), encoding="utf-8")
        placebo_patch_path.write_text(json.dumps(placebo_patch, indent=1, ensure_ascii=False), encoding="utf-8")
        edit_manifest = {"op": "edit_neurons" if op == "probe_neurons" else "edit_column",
                         "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "model": str(model), "tensor": tensor, "gguf_tensor": gguf_tensor,
                         "report": report, "tensor_hashes": {"base": base_hash, "edit": None, "placebo": None},
                         "patches": {"edit": str(edit_patch_path.resolve()),
                                     "placebo": str(placebo_patch_path.resolve())},
                         "program": program, "params_touched_identical": True,
                         "materialized": False,
                         "behaviour_claim": "none: dev + placebo + held-out confirmation required"}
        (candidate_dir / "edit_column.report.json").write_text(
            json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        manifest_path = candidate_dir / "edit_column.manifest.json"
        manifest_path.write_text(json.dumps(edit_manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        candidate_rows.append({"id": candidate_id,
                               "edit_manifest": str(manifest_path.relative_to(out)).replace("\\", "/"),
                               "patch": str(edit_patch_path.relative_to(out)).replace("\\", "/"),
                               "comparison": f"{candidate_dir.name}/dev_compare.json",
                               "notes": f"pre-ranked by absolute direction cosine {score_row['score']:.9g}; "
                                        f"signed cosine {score_row['signed_cosine']:.9g}"})

    candidate_manifest = {"protocol": "wsplang-candidates-v1", "probe_protocol": PROBE_PROTOCOL,
                          "probe_report": "probe_report.json",
                          "probe": {"op": op, "strategy": result["strategy"], "model": str(model),
                                    "tensor": tensor, "base_tensor_sha256": base_hash,
                                    "base_checkpoint_sha256": checkpoint_hash,
                                    "direction_sha256": result["direction_sha256"], "mode": mode,
                                    "alpha": float(alpha), "top_k": top_k},
                          "candidates": candidate_rows}
    candidate_path = out / "candidates.json"
    candidate_path.write_text(json.dumps(candidate_manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    result["artifacts_written"] = True
    result["candidate_manifest"] = str(candidate_path)
    (out / "probe_report.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result
