"""Weight patches for WSP-Lang (lab/probes/column_edit/PLAN.md): a column / neuron edit as a text file
(`.weightpatch.json`, version 1.0) bound to the sha256 of the tensor it was made against and to the sha256 of its
delta, applied into a NEW safetensors dir (never over an input), with a PatchManager that keeps the session stack on
disk (apply pushes, rollback_last pops and returns the previous state dir, survives a process restart), exact
reconstruction from base + patches, a bundle (commit_manifest) and byte-equality checks.

Patch (JSON):
  wsplang_patch_version "1.0", created, base_checkpoint_hash (sha256 of the safetensors file holding the tensor),
  base_tensor_hash (sha256 of the tensor bytes before the edit), tensor_name, op, params {column, mode, alpha,
  direction_hash, normalize_direction}, delta_compact {type: column_vector | neuron_set, column, path (npz with
  cols_0 / vec_0, as ediciones)}, delta_full_hash (sha256 of that npz), experiment_id, parent_patches [], notes.

Rules: apply verifies base_tensor_hash and delta_full_hash and aborts on mismatch; dst must not be an input dir; the
edit is W[:, cols] += vec in float32, rounded back to the tensor's dtype; every other tensor and file is copied.
"""
import hashlib
import json
import os
import shutil
import time
import tempfile
from pathlib import Path

import numpy as np
import torch

PATCH_VERSION = "1.0"


class PatchError(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha256(model_dir):
    """Hash every file in a model directory, including its relative name and size.

    This full read is intentionally opt-in: it makes rollback evidence exact for all
    tensors and side files, at the cost of reading the whole checkpoint twice.
    """
    root = Path(model_dir).resolve()
    if not root.is_dir():
        raise PatchError(f"exact tree hash requires a model directory: {root}")
    entries = []
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if path.is_symlink():
            raise PatchError(f"exact tree hash refuses symlinks in model directory: {path}")
        if path.is_file():
            entries.append({"path": path.relative_to(root).as_posix(), "size": path.stat().st_size,
                            "sha256": sha256_file(path)})
    if not entries:
        raise PatchError(f"exact tree hash found no files in model directory: {root}")
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def _reader(model_dir):
    from engine import weight_diff as wd
    return wd.LocalSafetensors(Path(model_dir))


def read_tensor(model_dir, name) -> torch.Tensor:
    return _reader(model_dir).get(name)


def tensor_file(model_dir, name) -> Path:
    r = _reader(model_dir)
    if name not in r._where:
        raise PatchError(f"{name} not in {model_dir}")
    return Path(r._where[name][0])


def tensor_hash(model_dir, name) -> str:
    return hashlib.sha256(_bytes(read_tensor(model_dir, name))).hexdigest()


def tensors_equal(dir_a, dir_b, names=None) -> bool:
    ra, rb = _reader(dir_a), _reader(dir_b)
    names = list(names) if names is not None else sorted(set(ra.keys()) | set(rb.keys()))
    for n in names:
        if n not in ra._where or n not in rb._where:
            return False
        a, b = ra.get(n), rb.get(n)
        if a.shape != b.shape or a.dtype != b.dtype or _bytes(a) != _bytes(b):
            return False
    return True


def write_safetensors_dir(src_dir, dst_dir, replacements: dict):
    """Copy src_dir to dst_dir; the shards holding `replacements` (name -> tensor) are rewritten with them."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    src, dst = Path(src_dir), Path(dst_dir)
    if not src.is_dir():
        raise PatchError(f"{src} is not a model dir")
    if dst.exists() and any(dst.glob("*.safetensors")):
        raise PatchError(f"{dst} already holds a model: patches never write over an existing model")
    if dst.resolve() == src.resolve() or src.resolve() in dst.resolve().parents:
        raise PatchError(f"{dst} is inside the input {src}")
    r = _reader(src)
    shards = {}
    for name in replacements:
        if name not in r._where:
            raise PatchError(f"{name} not in {src}")
        shards.setdefault(Path(r._where[name][0]).name, []).append(name)
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_dir():
            shutil.copytree(f, dst / f.name, symlinks=True, dirs_exist_ok=True)
            continue
        if f.name in shards:
            tensors, meta = {}, None
            with safe_open(str(f), framework="pt") as fh:
                meta = fh.metadata()
                for k in fh.keys():
                    tensors[k] = fh.get_tensor(k)
            for name in shards[f.name]:
                new = replacements[name]
                old = tensors[name]
                if tuple(new.shape) != tuple(old.shape):
                    raise PatchError(f"{name}: shape {tuple(new.shape)} != {tuple(old.shape)}")
                tensors[name] = new.to(old.dtype).contiguous()
            save_file(tensors, str(dst / f.name), metadata=meta or {"format": "pt"})
        else:
            shutil.copy2(f, dst / f.name)
    return dst


def load_delta(npz_path, index=0):
    with np.load(npz_path, allow_pickle=False) as z:
        cols = np.asarray(z[f"cols_{index}"], dtype=int)
        V = np.asarray(z[f"vec_{index}"], dtype=np.float32)
    return cols, V


def make_patch(model_dir, tensor_name, cols, npz_path, alpha, mode, direction_hash=None, normalize_direction=True,
               experiment_id=None, parent_patches=None, notes="", op="edit_column", delta_type=None,
               base_tensor_sha256=None, base_checkpoint_sha256=None):
    cols = [int(c) for c in cols]
    npz_path = Path(npz_path)
    cols_npz, V = load_delta(npz_path)
    if cols_npz.tolist() != cols:
        raise PatchError(f"npz columns {cols_npz.tolist()} != patch columns {cols}")
    return {"wsplang_patch_version": PATCH_VERSION,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "base_checkpoint_hash": base_checkpoint_sha256 or sha256_file(tensor_file(model_dir, tensor_name)),
            "base_tensor_hash": base_tensor_sha256 or tensor_hash(model_dir, tensor_name),
            "base_dir": str(Path(model_dir)),
            "tensor_name": tensor_name,
            "op": op,
            "params": {"column": cols, "mode": mode, "alpha": float(alpha), "direction_hash": direction_hash,
                       "normalize_direction": bool(normalize_direction)},
            "delta_compact": {"type": delta_type or ("column_vector" if len(cols) == 1 else "neuron_set"),
                              "column": cols, "path": str(npz_path.resolve()), "key": "vec_0", "cols_key": "cols_0",
                              "shape": list(V.shape)},
            "delta_full_hash": sha256_file(npz_path),
            "experiment_id": experiment_id,
            "parent_patches": list(parent_patches or []),
            "notes": notes}


def _load_patch(patch):
    if isinstance(patch, dict):
        return patch, None
    p = Path(patch)
    return json.loads(p.read_text(encoding="utf-8")), p


def _apply_coordinates(p, ppath, src, dst, budgets):
    from engine import repair_patch

    if dst.exists() or src.resolve() in dst.resolve().parents:
        raise PatchError(f"coordinate patches require a fresh directory outside {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        stage = Path(temp) / "model"
        repair_patch.clone_model(src, stage, include_sidecars=True)
        session = repair_patch.PatchSession(src, stage, budgets)
        try:
            session.apply_descriptor(p, ppath.parent if ppath else Path.cwd())
        except (KeyError, OSError, ValueError) as exc:
            raise PatchError(str(exc)) from exc
        if dst.exists():
            raise PatchError(f"destination already exists: {dst}")
        stage.rename(dst)


def _apply_column(p, ppath, src, dst, name):
    have = tensor_hash(src, name)
    if have != p["base_tensor_hash"]:
        raise PatchError(f"base_tensor_hash mismatch for {name}: patch {p['base_tensor_hash'][:16]}, model {have[:16]}")
    npz = Path(p["delta_compact"]["path"])
    if not npz.is_absolute() and ppath is not None:
        local = ppath.parent / npz
        if local.exists() or not npz.exists():
            npz = local  # portable bundles first; old cwd-relative patches remain valid
    if not npz.exists():
        raise PatchError(f"delta file missing: {npz}")
    if sha256_file(npz) != p["delta_full_hash"]:
        raise PatchError(f"delta_full_hash mismatch: {npz} was modified after the patch was made")
    cols, V = load_delta(npz)
    W0 = read_tensor(src, name)
    W = W0.float().clone()
    if V.shape != (W.shape[0], cols.size):
        raise PatchError(f"delta shape {V.shape} != ({W.shape[0]}, {cols.size})")
    if (cols.ndim != 1 or len(set(cols.tolist())) != cols.size or not cols.size
            or int(cols.min()) < 0 or int(cols.max()) >= W.shape[1]):
        raise PatchError("invalid or repeated delta columns")
    if not np.isfinite(V).all():
        raise PatchError("nonfinite patch delta")
    indices = torch.as_tensor(cols)
    update = torch.from_numpy(V)
    before = W[:, indices]
    # Preserve signed zero (and the tensor hash) outside the actual edit.
    W[:, indices] = torch.where(update != 0, before + update, before)
    write_safetensors_dir(src, dst, {name: W.to(W0.dtype)})


def apply_patch(patch, src_dir, dst_dir, stack_file=None, *, budgets=None, verify_exact=False):
    """Verify and apply a version 1 column patch or version 2 native coordinate patch."""
    p, ppath = _load_patch(patch)
    src, dst = Path(src_dir), Path(dst_dir)
    if dst.resolve() == src.resolve():
        raise PatchError(f"refusing to write the patch over its source {src}")
    if dst.exists() and any(dst.iterdir()):
        raise PatchError(f"patch output already exists and is non-empty; choose a new directory: {dst}")
    if p.get("wsplang_patch_version") not in (PATCH_VERSION, "2.0"):
        raise PatchError(f"unsupported patch version {p.get('wsplang_patch_version')!r}")
    src_tree_sha = tree_sha256(src) if verify_exact else None
    name = p["tensor_name"]
    if p.get("wsplang_patch_version") == "2.0":
        _apply_coordinates(p, ppath, src, dst, budgets or {})
    else:
        _apply_column(p, ppath, src, dst, name)
    if stack_file is not None:
        entry = {"patch": str(ppath) if ppath else None, "src": str(src), "dst": str(dst),
                 "tensor": name, "result_tensor_hash": tensor_hash(dst, name),
                 "applied": time.strftime("%Y-%m-%d %H:%M:%S")}
        if verify_exact:
            entry["exact_rollback"] = {"scheme": "tree-sha256-v1", "src_tree_sha256": src_tree_sha,
                                       "dst_tree_sha256": tree_sha256(dst)}
        _push(Path(stack_file), entry)
    return dst


def _read_stack(stack_file: Path):
    if stack_file.exists():
        return json.loads(stack_file.read_text(encoding="utf-8"))
    return {"applied": []}


def _write_stack(stack_file: Path, s):
    stack_file.parent.mkdir(parents=True, exist_ok=True)
    temp = stack_file.with_suffix(stack_file.suffix + ".tmp")
    temp.write_text(json.dumps(s, indent=1), encoding="utf-8")
    os.replace(temp, stack_file)


def _push(stack_file: Path, entry):
    s = _read_stack(stack_file)
    s["applied"].append(entry)
    _write_stack(stack_file, s)


def rollback_last(stack_file):
    """Pop the last applied patch; return the previous state dir (its src). Nothing on disk is deleted."""
    stack_file = Path(stack_file)
    s = _read_stack(stack_file)
    if not s["applied"]:
        raise PatchError("rollback_last: no patch applied in this session")
    last = s["applied"].pop()
    _write_stack(stack_file, s)
    return Path(last["src"])


def rollback_last_verified(stack_file):
    """Pop the last exact-tracked patch only after both state directories match their recorded hashes."""
    stack_file = Path(stack_file)
    s = _read_stack(stack_file)
    if not s["applied"]:
        raise PatchError("rollback_last: no patch applied in this session")
    last = s["applied"][-1]
    expected = last.get("exact_rollback") or {}
    if expected.get("scheme") != "tree-sha256-v1":
        raise PatchError("rollback_last: stack entry has no exact tree-hash evidence; apply with exact=true first")
    src, dst = Path(last["src"]), Path(last["dst"])
    src_actual, dst_actual = tree_sha256(src), tree_sha256(dst)
    if src_actual != expected.get("src_tree_sha256"):
        raise PatchError(f"rollback_last: previous state changed since patch application: {src}")
    if dst_actual != expected.get("dst_tree_sha256"):
        raise PatchError(f"rollback_last: edited state changed since patch application: {dst}")
    if len(s["applied"]) > 1:
        prior_entry = s["applied"][-2]
        prior_dst = Path(prior_entry["dst"])
        if prior_dst.resolve() != src.resolve():
            raise PatchError("rollback_last: stack is not contiguous; previous state path does not match")
        prior_exact = prior_entry.get("exact_rollback") or {}
        if (prior_exact.get("scheme") == "tree-sha256-v1"
                and prior_exact.get("dst_tree_sha256") != src_actual):
            raise PatchError("rollback_last: previous patch's recorded output hash does not match this state")
    s["applied"].pop()
    _write_stack(stack_file, s)
    return {"current": str(src), "exact": True,
            "restored_tree_sha256": src_actual, "rolled_back_tree_sha256": dst_actual,
            "stack_depth": len(s["applied"])}


def reconstruct(base_dir, patches, out_root):
    """Apply patches in order from base_dir into out_root/step_<i>; return the final dir."""
    out_root = Path(out_root)
    state = Path(base_dir)
    for i, p in enumerate(patches):
        state = apply_patch(p, state, out_root / f"step_{i}")
    return state


class PatchManager:
    """Session stack on disk: <session_dir>/stack.json; apply / rollback_last / list_patches / current / commit_manifest."""

    def __init__(self, session_dir):
        self.session_dir = Path(session_dir)
        self.stack_file = self.session_dir / "stack.json"
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def apply(self, patch, src_dir, dst_dir, *, budgets=None, verify_exact=False):
        return apply_patch(patch, src_dir, dst_dir, stack_file=self.stack_file,
                           budgets=budgets, verify_exact=verify_exact)

    def rollback_last(self):
        return rollback_last(self.stack_file)

    def rollback_last_verified(self):
        return rollback_last_verified(self.stack_file)

    def list_patches(self):
        return list(_read_stack(self.stack_file)["applied"])

    def current(self):
        s = self.list_patches()
        return Path(s[-1]["dst"]) if s else None

    def commit_manifest(self, name, include_patches=True):
        applied = self.list_patches()
        if not applied:
            raise PatchError("commit_manifest: nothing applied")
        base = Path(applied[0]["src"])
        final = Path(applied[-1]["dst"])
        tensors = sorted({a["tensor"] for a in applied})
        patches = []
        for a in applied:
            if include_patches and a.get("patch"):
                path = Path(a["patch"])
                descriptor = json.loads(path.read_text(encoding="utf-8"))
                if descriptor.get("wsplang_patch_version") == "2.0":
                    descriptor["delta_compact"]["path"] = str((path.parent / descriptor["delta_compact"]["path"]).resolve())
                patches.append(descriptor)
            else:
                patches.append({"patch": a.get("patch"), "result_tensor_hash": a["result_tensor_hash"]})
        bundle = {"name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "base_dir": str(base),
                  "base_checkpoint_hash": sha256_file(tensor_file(base, tensors[0])),
                  "base_tensor_hashes": {t: tensor_hash(base, t) for t in tensors},
                  "patches": patches, "final_dir": str(final),
                  "final_tensor_hashes": {t: tensor_hash(final, t) for t in tensors}}
        out = self.session_dir / f"{name}.bundle.json"
        out.write_text(json.dumps(bundle, indent=1), encoding="utf-8")
        return out


def compose_patches(patch_paths, out_dir, *, mode="orthogonal", write=True,
                    experiment_id=None, notes=""):
    """Compose 2+ v1.0 column patches on the same tensor with explicit interference measurement.

    mode='orthogonal' applies sequential Modified Gram-Schmidt over flattened patch deltas so
    overlapping patches cancel cross-interference (pairwise cosine -> 0) while disjoint patches
    remain unchanged. mode='sum' sums deltas directly. Never overwrites inputs or an existing out_dir.
    """
    if mode not in ("orthogonal", "sum"):
        raise PatchError(f"compose_patches mode must be 'orthogonal' or 'sum', got {mode!r}")
    paths = [Path(p).resolve() for p in patch_paths]
    if len(paths) < 2:
        raise PatchError("compose_patches requires at least 2 patches")
    out = Path(out_dir).resolve()
    if write and out.exists():
        raise PatchError(f"compose_patches output directory already exists: {out}")

    loaded = []
    shared_tensor = None
    shared_base_hash = None
    shared_ckpt_hash = None
    shared_base_dir = None
    nrows = None
    for ppath in paths:
        p, _ = _load_patch(ppath)
        if p.get("wsplang_patch_version") != PATCH_VERSION:
            raise PatchError(f"compose_patches supports v1.0 column patches only: {ppath}")
        d_info = p.get("delta_compact") or {}
        npz_p = Path(str(d_info.get("path", "")))
        if not npz_p.is_absolute():
            npz_p = (ppath.parent / npz_p).resolve()
        if not npz_p.is_file() or sha256_file(npz_p) != p.get("delta_full_hash"):
            raise PatchError(f"compose_patches: delta missing or hash mismatch for {ppath}")
        cols, V = load_delta(npz_p)
        if V.ndim != 2 or V.shape[1] != len(cols):
            raise PatchError(f"compose_patches: invalid delta shape {V.shape} for {ppath}")
        if not np.isfinite(V).all():
            raise PatchError(f"compose_patches: nonfinite delta in {ppath}")
        tname = p["tensor_name"]
        bhash = p["base_tensor_hash"]
        chash = p["base_checkpoint_hash"]
        if shared_tensor is None:
            shared_tensor, shared_base_hash, shared_ckpt_hash = tname, bhash, chash
            shared_base_dir, nrows = p.get("base_dir", ""), int(V.shape[0])
        else:
            if tname != shared_tensor:
                raise PatchError(f"compose_patches: tensor mismatch {tname} != {shared_tensor}")
            if bhash != shared_base_hash:
                raise PatchError(f"compose_patches: base_tensor_hash mismatch in {ppath}")
            if int(V.shape[0]) != nrows:
                raise PatchError(f"compose_patches: row count mismatch {V.shape[0]} != {nrows}")
        loaded.append({"path": ppath, "patch": p, "cols": cols.tolist(), "V": V.astype(np.float64)})

    all_cols = sorted({c for item in loaded for c in item["cols"]})
    col_pos = {c: i for i, c in enumerate(all_cols)}
    col_counts = {}
    for item in loaded:
        for c in item["cols"]:
            col_counts[c] = col_counts.get(c, 0) + 1
    shared_cols = sorted(c for c, cnt in col_counts.items() if cnt > 1)

    orig_mats = []
    for item in loaded:
        M = np.zeros((nrows, len(all_cols)), dtype=np.float64)
        for j, c in enumerate(item["cols"]):
            M[:, col_pos[c]] += item["V"][:, j]
        orig_mats.append(M)

    def _pairwise_cos(mats):
        pairs = []
        for i in range(len(mats)):
            ni = float(np.linalg.norm(mats[i]))
            for j in range(i + 1, len(mats)):
                nj = float(np.linalg.norm(mats[j]))
                cos = float(np.sum(mats[i] * mats[j]) / (ni * nj)) if ni > 0 and nj > 0 else 0.0
                pairs.append({"i": i, "j": j, "cosine": round(cos, 6)})
        return pairs

    cos_before = _pairwise_cos(orig_mats)
    if mode == "sum":
        eff_mats = [M.copy() for M in orig_mats]
    else:
        eff_mats = []
        basis = []
        for M in orig_mats:
            cur = M.copy()
            for q in basis:
                cur -= float(np.sum(cur * q)) * q
            norm = float(np.linalg.norm(cur))
            if norm > 1e-12:
                basis.append(cur / norm)
            eff_mats.append(cur)

    cos_after = _pairwise_cos(eff_mats)
    composed = np.sum(eff_mats, axis=0).astype(np.float32)
    per_patch = []
    for idx, (item, orig_m, eff_m) in enumerate(zip(loaded, orig_mats, eff_mats)):
        e_before = float(np.sum(orig_m * orig_m))
        e_after = float(np.sum(eff_m * eff_m))
        per_patch.append({
            "index": idx,
            "patch": str(item["path"]),
            "columns": item["cols"],
            "norm_before": round(float(np.sqrt(e_before)), 6),
            "norm_after": round(float(np.sqrt(e_after)), 6),
            "energy_retained": round(e_after / e_before, 6) if e_before > 0 else 1.0,
        })

    max_before = max((abs(x["cosine"]) for x in cos_before), default=0.0)
    max_after = max((abs(x["cosine"]) for x in cos_after), default=0.0)
    report = {
        "op": "compose_patches",
        "mode": mode,
        "tensor_name": shared_tensor,
        "base_tensor_hash": shared_base_hash,
        "base_checkpoint_hash": shared_ckpt_hash,
        "patch_count": len(loaded),
        "union_columns": all_cols,
        "shared_columns": shared_cols,
        "max_abs_pairwise_cosine_before": round(max_before, 6),
        "max_abs_pairwise_cosine_after": round(max_after, 6),
        "pairwise_cosines_before": cos_before,
        "pairwise_cosines_after": cos_after,
        "composed_frobenius_norm": round(float(np.linalg.norm(composed)), 6),
        "per_patch": per_patch,
        "written_to_disk": bool(write),
        "patch_out": None,
        "npz_out": None,
        "report_out": None,
    }
    if not write:
        return report

    out.mkdir(parents=True, exist_ok=False)
    npz_out = out / "composed.npz"
    np.savez(npz_out, cols_0=np.asarray(all_cols, dtype=np.int64), vec_0=composed)
    patch_doc = {
        "wsplang_patch_version": PATCH_VERSION,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "base_checkpoint_hash": shared_ckpt_hash,
        "base_tensor_hash": shared_base_hash,
        "base_dir": shared_base_dir,
        "tensor_name": shared_tensor,
        "op": "compose_patches",
        "params": {"column": all_cols, "mode": mode, "alpha": 1.0,
                   "direction_hash": None, "normalize_direction": False},
        "delta_compact": {"type": "neuron_set" if len(all_cols) > 1 else "column_vector",
                          "column": all_cols, "path": str(npz_out.resolve()),
                          "key": "vec_0", "cols_key": "cols_0", "shape": list(composed.shape)},
        "delta_full_hash": sha256_file(npz_out),
        "experiment_id": experiment_id,
        "parent_patches": [str(item["path"]) for item in loaded],
        "notes": notes or f"composed {len(loaded)} patches via mode={mode}",
    }
    patch_out = out / "composed.weightpatch.json"
    patch_out.write_text(json.dumps(patch_doc, indent=1, ensure_ascii=False), encoding="utf-8")
    report_out = out / "compose_report.json"
    report["patch_out"] = str(patch_out.resolve())
    report["npz_out"] = str(npz_out.resolve())
    report["report_out"] = str(report_out.resolve())
    report_out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report
