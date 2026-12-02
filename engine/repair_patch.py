"""Lossless coordinate patches for independent edits of ordinary safetensors.

The payload retains both native byte patterns (including BF16). A single edit
is exactly reversible. Explicit additive composition rebases overlapping
coordinates against the verified common ancestor, then scores actual behavior.
"""

import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from engine.safety import is_protected_tensor
from engine import wsplpatch
from engine.weight_diff import LocalSafetensors, DTYPES


def hf_dir(path):
    path = Path(path)
    config = path / "config.json"
    if not config.is_file():
        return False
    family = json.loads(config.read_text(encoding="utf-8")).get("model_type")
    return family is not None and family not in ("nanogpt", "nano_gpt")


def source_file(path):
    path = Path(path)
    single = path / "model.safetensors"
    return single if not hf_dir(path) and single.is_file() else path


def model_id(source):
    source = source_file(source)
    if source.is_file():
        return wsplpatch.sha256_file(source)
    files = sorted(
        p
        for p in source.iterdir()
        if p.is_file()
        and (
            p.suffix in (".safetensors", ".tiktoken", ".model")
            or p.name
            in (
                "config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "merges.txt",
                "vocab.json",
            )
        )
    )
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("no native weights in checkpoint")
    hashes = [(p.name, wsplpatch.sha256_file(p)) for p in files]
    return hashlib.sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()


def clone_file(src, dst):
    # APFS copy-on-write preserves independent model files at 9B scale.
    src = Path(src).resolve(strict=True)
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.clonefile(os.fsencode(src), os.fsencode(dst), 0) == 0:
            return dst
        err = ctypes.get_errno()
        if err not in (errno.ENOTSUP, errno.EXDEV, errno.EINVAL, errno.EPERM):
            raise OSError(err, os.strerror(err), str(dst))
    return shutil.copy2(src, dst)


def clone_model(source, destination, *, include_sidecars=False):
    source = Path(source) if include_sidecars else source_file(source)
    destination.mkdir()
    if source.is_file():
        clone_file(source, destination / "model.safetensors")
        return
    for f in source.iterdir():
        if f.is_file() and (
            include_sidecars or f.suffix in (".safetensors", ".json", ".txt", ".model", ".jinja", ".tiktoken")
        ):
            clone_file(f, destination / f.name)


def raw(t):
    return t.detach().cpu().contiguous().view(torch.uint8).reshape(t.numel(), t.element_size()).numpy()


def export(source, changed, directory, name):
    """Export tensors from the actual candidate. A manifest addresses exactly one tensor."""
    reader = LocalSafetensors(source_file(source))
    directory.mkdir()
    files = []
    for tensor, value in sorted(changed.items()):
        before = reader.get(tensor)
        if before.shape != value.shape or before.dtype != value.dtype:
            raise ValueError(f"layout changed: {tensor}")
        old, new = raw(before), raw(value)
        idx = np.flatnonzero(np.any(old != new, axis=1))
        if not len(idx):
            continue
        stem = f"tensor-{len(files):03d}"
        payload = directory / (stem + ".npz")
        np.savez_compressed(payload, indices=idx, before=old[idx], after=new[idx])
        descriptor = dict(
            wsplang_patch_version="2.0",
            tensor_name=tensor,
            shape=list(before.shape),
            dtype=reader._where[tensor][1],
            base_tensor_hash=hashlib.sha256(old).hexdigest(),
            delta_full_hash=wsplpatch.sha256_file(payload),
            delta_compact={"type": "coordinates", "path": payload.name},
            experiment_id=name,
        )
        path = directory / (stem + ".weightpatch.json")
        path.write_text(json.dumps(descriptor, indent=2) + "\n")
        files.append((Path(directory.name) / path.name).as_posix())
    if not files:
        raise ValueError("empty certified repair")
    return files


class PatchSession:
    """Writes only a private copy. Every supplied patch is checked against the original."""

    def __init__(self, source, destination, budgets, overlap="reject"):
        if overlap not in ("reject", "add"):
            raise ValueError("overlap must be reject or add")
        self.base = LocalSafetensors(source_file(source))
        self.dest = LocalSafetensors(destination)
        self.budgets = budgets
        fraction = budgets.get("target_parameter_fraction")
        if fraction is not None and not 0 <= fraction <= 1:
            raise ValueError("target_parameter_fraction must lie in [0,1]")
        self.overlap = overlap
        self.hashes = {}
        self.touched = {}
        self.total = sum(int(np.prod(self.base.shape(k))) for k in self.base.keys())

    def apply(self, path):
        return self.apply_descriptor(json.loads(path.read_text()), path.parent)

    def apply_descriptor(self, p, directory):
        if p["wsplang_patch_version"] != "2.0" or p["delta_compact"]["type"] != "coordinates":
            raise ValueError("expected a native coordinate patch")
        name = p["tensor_name"]
        if is_protected_tensor(name, self.budgets.get("unlock_tensors") or []):
            raise ValueError(f"protected tensor: {name}")
        file, dtype, shape, offset, end = self.dest._where[name]
        if dtype not in ("BF16", "F16", "F32", "F64") or dtype != p["dtype"] or list(shape) != p["shape"]:
            raise ValueError("patch type or shape mismatch")
        width = torch.empty((), dtype=DTYPES[dtype]).element_size()
        size = (end - offset) // width
        base_file, base_dtype, base_shape, base_offset, _ = self.base._where[name]
        if os.path.samefile(file, base_file) or base_dtype != dtype or tuple(base_shape) != tuple(shape):
            raise ValueError("destination must be an independent clone with matching layout")
        original = None
        state = None
        try:
            original = np.memmap(base_file, dtype="u1", mode="r", offset=base_offset, shape=(size, width))
            if name not in self.hashes:
                self.hashes[name] = hashlib.sha256(original).hexdigest()
            if self.hashes[name] != p["base_tensor_hash"]:
                raise ValueError("base_tensor_hash mismatch")
            payload = directory / p["delta_compact"]["path"]
            if wsplpatch.sha256_file(payload) != p["delta_full_hash"]:
                raise ValueError("delta_full_hash mismatch")
            with np.load(payload, allow_pickle=False) as z:
                idx, old, new = z["indices"], z["before"], z["after"]
            if (
                idx.dtype.kind not in "iu"
                or idx.ndim != 1
                or not len(idx)
                or idx[0] < 0
                or idx[-1] >= size
                or np.any(idx[1:] <= idx[:-1])
                or old.shape != (len(idx), width)
                or new.shape != old.shape
                or old.dtype != np.uint8
                or new.dtype != np.uint8
                or not np.array_equal(old, original[idx])
            ):
                raise ValueError("invalid patch coordinates or original values")
            if not os.access(file, os.W_OK):
                Path(file).chmod(Path(file).stat().st_mode | 0o200)
            state = np.memmap(file, dtype="u1", mode="r+", offset=offset, shape=(size, width))
            current = state[idx].copy()
            seen = self.touched.setdefault(name, np.empty(0, dtype=np.int64))
            shared = np.isin(idx, seen, assume_unique=True)
            if shared.any() and self.overlap == "reject":
                raise ValueError(f"overlapping edits to {name}")

            def floats(data):
                return torch.from_numpy(np.ascontiguousarray(data)).view(DTYPES[dtype]).reshape(-1).double()

            new = new.copy()
            if shared.any():
                combined = floats(current[shared]) + (floats(new[shared]) - floats(old[shared]))
                new[shared] = raw(combined.to(DTYPES[dtype]))
            values = floats(new)
            if not values.isfinite().all():
                raise ValueError("nonfinite patch result")
            largest = float((values - floats(old)).abs().max())
            if self.budgets.get("max_delta_norm") is not None and largest > self.budgets["max_delta_norm"]:
                raise ValueError("max_delta_norm exceeded")
            touched = np.union1d(seen, idx)
            count = len(touched) + sum(len(v) for k, v in self.touched.items() if k != name)
            limit = self.budgets.get("max_modified_weights")
            fraction = self.budgets.get("target_parameter_fraction")
            if (limit is not None and count > limit) or (fraction is not None and count > fraction * self.total):
                raise ValueError("cumulative weight budget exceeded")
            self.touched[name] = touched
            state[idx] = new
            state.flush()
            return dict(tensor=name, coordinates=len(idx), overlap=int(shared.sum()), cumulative_coordinates=count)
        finally:
            for mm in (state, original):
                if mm is not None and getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()
