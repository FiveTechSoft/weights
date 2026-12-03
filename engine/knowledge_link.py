"""Link separately compiled low-rank knowledge bundles without editing weights.

First implementation: identical source checkpoint, tensor prefix and layer set.
Namespace batch and fact IDs, retain original factors, and pin source manifests.
This is artifact composition, not a behavioral independence certificate.
"""
import json
from pathlib import Path
import re
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from engine.knowledge_materialize import preflight
from engine.wsplpatch import sha256_file

IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")
DIGEST = re.compile(r"[a-f0-9]{64}")


_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}


def _target_shapes(base, prefix, layers):
    """Read checkpoint headers, without allocating weight tensors."""
    names = {l: f"{prefix}.{l}.mlp.down_proj.weight" for l in layers}
    index = base / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    elif (base / "model.safetensors").is_file():
        weight_map = {name: "model.safetensors" for name in names.values()}
    else:
        raise ValueError("missing model.safetensors or shard index")
    grouped = {}
    for layer, name in names.items():
        shard = weight_map.get(name)
        if shard is None:
            raise ValueError(f"target tensor missing: {name}")
        if (not isinstance(shard, str) or Path(shard).name != shard
                or shard in ("", ".", "..") or not shard.endswith(".safetensors")):
            raise ValueError("invalid target shard path")
        grouped.setdefault(shard, []).append((layer, name))
    result = {}
    for shard, targets in grouped.items():
        with safe_open(str(base / shard), framework="pt", device="cpu") as source:
            keys = set(source.keys())
            for layer, name in targets:
                if name not in keys:
                    raise ValueError(f"target tensor missing: {name}")
                view = source.get_slice(name)
                shape = tuple(view.get_shape())
                if len(shape) != 2 or min(shape) <= 0 or view.get_dtype() not in _FLOAT_DTYPES:
                    raise ValueError(f"invalid target tensor layout: {name}")
                result[layer] = shape
    return result


def _check_factor_headers(payload, batches, layers, shapes):
    expected = {f"{b['batch_id']}.l{l}.{kind}" for b in batches
                for l in layers for kind in ("R", "X")}
    with safe_open(str(payload), framework="pt", device="cpu") as source:
        if set(source.keys()) != expected:
            raise ValueError("module tensor keys mismatch")
        for b in batches:
            for l in layers:
                key = f"{b['batch_id']}.l{l}"
                r, x = source.get_slice(key + ".R"), source.get_slice(key + ".X")
                d_out, d_in = shapes[l]
                rank = b["rank"]
                if (tuple(r.get_shape()) != (d_out, rank)
                        or tuple(x.get_shape()) != (rank, d_in)):
                    raise ValueError(f"module factor target shape mismatch: {key}")
                if r.get_dtype() not in _FLOAT_DTYPES or x.get_dtype() not in _FLOAT_DTYPES:
                    raise ValueError(f"invalid module factor dtype: {key}")


def inspect_library(base, spec, out):
    base, spec, out = (Path(p).resolve() for p in (base, spec, out))
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if out == spec or out == base or base in out.parents:
        raise ValueError("output must be outside inputs")
    spec_sha = sha256_file(spec)
    doc = json.loads(spec.read_text(encoding="utf-8"))
    if (not isinstance(doc, dict) or set(doc) != {"version", "modules"}
            or type(doc["version"]) is not int or doc["version"] != 1
            or not isinstance(doc["modules"], list) or not 1 <= len(doc["modules"]) <= 32):
        raise ValueError("library spec requires version 1 and 1..32 modules")
    modules = []
    names, payloads = set(), set()
    common = None
    target_shapes = None
    for entry in doc["modules"]:
        if not isinstance(entry, dict) or set(entry) != {"name", "bundle", "manifest_sha256"}:
            raise ValueError("invalid module entry")
        name, bundle, expected = entry["name"], entry["bundle"], entry["manifest_sha256"]
        if not isinstance(name, str) or not IDENT.fullmatch(name) or "__" in name or name in names:
            raise ValueError("invalid or duplicate module name")
        if not isinstance(bundle, str) or not bundle or not isinstance(expected, str) or not DIGEST.fullmatch(expected):
            raise ValueError("bundle path and pinned manifest digest required")
        folder = (spec.parent / bundle).resolve()
        manifest = folder / "knowledge_deltas.json"
        if sha256_file(manifest) != expected:
            raise ValueError("module manifest fingerprint mismatch")
        md = json.loads(manifest.read_text(encoding="utf-8"))
        ids = [b["batch_id"] for b in md["batches"]]
        _, _, _, _, payload, state = preflight(base, folder, out, ids)
        if state["manifest_sha256"] != expected or sha256_file(manifest) != expected:
            raise ValueError("module manifest changed")
        if state["deltas_sha256"] in payloads:
            raise ValueError("duplicate module payload")
        layers = md["layers"]
        prefix = md.get("tensor_prefix", "model.layers")
        if (not isinstance(layers, list) or not layers or any(type(l) is not int or l < 0 for l in layers)
                or len(set(layers)) != len(layers) or prefix not in ("model.layers", "model.language_model.layers")):
            raise ValueError("invalid module layer layout")
        layout = (state["base_sha256"], prefix, tuple(sorted(layers)))
        if common is not None and layout != common:
            raise ValueError("modules must share source and layer layout")
        if common is None:
            target_shapes = _target_shapes(base, prefix, layers)
        common = layout
        for b in md["batches"]:
            if (not isinstance(b["batch_id"], str) or not IDENT.fullmatch(b["batch_id"])
                    or type(b["rank"]) is not int or b["rank"] < 1
                    or not isinstance(b.get("fact_ids"), list)
                    or any(not isinstance(f, str) or not f for f in b["fact_ids"])):
                raise ValueError("invalid module batch metadata")
        _check_factor_headers(payload, md["batches"], layers, target_shapes)
        names.add(name)
        payloads.add(state["deltas_sha256"])
        modules.append((name, manifest, payload, md, state))
    if sha256_file(spec) != spec_sha:
        raise ValueError("library spec changed")
    return base, spec, out, spec_sha, common, sorted(modules, key=lambda x: x[0])


def link_knowledge(base, spec, out):
    """Emit a portable standard bundle with namespaced original factors."""
    base, spec, out, spec_sha, common, modules = inspect_library(base, spec, out)
    base_sha, prefix, layers = common
    tensors, batches, origins = {}, [], []
    shapes = _target_shapes(base, prefix, layers)
    for name, manifest, payload, md, state in modules:
        raw = load_file(str(payload), device="cpu")
        expected_keys = {f"{b['batch_id']}.l{l}.{kind}" for b in md["batches"]
                         for l in layers for kind in ("R", "X")}
        if set(raw) != expected_keys:
            raise ValueError("module tensor keys mismatch")
        for b in md["batches"]:
            bid = b["batch_id"]
            linked_id = f"{name}__{bid}"
            for l in layers:
                r, x = (raw[f"{bid}.l{l}.{k}"] for k in ("R", "X"))
                if (r.ndim != 2 or x.ndim != 2 or r.shape[1] != b["rank"] or x.shape[0] != b["rank"]
                        or not r.is_floating_point() or not x.is_floating_point()
                        or not torch.isfinite(r).all() or not torch.isfinite(x).all()):
                    raise ValueError("invalid module factors")
                shape = (r.shape[0], x.shape[1])
                if shapes[l] != shape:
                    raise ValueError("module factor target shape mismatch")
                tensors[f"{linked_id}.l{l}.R"] = r.contiguous()
                tensors[f"{linked_id}.l{l}.X"] = x.contiguous()
            batches.append(dict(batch_id=linked_id, rank=b["rank"],
                                fact_ids=[f"{name}__{f}" for f in b["fact_ids"]]))
        origins.append(dict(name=name, manifest_sha256=state["manifest_sha256"],
                            deltas_sha256=state["deltas_sha256"], batches=state["active_batches"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".knowledge-link-", dir=out.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        sf = stage / "knowledge_deltas.safetensors"
        save_file(tensors, str(sf))
        doc = dict(version="1.0", base_sha256=base_sha, tensor_prefix=prefix, layers=list(layers),
                   deltas_file=sf.name, deltas_sha256=sha256_file(sf), batches=batches,
                   linked_from=origins, behavior_certified=False)
        manifest_out = stage / "knowledge_deltas.json"
        manifest_out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        from engine.repair_patch import model_id
        if model_id(base) != base_sha or sha256_file(spec) != spec_sha:
            raise RuntimeError("link input changed")
        for _, manifest, payload, _, state in modules:
            if sha256_file(manifest) != state["manifest_sha256"] or sha256_file(payload) != state["deltas_sha256"]:
                raise RuntimeError("module input changed")
        if out.exists():
            raise FileExistsError(f"output already exists: {out}")
        result = dict(base_sha256=base_sha, manifest_sha256=sha256_file(manifest_out),
                      deltas_sha256=doc["deltas_sha256"], batches=[b["batch_id"] for b in batches],
                      modules=origins, behavior_certified=False, written_to_disk=True)
        stage.rename(out)
    return result
