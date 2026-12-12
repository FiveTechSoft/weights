"""Post-cast, local matrix norm guard for staged SafeTensors candidates."""
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open


def validate_relative_cap(value):
    cap = float(value)
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("relative weight cap must be finite and nonnegative")
    return cap


def _shard(folder, name):
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        shard = json.loads(index.read_text(encoding="utf-8"))["weight_map"].get(name)
    else:
        shard = "model.safetensors"
    if (not isinstance(shard, str) or Path(shard).name != shard
            or not shard.endswith(".safetensors")):
        raise ValueError(f"invalid or missing shard for {name}")
    return folder / shard


def _measure(av, bv, shape, name, cap):
    # Bound temporary norm buffers independently of row count.
    chunk = max(1, min(256, 262144 // shape[1]))
    base_parts, change_parts = [], []
    for start in range(0, shape[0], chunk):
        end = min(start + chunk, shape[0])
        w0 = av[start:end, :].double()
        w1 = bv[start:end, :].double()
        if not torch.isfinite(w0).all() or not torch.isfinite(w1).all():
            raise ValueError(f"nonfinite stored weights: {name}")
        base_parts.append(float(w0.square().sum()))
        change_parts.append(float((w1 - w0).square().sum()))
    source_norm = math.sqrt(math.fsum(base_parts))
    delta_norm = math.sqrt(math.fsum(change_parts))
    if not math.isfinite(source_norm) or not math.isfinite(delta_norm):
        raise ValueError(f"nonfinite stored norm: {name}")
    relative = delta_norm/source_norm if source_norm else (0. if delta_norm == 0 else None)
    passed = relative is not None and math.isfinite(relative) and relative <= cap
    return dict(source_norm=source_norm, actual_delta_norm=delta_norm,
                relative_delta_norm=relative, passed=passed)


def audit_weight_budget(base, candidate, manifest, relative_cap):
    """Check actual stored matrix differences, not represented factor norms.

    Read row blocks, accumulate squared Frobenius norms in FP64. This
    guard covers the declared down_proj matrices of the existing writer,
    not all parameters, function preservation, or quantized GGUF files.
    Zero source norm permits only an exactly unchanged matrix.
    """
    cap = validate_relative_cap(relative_cap)
    base, candidate = Path(base), Path(candidate)
    prefix = manifest.get("tensor_prefix", "model.layers")
    layers = manifest["layers"]
    if (prefix not in ("model.layers", "model.language_model.layers")
            or not isinstance(layers, list) or not layers
            or any(type(l) is not int or l < 0 for l in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("invalid budget target layout")
    matrices = {}
    for layer in sorted(layers):
        name = f"{prefix}.{layer}.mlp.down_proj.weight"
        with safe_open(str(_shard(base, name)), framework="pt", device="cpu") as a, \
             safe_open(str(_shard(candidate, name)), framework="pt", device="cpu") as b:
            if name not in a.keys() or name not in b.keys():
                raise ValueError(f"missing budget target: {name}")
            av, bv = a.get_slice(name), b.get_slice(name)
            shape = av.get_shape()
            if (len(shape) != 2 or min(shape) <= 0 or shape != bv.get_shape()
                    or av.get_dtype() != bv.get_dtype()
                    or av.get_dtype() not in ("F16", "BF16", "F32", "F64")):
                raise ValueError(f"budget target layout mismatch: {name}")
            matrices[name] = _measure(av, bv, shape, name, cap)
    return dict(relative_weight_cap=cap, matrices=matrices,
                passed=all(m["passed"] for m in matrices.values()),
                behavior_certified=False)


@torch.no_grad()
def preview_weight_budget(base, manifest, payload, active_batches, relative_cap):
    """Simulate canonical FP64 sum and destination cast on one matrix at a time.

    Caller must bind inputs and canonical batch order via materialization
    preflight. This is a read-only preview; post-publication-stage audit remains
    mandatory. No checkpoint is created, and no behavioral claim is made.
    """
    from safetensors.torch import load_file

    cap = validate_relative_cap(relative_cap)
    base = Path(base)
    prefix = manifest.get("tensor_prefix", "model.layers")
    layers = manifest["layers"]
    if (prefix not in ("model.layers", "model.language_model.layers")
            or not isinstance(layers, list) or not layers
            or any(type(l) is not int or l < 0 for l in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError("invalid budget target layout")
    batches = {b["batch_id"]: b for b in manifest["batches"]}
    factors = load_file(str(payload), device="cpu") if active_batches else {}
    matrices = {}
    for layer in sorted(layers):
        name = f"{prefix}.{layer}.mlp.down_proj.weight"
        with safe_open(str(_shard(base, name)), framework="pt", device="cpu") as sf:
            if name not in sf.keys():
                raise ValueError(f"missing budget target: {name}")
            w = sf.get_tensor(name)
        if w.ndim != 2 or min(w.shape) <= 0 or not w.is_floating_point() or not torch.isfinite(w).all():
            raise ValueError(f"invalid source weights: {name}")
        acc = None
        for bid in active_batches:
            rank = batches[bid]["rank"]
            r, x = (factors[f"{bid}.l{layer}.{kind}"] for kind in ("R","X"))
            if (type(rank) is not int or rank < 1 or r.shape != (w.shape[0], rank)
                    or x.shape != (rank, w.shape[1]) or not r.is_floating_point()
                    or not x.is_floating_point() or not torch.isfinite(r).all()
                    or not torch.isfinite(x).all()):
                raise ValueError(f"invalid low-rank factors for {bid} layer {layer}")
            dw = r.double() @ x.double()
            acc = dw if acc is None else acc + dw
        predicted = w if acc is None else (w.double() + acc).to(w.dtype)
        if acc is not None and not torch.isfinite(acc).all():
            raise ValueError(f"nonfinite combined delta: {name}")
        matrices[name] = _measure(w, predicted, w.shape, name, cap)
        del w, predicted, acc
    return dict(relative_weight_cap=cap, matrices=matrices,
                passed=all(m["passed"] for m in matrices.values()),
                behavior_certified=False, preview_only=True)
