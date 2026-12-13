"""Paired evaluation with same-size random-edit controls (round 55).

Candidate 3 of the 2026-12-12 research: "Can Weight-Space
Programming Misalign LLMs?" (arXiv:2612.15908) evaluates an edit as
a paired change against the original weights on sealed prompts,
with same-size random-edit controls (1 of 36 random controls
produced the target effect, on a single prompt) and an accuracy
cost measured where the target behaviour is absent (median
-10.4/-5.2/-7.3 pp on Qwen2.5-Instruct 1.5B/3B/7B; their figures,
not claimed here). WSP-Lang had the paired half (retention_gate,
round 51: target vs retention surprisal deltas before/after) but
no control distribution, so a delta could not be told apart from
what any same-size random perturbation would have done.

This module is the tested maths/detection half; the op in
engine/wsplang_ops.py runs the models:

- ``changed_tensors`` compares two SafeTensors model dirs tensor by
  tensor (single file or sharded) and reports which tensors differ
  and by how much (Frobenius norm of the difference). The random
  controls perturb exactly those tensors, each with a Gaussian
  delta rescaled to the same Frobenius norm as the real edit's
  delta on that tensor: same tensors, same size, random direction.
- ``paired_stats`` places the real edit's per-text surprisal
  deltas against the control distribution: mean delta, fraction of
  texts improved (delta < 0), control mean deltas, the percentile
  of the real mean among control means (fraction of controls with
  mean <= real mean) and its z-score against the control means.
"""

from pathlib import Path

import numpy as np


def _safetensors_files(model_dir):
    """SafeTensors shard files of a model dir, sorted; loud if none."""
    p = Path(model_dir)
    files = sorted(p.glob("*.safetensors"))
    if not files:
        raise ValueError(
            f'paired_eval: no .safetensors files in model directory: {model_dir}')
    return files


def _tensor_index(model_dir):
    """Map tensor name -> shard path for a model dir (headers only)."""
    from safetensors import safe_open

    index = {}
    for shard in _safetensors_files(model_dir):
        with safe_open(str(shard), framework="pt") as handle:
            for name in handle.keys():
                if name in index:
                    raise ValueError(
                        f'paired_eval: tensor {name!r} appears in two shards '
                        f'of {model_dir}')
                index[name] = shard
    return index


def changed_tensors(model_dir, model_after_dir):
    """Tensors that differ between two SafeTensors model dirs.

    Returns a list of dicts {name, shape, delta_norm, base_norm}
    sorted by name, comparing values exactly (bitwise via torch
    equal on the stored dtype). Tensor sets must match exactly: a
    tensor present on one side only fails naming it, since a
    same-size control is undefined for an added/removed tensor.
    """
    import torch
    from safetensors import safe_open

    index_a = _tensor_index(model_dir)
    index_b = _tensor_index(model_after_dir)
    only_a = sorted(set(index_a) - set(index_b))
    only_b = sorted(set(index_b) - set(index_a))
    if only_a or only_b:
        raise ValueError(
            'paired_eval: tensor sets differ between model and '
            f'model_after (only in model: {only_a[:5]}, only in '
            f'model_after: {only_b[:5]}); a same-size random control '
            'is undefined for added/removed tensors')
    changed = []
    handles = {}
    try:
        for name in sorted(index_a):
            for tag, index in (("a", index_a), ("b", index_b)):
                shard = index[name]
                if (tag, shard) not in handles:
                    handles[(tag, shard)] = safe_open(str(shard), framework="pt")
            ta = handles[("a", index_a[name])].get_tensor(name)
            tb = handles[("b", index_b[name])].get_tensor(name)
            if ta.shape != tb.shape:
                raise ValueError(
                    f'paired_eval: tensor {name!r} shape differs between '
                    f'model {tuple(ta.shape)} and model_after '
                    f'{tuple(tb.shape)}')
            if torch.equal(ta, tb):
                continue
            delta = tb.to(torch.float64) - ta.to(torch.float64)
            changed.append({
                "name": name,
                "shape": tuple(ta.shape),
                "delta_norm": float(delta.norm()),
                "base_norm": float(ta.to(torch.float64).norm()),
            })
    finally:
        for handle in handles.values():
            handle.__exit__(None, None, None)
    return changed


def random_delta(shape, norm, generator):
    """Gaussian delta of the given shape rescaled to Frobenius norm
    ``norm`` (float32 torch tensor), drawn from ``generator`` so a
    seed reproduces the control exactly."""
    import torch

    if norm < 0 or not np.isfinite(norm):
        raise ValueError(f'paired_eval: control norm must be finite and >= 0, got {norm}')
    delta = torch.randn(shape, generator=generator, dtype=torch.float32)
    current = float(delta.norm())
    if current == 0.0:
        raise ValueError('paired_eval: degenerate random draw (zero norm)')
    return delta * (float(norm) / current)


def paired_stats(real_deltas, control_deltas):
    """Place a real edit's per-text deltas against random controls.

    ``real_deltas`` is (n_texts,), ``control_deltas`` is
    (n_controls, n_texts), all surprisal deltas in nats versus the
    original model (negative = improved). Returns mean delta,
    fraction improved, control mean deltas with their mean/std,
    the percentile of the real mean among control means (fraction
    of controls whose mean delta is <= the real mean delta: near 0
    means the real edit improved more than almost every same-size
    random edit; near 1 means it degraded more), and the z-score
    of the real mean against the control means (0.0 when the
    control means have zero spread, e.g. a single control).
    """
    real = np.asarray(real_deltas, dtype=np.float64)
    controls = np.asarray(control_deltas, dtype=np.float64)
    if real.ndim != 1 or real.size == 0:
        raise ValueError(f'paired_eval: real deltas must be a non-empty 1-D array, got shape {real.shape}')
    if controls.ndim != 2 or controls.shape[0] == 0 or controls.shape[1] != real.size:
        raise ValueError(
            f'paired_eval: control deltas must be (n_controls, {real.size}), '
            f'got shape {controls.shape}')
    if not (np.all(np.isfinite(real)) and np.all(np.isfinite(controls))):
        raise ValueError('paired_eval: deltas must be finite')
    real_mean = float(real.mean())
    control_means = controls.mean(axis=1)
    control_mean = float(control_means.mean())
    control_std = float(control_means.std())
    return {
        "mean_delta": real_mean,
        "fraction_improved": float((real < 0).mean()),
        "worst_delta": float(real.max()),
        "control_means": control_means,
        "control_mean": control_mean,
        "control_std": control_std,
        "control_fraction_improved": float((controls < 0).mean()),
        "percentile": float((control_means <= real_mean).mean()),
        "z_score": float((real_mean - control_mean) / control_std) if control_std > 0 else 0.0,
    }
