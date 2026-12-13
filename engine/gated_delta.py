"""Serving a gated delta per input (round 56, spec 0.7 §9.21).

Round 54 (delta_gate, ALTER arXiv:2612.16706) only *specified* the
gated delta: its artifact (.npz, gate_direction first key, then
threshold, temperature and the delta itself) was written by one op
and read by nothing, so the forgetting reduction ALTER reports
(88-94% in their protocol; their figure, not claimed here) could
neither be applied nor measured. This module is the serving half
plus the claim arithmetic; the op in engine/wsplang_ops.py runs the
model and the three-arm measurement.

- ``load_gate_artifact`` reads and validates a delta_gate artifact:
  gate_direction (d_in,) finite and non-zero, delta (d_out, d_in)
  finite, threshold finite, temperature positive finite. Anything
  else fails loudly naming the file and the offending key.
- ``GatedDeltaHook`` attaches to one nn.Linear of a loaded model
  and adds g(x) * (x @ dW.T) to its output, where x is the
  linear's input and g(x) = sigmoid((w.x - threshold)/temperature)
  is computed per token position. Per-token, not per-prompt: the
  gate reads the same input the delta acts on, so no sequence-level
  decision or cache invalidation is needed in a full forward pass;
  the cost is that a prompt whose early tokens look like the old
  task gets the delta suppressed on those tokens even if later
  tokens are new-task. ``gate_override=0`` returns the module
  output untouched (the base model exactly); ``gate_override=1``
  adds the full delta term (the ungated delta exactly, as this
  hook defines it: Wx + dW x, which differs from (W + dW)x only by
  floating-point association). The hook never writes weights; it
  is removed on exit. Gate statistics (mean gate over token
  positions seen) accumulate for reporting.
- ``forgetting_verdict`` is the pre-registered claim rule: a
  forgetting reduction is claimed only if the gated arm's mean
  retention surprisal delta is below the ungated arm's AND below
  the mean of the same-norm random-control retention deltas
  (paired_eval convention, round 55: ungated Gaussian deltas of
  the same Frobenius norm on the same tensor). Otherwise the
  verdict is negative, however good the gate looked on dumps.
"""

import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_KEYS = ("gate_direction", "threshold", "temperature", "delta")


def _resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _check_spec(spec, path):
    w = np.asarray(spec["gate_direction"], dtype=np.float64)
    dW = np.asarray(spec["delta"], dtype=np.float64)
    if w.ndim != 1 or w.shape[0] < 1:
        raise ValueError(
            f'gated_delta_eval: gate_direction in {path} must be a '
            f'non-empty 1-D array (d_in,), got shape {w.shape}')
    if not np.all(np.isfinite(w)):
        raise ValueError(
            f'gated_delta_eval: gate_direction in {path} contains '
            'non-finite values')
    if float(np.linalg.norm(w)) == 0.0:
        raise ValueError(
            f'gated_delta_eval: gate_direction in {path} is the zero '
            'vector; no input can open this gate')
    if dW.ndim != 2 or dW.shape[0] < 1 or dW.shape[1] < 1:
        raise ValueError(
            f'gated_delta_eval: delta in {path} must be a non-empty '
            f'2-D array (d_out, d_in), got shape {dW.shape}')
    if not np.all(np.isfinite(dW)):
        raise ValueError(
            f'gated_delta_eval: delta in {path} contains non-finite values')
    if dW.shape[1] != w.shape[0]:
        raise ValueError(
            f'gated_delta_eval: delta in {path} has d_in={dW.shape[1]} '
            f'but gate_direction has length {w.shape[0]}')
    threshold = float(spec["threshold"])
    temperature = float(spec["temperature"])
    if not np.isfinite(threshold):
        raise ValueError(
            f'gated_delta_eval: threshold in {path} must be finite, '
            f'got {threshold}')
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError(
            f'gated_delta_eval: temperature in {path} must be a '
            f'positive finite number, got {temperature}')
    return {"gate_direction": w, "delta": dW,
            "threshold": threshold, "temperature": temperature,
            "d_out": int(dW.shape[0]), "d_in": int(dW.shape[1]),
            "delta_norm": float(np.linalg.norm(dW))}


def load_gate_artifact(path):
    """Load and validate a delta_gate artifact (.npz). Missing file,
    missing keys and malformed values fail loudly naming them."""
    p = _resolve(path)
    if not p.is_file():
        raise ValueError(f'Gate artifact not found for gated_delta_eval: {path}')
    if p.suffix != ".npz":
        raise ValueError(
            f'gated_delta_eval: gate artifact {path} is not a .npz file '
            '(the delta_gate out= artifact)')
    try:
        with np.load(p) as data:
            missing = [k for k in REQUIRED_KEYS if k not in data.files]
            if missing:
                raise ValueError(
                    f'gated_delta_eval: gate artifact {path} is missing '
                    f'required key(s) {missing} (delta_gate writes '
                    'gate_direction, threshold, temperature, delta)')
            spec = {k: data[k] for k in REQUIRED_KEYS}
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f'gated_delta_eval: cannot read gate artifact {path}: {exc}') from exc
    for key in ("threshold", "temperature"):
        arr = np.asarray(spec[key])
        if arr.size != 1 or arr.dtype.kind not in "fiu":
            raise ValueError(
                f'gated_delta_eval: {key} in {path} must be a single '
                f'number, got shape {arr.shape} dtype {arr.dtype}')
        spec[key] = float(arr)
    for key in ("gate_direction", "delta"):
        if np.asarray(spec[key]).dtype.kind not in "fiu":
            raise ValueError(
                f'gated_delta_eval: {key} in {path} must be numeric, '
                f'got dtype {np.asarray(spec[key]).dtype}')
    return _check_spec(spec, path)


def read_gate_header(path):
    """Shapes/keys of a gate artifact from .npz member headers only
    (no array data read), for dry runs and --check. Missing file or
    missing required keys fail loudly naming them."""
    from engine import delta_gate as dgate

    p = _resolve(path)
    if not p.is_file():
        raise ValueError(f'Gate artifact not found for gated_delta_eval: {path}')
    if p.suffix != ".npz":
        raise ValueError(
            f'gated_delta_eval: gate artifact {path} is not a .npz file '
            '(the delta_gate out= artifact)')
    try:
        with zipfile.ZipFile(p) as zf:
            members = {n[:-4] for n in zf.namelist() if n.endswith(".npy")}
    except Exception as exc:
        raise ValueError(
            f'gated_delta_eval: cannot read gate artifact {path}: {exc}') from exc
    missing = [k for k in REQUIRED_KEYS if k not in members]
    if missing:
        raise ValueError(
            f'gated_delta_eval: gate artifact {path} is missing '
            f'required key(s) {missing} (delta_gate writes '
            'gate_direction, threshold, temperature, delta)')
    shapes = {k: dgate.read_header(path, "Gate", key=k)
              for k in ("gate_direction", "delta")}
    w_shape, d_shape = shapes["gate_direction"], shapes["delta"]
    if len(w_shape) != 1 or w_shape[0] < 1:
        raise ValueError(
            f'gated_delta_eval: gate_direction in {path} must be a '
            f'non-empty 1-D array (d_in,), got shape {w_shape}')
    if len(d_shape) != 2 or d_shape[0] < 1 or d_shape[1] < 1:
        raise ValueError(
            f'gated_delta_eval: delta in {path} must be a non-empty '
            f'2-D array (d_out, d_in), got shape {d_shape}')
    if d_shape[1] != w_shape[0]:
        raise ValueError(
            f'gated_delta_eval: delta in {path} has d_in={d_shape[1]} '
            f'but gate_direction has length {w_shape[0]}')
    return {"d_out": int(d_shape[0]), "d_in": int(d_shape[1])}


class GatedDeltaHook:
    """Context manager: apply g(x) * dW x on one nn.Linear's output.

    ``spec`` is a validated dict from load_gate_artifact (or the same
    keys built by hand; it is re-validated). ``delta_override``
    replaces the artifact delta (same shape) — how same-norm random
    controls run through the identical serving path.
    ``gate_override`` in [0, 1] forces the gate: 0 reproduces the
    base module exactly, 1 the ungated delta exactly. Mean gate
    over token positions is available as ``gate_mean`` after use
    (None if no forward ran, or the override value)."""

    def __init__(self, module, spec, gate_override=None, delta_override=None,
                 module_name="<module>"):
        import torch

        self._torch = torch
        spec = _check_spec(spec, "<spec>")
        if delta_override is not None:
            dW = np.asarray(delta_override, dtype=np.float64)
            if dW.shape != spec["delta"].shape:
                raise ValueError(
                    f'gated_delta_eval: delta_override shape {dW.shape} '
                    f"does not match artifact delta shape {spec['delta'].shape}")
            if not np.all(np.isfinite(dW)):
                raise ValueError(
                    'gated_delta_eval: delta_override contains non-finite values')
            spec = {**spec, "delta": dW,
                    "delta_norm": float(np.linalg.norm(dW))}
        if gate_override is not None:
            gate_override = float(gate_override)
            if not np.isfinite(gate_override) or not 0.0 <= gate_override <= 1.0:
                raise ValueError(
                    f'gated_delta_eval: gate_override must be in [0, 1], '
                    f'got {gate_override}')
        if not isinstance(module, torch.nn.Linear):
            raise ValueError(
                f'gated_delta_eval: module {module_name!r} is a '
                f'{type(module).__name__}, not an nn.Linear; the gated '
                'delta applies to a linear tensor')
        if module.in_features != spec["d_in"] or module.out_features != spec["d_out"]:
            raise ValueError(
                f'gated_delta_eval: delta shape ({spec["d_out"]}, '
                f'{spec["d_in"]}) does not match module {module_name!r} '
                f'(out_features={module.out_features}, '
                f'in_features={module.in_features})')
        self.module = module
        self.module_name = module_name
        self.spec = spec
        self.gate_override = gate_override
        self._handle = None
        self._gate_sum = 0.0
        self._gate_count = 0

    def reset_stats(self):
        self._gate_sum = 0.0
        self._gate_count = 0

    @property
    def gate_mean(self):
        if self.gate_override is not None:
            return float(self.gate_override)
        if self._gate_count == 0:
            return None
        return self._gate_sum / self._gate_count

    def _hook(self, module, inputs, output):
        torch = self._torch
        if self.gate_override == 0.0:
            return output
        x = inputs[0]
        if x.shape[-1] != self.spec["d_in"]:
            raise ValueError(
                f'gated_delta_eval: input to {self.module_name!r} has '
                f'last dim {x.shape[-1]}, gate expects {self.spec["d_in"]}')
        dW = torch.as_tensor(self.spec["delta"], dtype=x.dtype, device=x.device)
        term = x @ dW.T
        if self.gate_override is not None:
            return output + self.gate_override * term
        w = torch.as_tensor(self.spec["gate_direction"], dtype=torch.float64,
                            device=x.device)
        scores = x.to(torch.float64) @ w
        z = (scores - self.spec["threshold"]) / self.spec["temperature"]
        g = torch.sigmoid(z.clamp(-60.0, 60.0))
        if not bool(torch.all(torch.isfinite(g))):
            raise ValueError(
                f'gated_delta_eval: non-finite gate values at '
                f'{self.module_name!r}; input activations are not finite')
        self._gate_sum += float(g.sum())
        self._gate_count += int(g.numel())
        return output + (g.to(x.dtype).unsqueeze(-1) * term)

    def __enter__(self):
        self._handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False


def forgetting_verdict(gated_retention_mean, ungated_retention_mean,
                       control_retention_means):
    """Pre-registered claim rule (see module docstring). Returns the
    two comparisons and the combined claim flag; all inputs must be
    finite, controls non-empty."""
    controls = np.asarray(control_retention_means, dtype=np.float64)
    if controls.ndim != 1 or controls.size == 0:
        raise ValueError(
            'gated_delta_eval: control retention means must be a '
            f'non-empty 1-D array, got shape {controls.shape}')
    vals = [float(gated_retention_mean), float(ungated_retention_mean)]
    if not np.all(np.isfinite(vals)) or not np.all(np.isfinite(controls)):
        raise ValueError('gated_delta_eval: verdict inputs must be finite')
    beats_ungated = vals[0] < vals[1]
    beats_controls = vals[0] < float(controls.mean())
    return {
        "gated_beats_ungated_retention": bool(beats_ungated),
        "gated_beats_controls_retention": bool(beats_controls),
        "forgetting_reduction_claimed": bool(beats_ungated and beats_controls),
        "control_retention_mean": float(controls.mean()),
    }
