"""Conditional gating of a low-rank delta (round 54, spec 0.7 §9.19).

ALTER / Learn Then Edit (Li et al., arXiv:2612.16706): keep a
transplanted low-rank delta active on new-task inputs and suppress it
on old-task inputs; in their continual-learning protocol that cuts
forgetting 88-94%. WSP-Lang already had geometric preservation
(nullspace_project, round 48), composition (compose_deltas, 49) and
retention measurement (retention_gate, 51), but nothing conditional:
a delta either applies to every input or to none, and the round-54
gap demo shows an unconditional rank-1 write perturbing old-task keys
at 0.908x its new-task effect. There is no serving engine here that
applies per-input gating at inference, so this module is the gate
maths over key/activation dump files (the activation_covariance
.npy/.npz conventions) plus the gated-delta specification artifact a
future engine would consume. No forgetting-reduction claim is made
beyond the measured synthetic figures.

Gate: direction w = median(new) - median(old), normalised (median,
not mean, the round-53 lesson: outlier rows must not move the
origin). Score s(x) = w . x; soft gate g(x) = sigmoid((s(x) -
threshold) / temperature), so a gated delta applies as g(x) * dW x.
Default threshold is the midpoint of the two class-median scores;
default temperature is a quarter of the pooled fit-score standard
deviation, recorded either way. Held-out rows are every fifth row of
each class (deterministic, the activation_map convention); the fit
uses the rest. Separation is reported as held-out AUC (Mann-Whitney)
and accuracy at the threshold, and preservation as mean ||dW x||
ungated vs gated on held-out new/old keys, plus a threshold sweep.
"""

import ast
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

MIN_ROWS_PER_CLASS = 10


def _resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_matrix(path, what, key=None):
    """Load a 2-D matrix (.npy, or .npz preferred `key` else first
    array) as float64. Missing or malformed files fail loudly naming
    the file."""
    p = _resolve(path)
    if not p.exists():
        raise ValueError(f'{what} file not found for delta_gate: {path}')
    try:
        if p.suffix == '.npy':
            arr = np.load(p)
        elif p.suffix == '.npz':
            with np.load(p) as data:
                if not data.files:
                    raise ValueError(
                        f'delta_gate: no array found in {what} file {path}')
                arr = data[key] if key is not None and key in data.files \
                    else data[data.files[0]]
        else:
            raise ValueError(
                f'delta_gate: {what} file {path} is not a .npy/.npz file')
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f'delta_gate: cannot read {what} file {path}: {exc}') from exc
    if np.asarray(arr).dtype.kind not in 'fiu':
        raise ValueError(
            f'delta_gate: {what} dtype must be numeric, got '
            f'{np.asarray(arr).dtype} in {path}')
    return np.asarray(arr, dtype=np.float64)


def read_header(path, what, key=None):
    """Shape of a matrix file from its .npy header only (preferred
    `key` member for .npz, else first); no data rows are read. For
    dry runs and --check."""
    p = _resolve(path)
    if not p.exists():
        raise ValueError(f'{what} file not found for delta_gate: {path}')
    raw = open(p, 'rb')
    magic = raw.read(6)
    raw.seek(0)
    zf = None
    if magic == b'\x93NUMPY':
        stream = raw
    elif magic[:2] == b'PK':
        raw.close()
        zf = zipfile.ZipFile(p)
        members = [n for n in zf.namelist() if n.endswith('.npy')]
        if not members:
            zf.close()
            raise ValueError(
                f'delta_gate: no array found in {what} file {path}')
        member = f'{key}.npy' if key is not None and f'{key}.npy' in members \
            else members[0]
        stream = zf.open(member, 'r')
    else:
        raw.close()
        raise ValueError(
            f'delta_gate: {what} file {path} is not a .npy/.npz file')
    try:
        if stream.read(6) != b'\x93NUMPY':
            raise ValueError(
                f'delta_gate: {what} file {path} is not a .npy/.npz file')
        version = stream.read(2)
        if len(version) < 2:
            raise ValueError(
                f'delta_gate: truncated .npy header in {what} file {path}')
        len_bytes = 2 if version[0] == 1 else 4
        raw_len = stream.read(len_bytes)
        if len(raw_len) < len_bytes:
            raise ValueError(
                f'delta_gate: truncated .npy header in {what} file {path}')
        header_len = int.from_bytes(raw_len, 'little')
        header = stream.read(header_len)
        if len(header) < header_len:
            raise ValueError(
                f'delta_gate: truncated .npy header in {what} file {path}')
        info = ast.literal_eval(header.decode('latin1').strip())
        return tuple(info['shape'])
    finally:
        try:
            stream.close()
        except Exception:
            pass
        if zf is not None:
            zf.close()


def _check_keys(X, what):
    if X.ndim != 2 or X.shape[0] < 1 or X.shape[1] < 1:
        raise ValueError(
            f'delta_gate: {what} keys must be a non-empty 2-D array '
            f'(n_samples, d_in), got shape {X.shape}')
    if not np.all(np.isfinite(X)):
        raise ValueError(f'delta_gate: {what} keys contain non-finite values')
    if X.shape[0] < MIN_ROWS_PER_CLASS:
        raise ValueError(
            f'delta_gate: need at least {MIN_ROWS_PER_CLASS} {what} rows '
            f'for a deterministic held-out split (every fifth row), '
            f'got {X.shape[0]}')


def _split(X):
    held = np.arange(X.shape[0]) % 5 == 4
    return X[~held], X[held]


def auc(pos_scores, neg_scores):
    """Mann-Whitney AUC: P(score_new > score_old), ties count half."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        raise ValueError('delta_gate: AUC needs both classes non-empty')
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
                 / (pos.size * neg.size))


def gate_values(scores, threshold, temperature):
    z = (np.asarray(scores, dtype=np.float64) - threshold) / temperature
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def fit_delta_gate(delta, new_keys, old_keys, threshold=None,
                   temperature=None):
    """Fit the gate and measure separation + preservation.

    delta: (d_out, d_in); new_keys/old_keys: (n, d_in) key or
    activation samples for the new task (delta should apply) and the
    old task (delta should be suppressed). Returns a dict with the
    gate direction, threshold, temperature, held-out AUC/accuracy,
    mean gate per class, ungated vs gated mean ||dW x|| per class on
    held-out rows, and a threshold sweep. Degenerate data (class
    medians coincide) fails loudly: no direction separates them.
    """
    dW = np.asarray(delta, dtype=np.float64)
    if dW.ndim != 2 or dW.shape[0] < 1 or dW.shape[1] < 1:
        raise ValueError(
            f'delta_gate: delta must be a non-empty 2-D array '
            f'(d_out, d_in), got shape {dW.shape}')
    if not np.all(np.isfinite(dW)):
        raise ValueError('delta_gate: delta contains non-finite values')
    new_keys = np.asarray(new_keys, dtype=np.float64)
    old_keys = np.asarray(old_keys, dtype=np.float64)
    _check_keys(new_keys, 'new')
    _check_keys(old_keys, 'old')
    d_out, d_in = dW.shape
    for what, X in (('new', new_keys), ('old', old_keys)):
        if X.shape[1] != d_in:
            raise ValueError(
                f'delta_gate: {what} keys must be (n_samples, {d_in}) '
                f'to match the delta input dim, got shape {X.shape}')
    if temperature is not None and (
            not np.isfinite(temperature) or temperature <= 0):
        raise ValueError(
            f'delta_gate: temperature must be a positive finite number, '
            f'got {temperature!r}')
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError(
            f'delta_gate: threshold must be a finite number, '
            f'got {threshold!r}')

    new_fit, new_held = _split(new_keys)
    old_fit, old_held = _split(old_keys)
    med_new = np.median(new_fit, axis=0)
    med_old = np.median(old_fit, axis=0)
    direction = med_new - med_old
    norm = float(np.linalg.norm(direction))
    scale = float(np.linalg.norm(med_new) + np.linalg.norm(med_old))
    if norm <= 1e-12 * max(scale, 1.0):
        raise ValueError(
            'delta_gate: new/old class medians coincide '
            f'(separation {norm:.3e}); no gate direction separates '
            'these dumps')
    w = direction / norm

    fit_scores_new = new_fit @ w
    fit_scores_old = old_fit @ w
    if threshold is None:
        threshold = 0.5 * (float(np.median(fit_scores_new))
                           + float(np.median(fit_scores_old)))
    if temperature is None:
        pooled = np.concatenate([fit_scores_new, fit_scores_old])
        temperature = 0.25 * float(np.std(pooled))
        if temperature <= 0:
            raise ValueError(
                'delta_gate: fit scores have zero spread; cannot '
                'derive a gate temperature')

    held_scores_new = new_held @ w
    held_scores_old = old_held @ w
    held_auc = auc(held_scores_new, held_scores_old)
    held_accuracy = 0.5 * (
        float(np.mean(held_scores_new > threshold))
        + float(np.mean(held_scores_old <= threshold)))

    def _pert(X):
        return np.linalg.norm(X @ dW.T, axis=1)

    pert_new = _pert(new_held)
    pert_old = _pert(old_held)
    g_new = gate_values(held_scores_new, threshold, temperature)
    g_old = gate_values(held_scores_old, threshold, temperature)

    def _mean_ratio(gated, ungated):
        base = float(np.mean(ungated))
        return float(np.mean(gated) / base) if base > 0 else 0.0

    # Threshold sweep over the held-out score range: retained new-task
    # effect vs residual old-task perturbation as the gate tightens.
    lo = float(min(held_scores_new.min(), held_scores_old.min()))
    hi = float(max(held_scores_new.max(), held_scores_old.max()))
    sweep_thresholds = np.linspace(lo, hi, 21)
    sweep_new = np.array([
        _mean_ratio(gate_values(held_scores_new, t, temperature)
                    * pert_new, pert_new) for t in sweep_thresholds])
    sweep_old = np.array([
        _mean_ratio(gate_values(held_scores_old, t, temperature)
                    * pert_old, pert_old) for t in sweep_thresholds])

    return {
        'gate_direction': w,
        'threshold': float(threshold),
        'temperature': float(temperature),
        'class_separation': norm,
        'd_out': int(d_out), 'd_in': int(d_in),
        'n_new': int(new_keys.shape[0]), 'n_old': int(old_keys.shape[0]),
        'n_new_heldout': int(new_held.shape[0]),
        'n_old_heldout': int(old_held.shape[0]),
        'heldout_auc': held_auc,
        'heldout_accuracy': held_accuracy,
        'gate_mean_new_heldout': float(np.mean(g_new)),
        'gate_mean_old_heldout': float(np.mean(g_old)),
        'perturbation_new_ungated': float(np.mean(pert_new)),
        'perturbation_new_gated': float(np.mean(g_new * pert_new)),
        'perturbation_old_ungated': float(np.mean(pert_old)),
        'perturbation_old_gated': float(np.mean(g_old * pert_old)),
        'retained_new_ratio': _mean_ratio(g_new * pert_new, pert_new),
        'residual_old_ratio': _mean_ratio(g_old * pert_old, pert_old),
        'sweep_thresholds': sweep_thresholds,
        'sweep_retained_new_ratio': sweep_new,
        'sweep_residual_old_ratio': sweep_old,
    }
