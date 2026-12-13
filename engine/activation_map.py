"""Cross-model activation mapping with outlier-direction capping
(round 53, spec 0.7 §9.18).

Plato's Key style mapping (Latent One, X post 2026-12-12): fit a
rotation mapping donor hidden states into recipient hidden states from
paired activation dumps (row i of the donor dump pairs with row i of
the recipient dump). Their fitted map had one direction at least
12,551x stronger than any other, set by 8 of 155 facts whose hidden
states were >100x typical norms, carrying no transferred answers;
capping that direction to the next direction's size improved answer
transfer 23.3 -> 25.6/34 mean across seeds. Activation extraction and
live patching in a serving harness do not exist in WSP-Lang yet, so
this module is the mapping maths over dump files (the
activation_covariance .npy/.npz conventions), nothing more.

Formulation: centre both dumps by their fit-split medians (median, not
mean: the outlier rows under study must not shift the origin), take
the SVD of the cross-covariance M = X^T Y, optionally truncate to a
low-dimensional basis of its top components (basis_dim, their 13-dim
basis), and form W = U diag(g) Vt from the retained components. With
basis_dim = min(d1, d2) this is exactly the orthogonal Procrustes
rotation. The singular spectrum s of M is where outlier dominance
lives: dominance ratio s_i / s_{i+1}.
Capping attenuates the gain of a dominant direction,
g_i = min(1, cap_multiple * s_{i+1} / s_i), so cap_multiple=1 caps a
direction to the next direction's relative size (the Latent One
form); gains never exceed 1, capping never amplifies. Without
cap_multiple every gain is 1 and W is the plain rotation.

Held-out rows are every fifth row (index % 5 == 4), deterministic;
the fit uses the rest. Residuals are relative Frobenius
||X W - Y||_F / ||Y||_F on centred rows, reported uncapped and
capped, fit and held-out. Leverage reports how few fit rows drive
the top direction (share of squared scores along it, each side).
"""

import ast
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_dump(path, what):
    """Load a paired activation dump (.npy, or first array of .npz,
    the activation_covariance convention) as float64. Missing or
    malformed files fail loudly naming the file."""
    p = _resolve(path)
    if not p.exists():
        raise ValueError(f'{what} file not found for activation_map: {path}')
    try:
        if p.suffix == '.npy':
            arr = np.load(p)
        elif p.suffix == '.npz':
            with np.load(p) as data:
                if not data.files:
                    raise ValueError(
                        f'activation_map: no array found in {what} file {path}')
                arr = data[data.files[0]]
        else:
            raise ValueError(
                f'activation_map: {what} file {path} is not a .npy/.npz '
                'activations file')
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f'activation_map: cannot read {what} file {path}: {exc}') from exc
    if np.asarray(arr).dtype.kind not in 'fiu':
        raise ValueError(
            f'activation_map: {what} dtype must be numeric, got '
            f'{np.asarray(arr).dtype} in {path}')
    return np.asarray(arr, dtype=np.float64)


def read_dump_header(path, what):
    """Shape/dtype of a dump from its .npy header only (first array
    for .npz); no data rows are read. For dry runs and --check."""
    p = _resolve(path)
    if not p.exists():
        raise ValueError(f'{what} file not found for activation_map: {path}')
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
                f'activation_map: no array found in {what} file {path}')
        stream = zf.open(members[0], 'r')
    else:
        raw.close()
        raise ValueError(
            f'activation_map: {what} file {path} is not a .npy/.npz '
            'activations file')
    try:
        if stream.read(6) != b'\x93NUMPY':
            raise ValueError(
                f'activation_map: {what} file {path} is not a .npy/.npz '
                'activations file')
        version = stream.read(2)
        if len(version) < 2:
            raise ValueError(
                f'activation_map: truncated .npy header in {what} file {path}')
        len_bytes = 2 if version[0] == 1 else 4
        raw_len = stream.read(len_bytes)
        if len(raw_len) < len_bytes:
            raise ValueError(
                f'activation_map: truncated .npy header in {what} file {path}')
        header_len = int.from_bytes(raw_len, 'little')
        header = stream.read(header_len)
        if len(header) < header_len:
            raise ValueError(
                f'activation_map: truncated .npy header in {what} file {path}')
        try:
            meta = ast.literal_eval(header.decode('latin1').strip())
            dtype = np.dtype(meta['descr'])
            shape = tuple(int(s) for s in meta['shape'])
        except Exception as exc:
            raise ValueError(
                f'activation_map: malformed .npy header in {what} file '
                f'{path}: {exc}') from exc
    finally:
        stream.close()
        if zf is not None:
            zf.close()
    if dtype.kind not in 'fiu':
        raise ValueError(
            f'activation_map: {what} dtype must be numeric, got {dtype} '
            f'in {path}')
    return shape, dtype


def dominance_ratios(spectrum):
    """s_i / s_{i+1} for i < len(s)-1; inf where the next singular
    value is 0 and this one is not, 1.0 where both are 0."""
    s = np.asarray(spectrum, dtype=np.float64)
    if s.size < 2:
        return np.zeros(0, dtype=np.float64)
    ratios = np.ones(s.size - 1, dtype=np.float64)
    nz = s[1:] > 0
    ratios[nz] = s[:-1][nz] / s[1:][nz]
    ratios[~nz & (s[:-1] > 0)] = np.inf
    return ratios


def cap_gains(spectrum, cap_multiple):
    """Per-direction gains attenuating dominant directions:
    g_i = min(1, cap_multiple * s_{i+1} / s_i), last gain 1.
    cap_multiple=1 caps each direction to the next one's relative
    size. Gains are in (0, 1]; capping never amplifies."""
    if cap_multiple is None or not np.isfinite(cap_multiple) \
            or cap_multiple <= 0:
        raise ValueError(
            f'activation_map: cap_multiple must be a positive finite '
            f'number, got {cap_multiple!r}')
    s = np.asarray(spectrum, dtype=np.float64)
    gains = np.ones(s.size, dtype=np.float64)
    if s.size >= 2:
        pos = s[:-1] > 0
        gains[:-1][pos] = np.minimum(
            1.0, cap_multiple * s[1:][pos] / s[:-1][pos])
    return gains


def _leverage(scores, row_indices, top=8):
    """How few rows drive one direction: shares of squared scores."""
    energy = scores ** 2
    total = float(energy.sum())
    if total <= 0:
        return {'max_share': 0.0, 'rows_to_half': 0,
                'top_rows': [], 'top_shares': []}
    share = energy / total
    order = np.argsort(share)[::-1]
    cum = np.cumsum(share[order])
    return {
        'max_share': float(share[order[0]]),
        'rows_to_half': int((cum < 0.5).sum() + 1),
        'top_rows': [int(row_indices[i]) for i in order[:top]],
        'top_shares': [float(share[i]) for i in order[:top]],
    }


def _rel_residual(Xc, Yc, W):
    denom = float(np.linalg.norm(Yc))
    if denom == 0:
        return 0.0
    return float(np.linalg.norm(Xc @ W - Yc) / denom)


def fit_activation_map(X, Y, basis_dim=None, cap_multiple=None):
    """Fit the donor->recipient rotation from paired dumps X (n, d1),
    Y (n, d2). Returns a dict with the map (capped if cap_multiple
    given, else the plain rotation), the uncapped map, spectrum,
    dominance ratios, gains, leverage and fit/held-out residuals.
    Raises ValueError naming the problem on unpaired, non-finite or
    otherwise unusable dumps."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    for name, A in (('donor', X), ('recipient', Y)):
        if A.ndim != 2 or A.shape[0] < 1 or A.shape[1] < 1:
            raise ValueError(
                f'activation_map: {name} dump must be a non-empty 2-D '
                f'array (n_samples, dim), got shape {A.shape}')
        if not np.all(np.isfinite(A)):
            raise ValueError(
                f'activation_map: {name} dump contains non-finite values')
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f'activation_map: paired dumps must have the same row count, '
            f'donor has {X.shape[0]} rows and recipient has {Y.shape[0]} '
            f'rows (shapes {X.shape} vs {Y.shape})')
    n, d1 = X.shape
    d2 = Y.shape[1]
    if n < 10:
        raise ValueError(
            f'activation_map: need at least 10 paired rows for a '
            f'deterministic held-out split (every fifth row), got {n}')
    max_basis = min(d1, d2)
    if basis_dim is None:
        basis_dim = max_basis
    if int(basis_dim) != basis_dim or not 1 <= int(basis_dim) <= max_basis:
        raise ValueError(
            f'activation_map: basis_dim must be an integer in '
            f'[1, {max_basis}] for dims {d1}x{d2}, got {basis_dim!r}')
    basis_dim = int(basis_dim)
    if cap_multiple is not None:
        # validated again in cap_gains; fail before any fitting
        if not np.isfinite(cap_multiple) or cap_multiple <= 0:
            raise ValueError(
                f'activation_map: cap_multiple must be a positive finite '
                f'number, got {cap_multiple!r}')

    held_mask = np.arange(n) % 5 == 4
    fit_idx = np.nonzero(~held_mask)[0]
    held_idx = np.nonzero(held_mask)[0]
    Xf, Yf = X[fit_idx], Y[fit_idx]
    Xh, Yh = X[held_idx], Y[held_idx]
    donor_center = np.median(Xf, axis=0)
    recipient_center = np.median(Yf, axis=0)
    Xfc, Yfc = Xf - donor_center, Yf - recipient_center
    Xhc, Yhc = Xh - donor_center, Yh - recipient_center

    # SVD of the cross-covariance; basis_dim truncates to its top
    # components. Full basis is exactly orthogonal Procrustes.
    M = Xfc.T @ Yfc
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    U, s, Vt = U[:, :basis_dim], s[:basis_dim], Vt[:basis_dim]
    gains = (cap_gains(s, cap_multiple) if cap_multiple is not None
             else np.ones_like(s))
    W_uncapped = U @ Vt
    W = U @ np.diag(gains) @ Vt

    # Unconstrained linear reference (least squares on the fit split):
    # the rotation is a constrained map, and the report says what the
    # constraint costs. Not the artifact, just a figure.
    W_ls, *_ = np.linalg.lstsq(Xfc, Yfc, rcond=None)

    top_donor_dir = U[:, 0]
    top_recipient_dir = Vt[0]
    return {
        'rotation': W,
        'rotation_uncapped': W_uncapped,
        'donor_center': donor_center,
        'recipient_center': recipient_center,
        'singular_values': s,
        'dominance_ratios': dominance_ratios(s),
        'gains': gains,
        'basis_dim': basis_dim,
        'cap_multiple': cap_multiple,
        'cap_applied': bool(cap_multiple is not None
                            and np.any(gains < 1.0)),
        'n_samples': int(n),
        'n_fit': int(len(fit_idx)),
        'n_heldout': int(len(held_idx)),
        'donor_dim': int(d1),
        'recipient_dim': int(d2),
        'fit_residual_uncapped': _rel_residual(Xfc, Yfc, W_uncapped),
        'fit_residual': _rel_residual(Xfc, Yfc, W),
        'heldout_residual_uncapped': _rel_residual(Xhc, Yhc, W_uncapped),
        'heldout_residual': _rel_residual(Xhc, Yhc, W),
        'heldout_residual_least_squares': _rel_residual(Xhc, Yhc, W_ls),
        'leverage_donor': _leverage(Xfc @ top_donor_dir, fit_idx),
        'leverage_recipient': _leverage(Yfc @ top_recipient_dir, fit_idx),
    }
