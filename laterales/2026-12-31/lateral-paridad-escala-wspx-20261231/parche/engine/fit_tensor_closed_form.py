"""fit_tensor_closed_form: ajuste cerrado ridge de una rebanada de tensor.

La op que faltaba para difusión tipo wspx-anime: parches de
activación X (n, din) -> residual objetivo R (n, dout), resuelto
por mínimos cuadrados regularizados hacia la base, sin gradiente:

    D = (X^T X + lam I)^-1 X^T R ,   W_nuevo = W_base + D^T

Placebo de misma norma Frobenius obligatorio y manifiesto con
hashes SHA-256 de base/nuevo/placebo. Reimplementación propia;
wspx (Apache-2.0) solo referencia de interfaz.
"""
import hashlib

import numpy as np


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def fit_closed_form(X, R, lam=1e-3):
    """D (din, dout) que minimiza ||X D - R||^2 + lam ||D||^2."""
    X = np.asarray(X, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    gram = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(gram, X.T @ R)


def placebo_same_norm(delta, rng):
    """Delta aleatorio con la misma norma Frobenius que `delta`."""
    p = rng.standard_normal(delta.shape)
    n = np.linalg.norm(p)
    return p * (np.linalg.norm(delta) / n) if n else p


def fit_tensor_slice(W_base, X, R, lam=1e-3, seed=0):
    """Ajusta W_base (dout, din) para que X @ W^T se acerque a
    X @ W_base^T + R. Devuelve (W_nuevo, W_placebo, manifiesto)."""
    W_base = np.asarray(W_base, dtype=np.float64)
    D = fit_closed_form(X, R, lam=lam)
    delta = D.T
    rng = np.random.default_rng(seed)
    placebo = placebo_same_norm(delta, rng)
    W_new = W_base + delta
    W_plac = W_base + placebo
    manifest = {
        "op": "fit_tensor_closed_form",
        "shape": list(W_base.shape),
        "lam": lam,
        "delta_frobenius": float(np.linalg.norm(delta)),
        "placebo_frobenius": float(np.linalg.norm(placebo)),
        "sha_base": _sha(W_base),
        "sha_new": _sha(W_new),
        "sha_placebo": _sha(W_plac),
        "bytes_fp16": int(W_base.size * 2),
    }
    return W_new, W_plac, manifest
