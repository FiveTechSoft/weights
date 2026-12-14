"""Permanent algebraic repair of a gated delta (round 62).

Rounds 54-58 protect a delta with a serving-time hook: the linear
output receives ``g(x) * dW x`` where ``g`` is the delta_gate
sigmoid. Antonio's task 3 (2026-12-14) asks for that protection as
permanent weights, no hook. This module is the algebra; writing the
result into a model directory is the guarded patch path
(``engine/wsplpatch.py``: hash-bound patch, new directory, exact
rollback), because ``engine/guarded_write.py`` does not exist in
this tree (roadmap section 19 places it in PR #153).

Construction (declared before evaluation, fit activations only):
given per-token linear inputs ``X`` (n x d_in) from fit texts, the
gate direction/threshold/temperature of the round-54 artifact and
the round-58 delta, the permanent delta is the ridge fit

    P = argmin_P sum_i w_i ||P x_i - g(x_i) dW x_i||^2 + lam ||P||_F^2

solved in dual form ``P = Y^T (X X^T + lam I)^-1 X`` with
``Y_i = g(x_i) dW x_i`` and per-token weights ``w_i`` folded in by
scaling rows. ``lam = ridge_fraction * mean(diag(X X^T))`` on the
weighted rows, the imprint convention of round 58. P is a plain
matrix: applied as ``(W + P) x`` it needs no gate, no hook and no
serving support, at the price of approximating a nonlinear
(per-input) behaviour with a linear one -- the approximation error
is measured, not assumed.

The declared alternative, ``nullspace_repair``, is the AlphaEdit
round-48 idea applied after the fact (roadmap 20.5 item 3,
proofreading): project the delta off the span of retention keys,
``P = dW (I - Q Q^T)`` with Q an orthonormal basis of the retention
key rows, so P annihilates those keys exactly. It is reported as a
fit-set diagnostic; the ridge fit is the primary construction.

Verdict rule, pre-declared: the permanent version claims success
only if its retention mean delta beats both the ungated delta's
retention and the same-norm control mean (the round-58 rule), while
keeping at least ``min_target_fraction`` of the gated hook's target
gain. Anything else is a negative verdict, reported as such.
"""
import numpy as np

from engine.delta_gate import gate_values


def _mat(name, x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0 \
            or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite non-empty 2-D array")
    return a


def _gate(gate_direction, threshold, temperature, d_in):
    w = np.asarray(gate_direction, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != d_in or not np.all(np.isfinite(w)):
        raise ValueError("gate_direction must be a finite vector of "
                         f"length {d_in}")
    threshold = float(threshold)
    temperature = float(temperature)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and > 0")
    return w, threshold, temperature


def gated_outputs(delta, inputs, gate_direction, threshold, temperature):
    """Rows g(x_i) * dW x_i: what the serving hook adds per token."""
    dW = _mat("delta", delta)
    X = _mat("inputs", inputs)
    if X.shape[1] != dW.shape[1]:
        raise ValueError(f"inputs width {X.shape[1]} != delta d_in "
                         f"{dW.shape[1]}")
    w, threshold, temperature = _gate(gate_direction, threshold,
                                      temperature, dW.shape[1])
    g = gate_values(X @ w, threshold, temperature)
    return g[:, None] * (X @ dW.T), g


def fit_permanent_delta(delta, inputs, gate_direction, threshold,
                        temperature, ridge_fraction=0.01, weights=None):
    """Ridge-fit permanent P with P x_i ~= g(x_i) dW x_i on fit rows.

    ``weights`` are per-row weights (folded in as sqrt scaling);
    the default is uniform. Returns (P, info) with the lambda used,
    the gate mean on the fit rows and both norms.
    """
    dW = _mat("delta", delta)
    X = _mat("inputs", inputs)
    if X.shape[1] != dW.shape[1]:
        raise ValueError(f"inputs width {X.shape[1]} != delta d_in "
                         f"{dW.shape[1]}")
    if not np.isfinite(ridge_fraction) or ridge_fraction < 0:
        raise ValueError("ridge_fraction must be finite and >= 0")
    Y, g = gated_outputs(dW, X, gate_direction, threshold, temperature)
    if weights is None:
        sw = np.ones(len(X))
    else:
        wts = np.asarray(weights, dtype=np.float64)
        if wts.ndim != 1 or wts.shape[0] != len(X) \
                or not np.all(np.isfinite(wts)) or np.any(wts < 0) \
                or not np.any(wts > 0):
            raise ValueError("weights must be finite, non-negative, "
                             "one per input row, not all zero")
        sw = np.sqrt(wts)
    Xs = X * sw[:, None]
    Ys = Y * sw[:, None]
    gram = Xs @ Xs.T
    lam = float(ridge_fraction) * float(np.trace(gram)) / len(gram)
    if lam == 0 and np.linalg.matrix_rank(gram) < len(gram):
        raise ValueError("fit inputs are linearly dependent and "
                         "ridge_fraction is 0: the system is singular")
    coef = np.linalg.solve(gram + lam * np.eye(len(gram)), Ys)
    P = coef.T @ Xs
    info = {
        "lambda": lam,
        "ridge_fraction": float(ridge_fraction),
        "n_fit_rows": int(len(X)),
        "gate_mean_fit": float(g.mean()),
        "delta_norm": float(np.linalg.norm(dW)),
        "permanent_norm": float(np.linalg.norm(P)),
    }
    return P, info


def nullspace_repair(delta, retention_keys):
    """P = dW (I - Q Q^T), Q orthonormal basis of retention key rows.

    P annihilates every retention key exactly (up to float error):
    the proofreading variant that repairs only where damage was
    scanned, instead of fitting the gated behaviour.
    """
    dW = _mat("delta", delta)
    K = _mat("retention_keys", retention_keys)
    if K.shape[1] != dW.shape[1]:
        raise ValueError(f"retention_keys width {K.shape[1]} != delta "
                         f"d_in {dW.shape[1]}")
    # Orthonormal basis of the key row span via SVD of K.
    _, s, vt = np.linalg.svd(K, full_matrices=False)
    tol = max(K.shape) * np.finfo(np.float64).eps * (s[0] if len(s) else 0.0)
    rank = int(np.sum(s > tol))
    Q = vt[:rank].T
    return dW - (dW @ Q) @ Q.T


def approximation_error(permanent, delta, inputs, gate_direction,
                        threshold, temperature):
    """How far P x is from the hook's g(x) dW x on given rows.

    Relative RMS error against the gated term, plus the same figure
    for the ungated delta (gate forced 1) as the reference the
    repair has to beat, and the mean gate on these rows.
    """
    P = _mat("permanent", permanent)
    dW = _mat("delta", delta)
    X = _mat("inputs", inputs)
    if P.shape != dW.shape:
        raise ValueError(f"permanent shape {P.shape} != delta shape "
                         f"{dW.shape}")
    if X.shape[1] != dW.shape[1]:
        raise ValueError(f"inputs width {X.shape[1]} != delta d_in "
                         f"{dW.shape[1]}")
    Y, g = gated_outputs(dW, X, gate_direction, threshold, temperature)
    denom = float(np.linalg.norm(Y))
    if denom == 0.0:
        raise ValueError("gated term is zero on these inputs; "
                         "relative error is undefined")
    return {
        "relative_rms": float(np.linalg.norm(X @ P.T - Y) / denom),
        "ungated_relative_rms": float(
            np.linalg.norm(X @ dW.T - Y) / denom),
        "gate_mean": float(g.mean()),
        "n_rows": int(len(X)),
    }


def permanent_verdict(permanent_target_mean, permanent_retention_mean,
                      ungated_retention_mean, control_retention_means,
                      gated_target_mean, min_target_fraction=0.8):
    """Pre-declared success rule for the permanent version.

    Success only if retention beats the ungated delta AND the
    same-norm control mean (round-58 rule) while the target keeps
    at least ``min_target_fraction`` of the gated hook's gain
    (target means are negative deltas; keeping a fraction f of a
    gated gain of -0.0821 means permanent target <= f * -0.0821).
    """
    controls = np.asarray(control_retention_means, dtype=np.float64)
    if controls.ndim != 1 or controls.size == 0:
        raise ValueError("control retention means must be a non-empty "
                         "1-D array")
    vals = [float(permanent_target_mean),
            float(permanent_retention_mean),
            float(ungated_retention_mean), float(gated_target_mean)]
    if not np.all(np.isfinite(vals)) or not np.all(np.isfinite(controls)):
        raise ValueError("verdict inputs must be finite")
    if not 0.0 < float(min_target_fraction) <= 1.0:
        raise ValueError("min_target_fraction must be in (0, 1]")
    beats_ungated = vals[1] < vals[2]
    beats_controls = vals[1] < float(controls.mean())
    keeps_target = vals[0] <= float(min_target_fraction) * vals[3] \
        if vals[3] < 0 else vals[0] <= vals[3]
    return {
        "retention_beats_ungated": bool(beats_ungated),
        "retention_beats_controls": bool(beats_controls),
        "keeps_declared_target_fraction": bool(keeps_target),
        "control_retention_mean": float(controls.mean()),
        "permanent_success_claimed": bool(
            beats_ungated and beats_controls and keeps_target),
    }
