"""Epigenetic marks layer (round 64, roadmap 20.5 item 2).

The DNA does not change; the expression marks do, gene by gene.
Translation: the frozen weight matrix W of one linear stays frozen
and the edit lives in a small addressable control layer,

    y = (1 + o) * (W ((1 + m) * x)) + b

with input gains m (d_in), output gains o (d_out) and a bias-like
term b (d_out): d_in + 2*d_out parameters against d_out*d_in
weights (for layer-12 down_proj, 4864 + 2*896 = 6656 marks against
4,358,144 weights, 0.15%). The equivalent dense delta is
diag(1+o) W diag(1+m) - W, plus the constant b.

Marks are fitted in closed form on fit activations only -- ridge
least squares, declared as such; no gradient touches the model and
no iterative training happens. Input gains solve

    min_m sum_i ||W diag(m) k_i - v_i||^2
          + w_ret sum_j ||W diag(m) r_j||^2 + lam ||m||^2

for fact keys k_i with desired output changes v_i and retention
keys r_j that should not move (the tolerance term). The normal
equations use Gram = sum_i diag(k_i) (W^T W) diag(k_i), so no
per-fact Jacobian is ever materialised. Output gains and bias then
fit the residual per output channel, again closed form: for channel
c, min over (o_c, b_c) of sum_i (o_c * y_ic + b_c - resid_ic)^2
+ lam (o_c^2 + b_c^2), where y_i = W ((1+m) * k_i) is the marked
output before output marks, plus the same retention penalty on
retention outputs with target zero residual.

Scale selection is a pre-stated rule over a fit-set sweep, and the
roadmap verdict is pre-stated too: equal target gain with lower
lateral cost than the full delta, or the layer is discarded.
"""
import numpy as np


def _mat(name, x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0 \
            or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite non-empty 2-D array")
    return a


def _vec(name, x, n=None):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.shape[0] == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite non-empty 1-D array")
    if n is not None and a.shape[0] != n:
        raise ValueError(f"{name} length {a.shape[0]} != {n}")
    return a


def mark_count(d_out, d_in):
    """Parameters in the marks layer: input gains + output gains + bias."""
    if d_out <= 0 or d_in <= 0:
        raise ValueError("dimensions must be positive")
    return int(d_in + 2 * d_out)


def fit_input_gains(W, keys, values, retention_keys=None,
                    retention_weight=1.0, ridge_fraction=0.01):
    """Closed-form ridge fit of input gains m (see module docstring).

    ``lam = ridge_fraction * mean(diag(Gram))`` with Gram the
    unregularised normal-equation matrix, the imprint convention.
    Returns m (d_in,).
    """
    W = _mat("W", W)
    K = _mat("keys", keys)
    V = _mat("values", values)
    if K.shape[1] != W.shape[1] or V.shape != (K.shape[0], W.shape[0]):
        raise ValueError(
            f"shape mismatch: W {W.shape}, keys {K.shape}, values {V.shape}")
    if not np.isfinite(retention_weight) or retention_weight < 0:
        raise ValueError("retention_weight must be finite and >= 0")
    if not np.isfinite(ridge_fraction) or ridge_fraction < 0:
        raise ValueError("ridge_fraction must be finite and >= 0")
    WtW = W.T @ W
    gram = (K.T @ K) * WtW
    rhs = np.einsum("ij,ij->j", K, V @ W)
    if retention_keys is not None and retention_weight > 0:
        R = _mat("retention_keys", retention_keys)
        if R.shape[1] != W.shape[1]:
            raise ValueError(
                f"retention_keys shape {R.shape} vs W {W.shape}")
        gram = gram + retention_weight * ((R.T @ R) * WtW)
    lam = float(ridge_fraction) * float(np.trace(gram)) / len(gram)
    if lam == 0 and np.linalg.matrix_rank(gram) < len(gram):
        raise ValueError("normal equations singular and ridge_fraction "
                         "is 0")
    return np.linalg.solve(gram + lam * np.eye(len(gram)), rhs)


def fit_output_marks(marked_outputs, residuals,
                     retention_outputs=None, retention_weight=1.0,
                     ridge_fraction=0.01):
    """Closed-form per-channel fit of output gains o and bias b.

    ``marked_outputs`` Y (n x d_out) is the output after input marks
    but before output marks; ``residuals`` is what o*Y + b should add
    on fact rows. Retention rows should add zero. Returns (o, b).
    """
    Y = _mat("marked_outputs", marked_outputs)
    Res = _mat("residuals", residuals)
    if Res.shape != Y.shape:
        raise ValueError(
            f"residuals shape {Res.shape} != outputs {Y.shape}")
    if not np.isfinite(retention_weight) or retention_weight < 0:
        raise ValueError("retention_weight must be finite and >= 0")
    if not np.isfinite(ridge_fraction) or ridge_fraction < 0:
        raise ValueError("ridge_fraction must be finite and >= 0")
    # Per-channel 2x2 normal equations for (o_c, b_c).
    a = np.einsum("ij,ij->j", Y, Y)
    c = Y.sum(axis=0)
    d = np.full(Y.shape[1], float(len(Y)))
    rhs_o = np.einsum("ij,ij->j", Y, Res)
    rhs_b = Res.sum(axis=0)
    if retention_outputs is not None and retention_weight > 0:
        Yr = _mat("retention_outputs", retention_outputs)
        if Yr.shape[1] != Y.shape[1]:
            raise ValueError(
                f"retention_outputs shape {Yr.shape} vs {Y.shape}")
        a = a + retention_weight * np.einsum("ij,ij->j", Yr, Yr)
        c = c + retention_weight * Yr.sum(axis=0)
        d = d + retention_weight * float(len(Yr))
    lam = float(ridge_fraction) * float(np.mean(a + d)) / 2.0
    det = (a + lam) * (d + lam) - c * c
    if np.any(det == 0):
        raise ValueError("output-mark normal equations singular")
    o = ((d + lam) * rhs_o - c * rhs_b) / det
    b = ((a + lam) * rhs_b - c * rhs_o) / det
    return o, b


def marks_delta(W, input_gains, output_gains):
    """Equivalent dense delta diag(1+o) W diag(1+m) - W (bias excluded)."""
    W = _mat("W", W)
    m = _vec("input_gains", input_gains, W.shape[1])
    o = _vec("output_gains", output_gains, W.shape[0])
    return (1.0 + o)[:, None] * W * (1.0 + m)[None, :] - W


def apply_marks(W, x, input_gains, output_gains, bias):
    """Marked linear output for one input vector x."""
    W = _mat("W", W)
    x = _vec("x", x, W.shape[1])
    m = _vec("input_gains", input_gains, W.shape[1])
    o = _vec("output_gains", output_gains, W.shape[0])
    b = _vec("bias", bias, W.shape[0])
    return (1.0 + o) * (W @ ((1.0 + m) * x)) + b


def choose_scale(sweep, min_improvement=0.05, max_retention_cost=0.02):
    """Pre-stated scale rule over fit-set sweep rows.

    Rows carry scale, target_mean_delta, retention_mean_delta on fit
    texts. Returns the smallest scale whose fit target improvement
    is at least ``min_improvement`` nats with fit retention cost at
    most ``max_retention_cost``, or None.
    """
    qualifying = [r for r in sweep
                  if r["target_mean_delta"] <= -abs(min_improvement)
                  and r["retention_mean_delta"] <= abs(max_retention_cost)]
    if not qualifying:
        return None
    return min(qualifying, key=lambda r: abs(r["scale"]))


def marks_verdict(marks_target, marks_retention,
                  full_target, full_retention, control_target_mean):
    """Roadmap gate: equal target gain, lower lateral cost, or discard.

    Positive only if the marks' eval target gain is at least 80% of
    the full delta's (equal, allowing measurement slack), beats the
    same-norm control mean, and its retention cost is strictly
    below the full delta's. All deltas are mean surprisal changes
    (negative target = gain, positive retention = cost).
    """
    equal_gain = marks_target <= 0.8 * full_target \
        if full_target < 0 else False
    beats_controls = marks_target < control_target_mean
    lower_cost = marks_retention < full_retention
    return {
        "equal_target_gain": bool(equal_gain),
        "beats_controls": bool(beats_controls),
        "lower_lateral_cost": bool(lower_cost),
        "positive": bool(equal_gain and beats_controls and lower_cost),
    }
