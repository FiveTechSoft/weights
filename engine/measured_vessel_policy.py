"""Measured scalar dose policy and pairwise geometry; internal numeric helpers."""
import math
import numpy as np


def _array(x, ndim):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError("invalid finite array")
    return a


def _scalar(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name}: finite number required")
    return float(x)


def _logsoftmax(x):
    y = x - x.max(axis=1, keepdims=True)
    return y - np.log(np.exp(y).sum(axis=1, keepdims=True))


def vessel_cap(base_logits, candidates, max_kl, max_relative_delta, max_preserve_drop=0.02):
    """Select among measured dev candidates, not an interpolated or certified dose.

    Full vocabulary logits, same rows/order, per-row preservation booleans and
    objective accuracy supplied by the evaluator. KL is base || edited.
    """
    base = _array(base_logits, 2)
    limits = [_scalar(x, n) for x, n in zip(
        (max_kl, max_relative_delta, max_preserve_drop),
        ("max_kl", "max_relative_delta", "max_preserve_drop"))]
    if min(limits) < 0 or limits[2] > 1 or base.shape[1] < 2:
        raise ValueError("invalid budgets or logits")
    logp = _logsoftmax(base)
    p = np.exp(logp)
    rows = []
    seen = set()
    for c in candidates:
        dose = _scalar(c["dose"], "dose")
        objective = _scalar(c["objective_accuracy"], "objective_accuracy")
        drop = _scalar(c["preserve_drop"], "preserve_drop")
        delta = _scalar(c["max_layer_relative_delta"], "max_layer_relative_delta")
        if dose < 0 or dose in seen or not 0 <= objective <= 1 or not -1 <= drop <= 1 or delta < 0:
            raise ValueError("invalid or duplicate candidate")
        seen.add(dose)
        edited = _array(c["logits"], 2)
        if edited.shape != base.shape:
            raise ValueError("logit cohort mismatch")
        kl = np.maximum(0, (p * (logp - _logsoftmax(edited))).sum(axis=1))
        if not np.isfinite(kl).all():
            raise ValueError("nonfinite KL")
        if dose == 0 and (not np.array_equal(base, edited) or delta != 0 or drop != 0):
            raise ValueError("invalid zero-dose baseline")
        row = dict(dose=dose, objective_accuracy=objective, preserve_drop=drop,
                   max_layer_relative_delta=delta, mean_kl=float(kl.mean()), max_row_kl=float(kl.max()))
        row["eligible"] = bool(row["max_row_kl"] <= limits[0] and delta <= limits[1] and drop <= limits[2])
        rows.append(row)
    if 0 not in seen:
        raise ValueError("zero-dose baseline required")
    baseline = next(r for r in rows if r["dose"] == 0)
    eligible = [r for r in rows if r["eligible"] and r["dose"] > 0
                and r["objective_accuracy"] > baseline["objective_accuracy"]]
    selected = min(eligible, key=lambda r: (-r["objective_accuracy"], r["dose"])) if eligible else None
    return dict(selected=selected, candidates=rows, baseline=baseline, evaluated_only=True,
                metrics_supplied_by_caller=True, weights_written=False, behavior_certified=False)


def gate_matrix(directions):
    """Pairwise signed Frobenius/cosine interaction, not behavioral predictions."""
    if not isinstance(directions, dict) or len(directions) < 2:
        raise ValueError("at least two directions required")
    names = sorted(directions)
    vecs = [_array(directions[k], 1) for k in names]
    if len({v.shape for v in vecs}) != 1:
        raise ValueError("directions must share coordinates")
    norms = [float(np.linalg.norm(v)) for v in vecs]
    if any(n == 0 or not math.isfinite(n) for n in norms):
        raise ValueError("invalid direction norm")
    pairs = []
    for i, a in enumerate(vecs):
        for j in range(i+1, len(vecs)):
            b = vecs[j]
            cosine = float((a/norms[i]) @ (b/norms[j]))
            cross = float(2*(a@b))
            energy = float(np.linalg.norm(a+b)**2)
            if not all(math.isfinite(x) for x in (cosine, cross, energy)):
                raise ValueError("nonfinite interaction")
            pairs.append(dict(left=names[i], right=names[j], cosine=cosine,
                              cross_term=cross, sum_energy=energy))
    return dict(pairs=pairs, pair_count=len(pairs), geometry_only=True, weights_written=False)


