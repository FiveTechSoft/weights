"""Sparse fact index over a frozen model (round 63).

Roadmap 20.5 item 5, the hippocampal analogy: the hippocampus
stores sparse indices that reactivate cortical patterns, not the
content itself. Here the index is a table of fact rows over the
frozen model (hard selection, arXiv:2611.22055 style): each row
has a key (a declared prompt representation: the mean-pooled
layer-12 down_proj input of the fact prompt, first token excluded,
the round-58 key convention) and a value (a per-fact rank-1
correction delta ``dose * v k^T / (k.k)`` on the same linear, with
``v`` the unit unembedding direction second-city minus capital,
the round-58 value convention). Serving is two passes: a base
pass captures the prompt key, the index selects the single row
whose key has the highest cosine similarity, provided it clears a
declared threshold, and a second pass applies only that row's
correction. No row above threshold means no correction at all:
the base model exactly, by construction.

The threshold rule is fit-only: halfway between the weakest
leave-one-out self-match of the fit fact prompts (each fit prompt
against the index without its own row, so the number measures how
well an unseen fact prompt matches the table) and the strongest
match of the fit retention prompts. The dose rule is fit-only
too: smallest dose whose fit target gain clears a declared floor
while fit retention stays within a declared tolerance.

Exact locality is the roadmap gate: deleting one row must change
about one answer. ``changed_answers`` counts, over a declared set
of forced-choice answers, how many flip when a row is removed
(and, separately, how many prompts change their selected row at
all, which bounds the flips).

This is serving machinery, not permanent weights: the frozen
model is untouched, the index lives outside it, and the price is
a second forward pass plus a key representation chosen by hand.
Verdict rule pre-declared: success only if the index target gain
on disjoint eval at least matches the gated hook's, retention is
no worse than base beyond a declared tolerance, AND mean changed
answers per deleted row is at most a declared locality bound.
"""
import numpy as np


def _mat(name, x):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0 \
            or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite non-empty 2-D array")
    return a


def _unit_rows(a, name):
    norms = np.linalg.norm(a, axis=1)
    if np.any(norms == 0):
        raise ValueError(f"{name} has a zero row; cosine is undefined")
    return a / norms[:, None]


def cosine_scores(keys, query):
    """Cosine similarity of one query vector against every key row."""
    K = _mat("keys", keys)
    q = np.asarray(query, dtype=np.float64)
    if q.ndim != 1 or q.shape[0] != K.shape[1] \
            or not np.all(np.isfinite(q)):
        raise ValueError("query must be a finite vector of length "
                         f"{K.shape[1]}")
    if np.linalg.norm(q) == 0:
        raise ValueError("query is the zero vector; cosine is undefined")
    return _unit_rows(K, "keys") @ (q / np.linalg.norm(q))


def select_row(keys, query, threshold, exclude=None):
    """Hard top-1 selection: (row, score) or (None, best score).

    ``exclude`` removes one row from consideration (the deletion
    test). A best score below ``threshold`` selects nothing, which
    at serving time means the base model exactly.
    """
    scores = cosine_scores(keys, query)
    if exclude is not None:
        if not 0 <= int(exclude) < len(scores):
            raise ValueError(f"exclude row {exclude} out of range")
        scores = scores.copy()
        scores[int(exclude)] = -np.inf
    row = int(np.argmax(scores))
    best = float(scores[row])
    if not np.isfinite(best) or best < float(threshold):
        return None, best
    return row, best


def threshold_from_fit(keys, retention_queries):
    """Fit-only threshold: midpoint of the separation gap.

    Lower edge: weakest leave-one-out self-match of the fact keys
    (each key against the table without its own row). Upper edge:
    strongest match of the fit retention queries. Returns the
    midpoint plus both edges; if the edges cross (no separation),
    the midpoint is still returned and the gap is negative, which
    the caller must declare rather than hide.
    """
    K = _mat("keys", keys)
    R = _mat("retention_queries", retention_queries)
    if R.shape[1] != K.shape[1]:
        raise ValueError("retention_queries width != keys width")
    if len(K) < 2:
        raise ValueError("need at least 2 rows for leave-one-out")
    loo = [select_row(K, K[i], -np.inf, exclude=i)[1]
           for i in range(len(K))]
    ret = [float(cosine_scores(K, r).max()) for r in R]
    low, high = float(np.min(loo)), float(np.max(ret))
    return {"threshold": (low + high) / 2.0,
            "weakest_loo_self_match": low,
            "strongest_retention_match": high,
            "separation_gap": low - high}


def row_delta(key, value, dose):
    """Per-fact rank-1 correction dose * v k^T / (k.k).

    Applied to the key itself it adds exactly ``dose * v``; on any
    other input x it adds ``dose * v * (k.x)/(k.k)``, so the
    correction is local to inputs aligned with the fact key.
    """
    k = np.asarray(key, dtype=np.float64)
    v = np.asarray(value, dtype=np.float64)
    if k.ndim != 1 or v.ndim != 1 or not np.all(np.isfinite(k)) \
            or not np.all(np.isfinite(v)):
        raise ValueError("key and value must be finite vectors")
    if float(k @ k) == 0:
        raise ValueError("key is the zero vector")
    if not np.isfinite(dose):
        raise ValueError("dose must be finite")
    return float(dose) * np.outer(v, k) / float(k @ k)


def choose_dose(sweep, min_improvement=0.05, max_retention_cost=0.01):
    """Fit-only dose rule over sweep rows (dose, target/retention
    mean deltas on fit texts): smallest |dose| with target gain at
    least ``min_improvement`` and retention cost at most
    ``max_retention_cost``, or None."""
    qualifying = [r for r in sweep
                  if r["target_mean_delta"] <= -abs(min_improvement)
                  and r["retention_mean_delta"]
                  <= abs(max_retention_cost)]
    if not qualifying:
        return None
    return min(qualifying, key=lambda r: abs(r["dose"]))


def changed_answers(before, after):
    """Exact locality count: answers that flip between two runs.

    ``before``/``after`` are equal-length sequences of answer
    labels (e.g. forced-choice winners) for the same prompts.
    """
    b, a = list(before), list(after)
    if len(b) != len(a) or not b:
        raise ValueError("answer lists must be non-empty and equal")
    return int(sum(1 for x, y in zip(b, a) if x != y))


def index_verdict(index_target_mean, index_retention_mean,
                  gated_target_mean, mean_changed_per_deletion,
                  retention_tolerance=0.01, locality_bound=1.0):
    """Pre-declared success rule for the sparse index.

    Success only if the index target gain at least matches the
    gated hook's (means are negative deltas), retention is no
    worse than base beyond ``retention_tolerance``, and deleting
    a row changes at most ``locality_bound`` answers on average
    (the roadmap gate: about one).
    """
    vals = [float(index_target_mean), float(index_retention_mean),
            float(gated_target_mean),
            float(mean_changed_per_deletion)]
    if not np.all(np.isfinite(vals)):
        raise ValueError("verdict inputs must be finite")
    matches = vals[0] <= vals[2]
    retention_ok = vals[1] <= abs(float(retention_tolerance))
    local = vals[3] <= float(locality_bound)
    return {
        "target_matches_gated": bool(matches),
        "retention_within_tolerance": bool(retention_ok),
        "locality_within_bound": bool(local),
        "index_success_claimed": bool(matches and retention_ok
                                      and local),
    }
