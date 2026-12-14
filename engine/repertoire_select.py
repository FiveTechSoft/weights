"""Repertoire generation and clonal selection (round 59).

Roadmap 20.5 item 1, the immune-system analogy: the receptor
library exists before the encounter, so generate a large cheap
repertoire of candidate deltas by recombining pieces already in
the repo (imprint systems at varied ridge, key-row subsets, value
variants, rank-1 directional deltas, pairwise recombinations,
sign flips) and select by measurement instead of constructing the
one delta directly. Tolerance is the retention veto: a candidate
that damages retention past the declared ceiling is rejected no
matter how well it does on target, the way the immune system must
attack the foreign without attacking the self.

Discipline, declared before evaluation: every candidate is
norm-matched to the direct construction's Frobenius norm (so
selection is among shapes, not doses, and same-norm random
controls are the honest comparison); selection scores are measured
on fit texts only and never touch the evaluation set; the winner
must then beat both the best same-norm random control and the
direct construction on disjoint evaluation, or the analogy does
not contribute and is retired.
"""
import numpy as np


def norm_match(delta, norm):
    """Rescale ``delta`` to Frobenius ``norm``; reject degenerate input."""
    d = np.asarray(delta, dtype=np.float64)
    if d.ndim != 2 or d.size == 0 or not np.all(np.isfinite(d)):
        raise ValueError("delta must be a finite non-empty 2-D array")
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("norm must be finite and positive")
    current = float(np.linalg.norm(d))
    if current == 0:
        raise ValueError("delta is the zero matrix: nothing to rescale")
    return d * (float(norm) / current)


def select_with_tolerance(rows, max_retention_cost=0.02,
                          min_improvement=0.05):
    """Pre-stated selection rule over fit-set candidate rows.

    ``rows`` are mappings with name, target_mean_delta and
    retention_mean_delta measured on fit texts only. Tolerance
    veto: retention cost above ``max_retention_cost`` rejects the
    candidate outright. Among survivors with target improvement at
    least ``min_improvement``, return the row with the lowest
    target mean delta (ties broken by name, deterministically), or
    None if the repertoire produced no tolerable candidate.
    """
    survivors = [r for r in rows
                 if r["retention_mean_delta"] <= abs(max_retention_cost)
                 and r["target_mean_delta"] <= -abs(min_improvement)]
    if not survivors:
        return None
    return min(survivors,
               key=lambda r: (r["target_mean_delta"], r["name"]))


def selection_gap(fit_rows, eval_rows, chosen_name):
    """Winner's-curse check: fit-vs-eval target gap of the winner.

    Returns the chosen candidate's fit and eval target mean deltas
    and their difference (eval minus fit; positive means selection
    overfit the fit set). Both row sets are mappings keyed like
    ``select_with_tolerance`` rows.
    """
    fit = {r["name"]: r for r in fit_rows}
    ev = {r["name"]: r for r in eval_rows}
    if chosen_name not in fit or chosen_name not in ev:
        raise ValueError(f"chosen candidate {chosen_name!r} missing "
                         "from fit or eval rows")
    f = float(fit[chosen_name]["target_mean_delta"])
    e = float(ev[chosen_name]["target_mean_delta"])
    return {"fit_target": f, "eval_target": e, "gap": e - f}
