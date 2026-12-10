# Knowledge fit feasibility (opt-in)

R11 found four shared-subject causal prefix collision groups; the subject native model scored 7/24 held-out paraphrases, and moving to the prompt end scored 0/24. Neither passed. See the archived R11 report. Identical causal prefixes can require incompatible local residual targets, even though a downstream nonlinear network may still distinguish the complete queries.

```wspl
experiment diagnose:
budgets:
    allow_write=true
steps:
    step compile_knowledge model=inputs/base spec=inputs/facts.json out=runs/diagnose diagnose_fit_feasibility=true
```

This optional flag computes a read-only diagnostic before each individual layer/batch write during ordinary compilation. The compiler still writes the candidate using the existing algorithm, with unchanged parameters and gates. A dry run does not load activations or compute this diagnostic. By default the flag is false.

For projected keys Z=P K and requested local shifts R, the least-squares response attainable by a linear write in the retained numerical row space is R V V^T, where V contains retained right singular vectors of Z. The relative residual ||R-R V V^T||_F / ||R||_F is a numerical feasibility measure at the explicit SVD tolerance (default 1e-10 relative to the largest singular value). Near-singular directions below the threshold may be mathematically usable with very large weights; the numerical measure is not an exact impossibility proof.

Exact duplicated projected columns with conflicting desired shifts provide a separate local lower bound. Zero projected keys with nonzero targets provide another. These bounds are reported separately, not added together.

The compile report records fit_feasibility by batch/layer, including numerical rank, condition estimate, residuals, duplicate groups, zero keys, fact IDs, item indices and positions, and measured written_relative_residual. The latter is the existing fit_diagnostics measurement using the cast delta, not the actual rounded checkpoint response. The SVD requires extra compute and memory. No change to weights, gate thresholds, or selection logic is caused by enabling the diagnostic itself.

Use these data to distinguish local incompatible requests from regularization/precision losses before designing a new writer. No bound here proves that a full transformer cannot learn a fact or that fitting a key ensures generalization. No behavioral certification.


## Norm-budget feasibility

The opt-in compile diagnostic also estimates how well the requested shifts can be reproduced within a bounded local weight change. For retained projected-key singular vectors `Z = U diag(s) V^T`, let `A = R V`. The least-squares solution constrained by `||D||_F <= B` in the retained numerical input space has coefficients `A[:,i] s_i/(s_i^2 + lambda)` along the columns of U. For a binding positive cap, lambda is the nonnegative multiplier determined by the norm constraint; a zero cap yields the zero update. Bisection solves the scalar multiplier, not a model-behavior or dose search.

The report adds `minimum_update_norm_for_numerical_floor` (absolute Frobenius norm), `source_weight_norm` (current matrix at this batch/layer before the write), and `norm_budget_curve` with numerical optimum residual, achieved norm, cap activity, and multiplier scaled by the largest squared singular value. The compiler reports two explicit illustrative budgets, 1% and 5% of the current matrix Frobenius norm. Python callers can supply arbitrary nonnegative absolute `norm_caps` to `fit_feasibility`. Default callers with no caps retain the existing fields.

These are prospective local algebraic bounds within the chosen numerical rank, not behavior-preserving dose guarantees. They do not measure post-cast checkpoint drift, constrain the actual existing writer, approve publication, or predict held-out accuracy. No weight update or behavioral gate is changed. Norm-budget feasibility complements the exact duplicate-key bound: even compatible keys may require a larger change than the allowed budget.
