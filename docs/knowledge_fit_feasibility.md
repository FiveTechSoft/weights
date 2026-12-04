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
