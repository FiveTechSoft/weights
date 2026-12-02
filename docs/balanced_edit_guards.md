# Balanced edit planning (proposed WSPLang 0.9 extension)

Inspired by the three-column balance, contraction, four-world depth mapping and pairwise combinations discussed by the project owner. These are engineering analogies, not evidence that a transformer implements the metaphysical scheme.

All four ops accept `spec=<existing JSON> out=<new JSON>` and generate reports only. Dry run creates no files; reports cannot overwrite inputs or existing reports. No automatic weight patch, GGUF export or behavior certification. Inputs are explicit coordinate vectors or measured development data, not raw GGUF or LoRA files.

| Op | JSON keys | Result |
|---|---|---|
| balanced_steer | target: vector, protected: list of vectors, optional rcond | Orthogonal complement projection via SVD; retained norm, leakage, effective rank. No renormalization. |
| vessel_cap | base_logits: full-vocab matrix, candidates: list of dose, logits, objective_accuracy, preserve_drop, max_layer_relative_delta; max_kl, max_relative_delta, optional max_preserve_drop | Best measured positive-gain feasible dose, smallest dose on ties. Null when no improvement. |
| world_scope | num_layers, world (asiyah/yetzirah/beriah/atzilut) | Contiguous quartile buckets, zero-based; not semantic localization. |
| gate_matrix | directions: name-to-vector map (common coordinates) | Every pair's cosine, cross term and sum energy. 22 vectors => 231 pairs. |

For vessel_cap, KL(base||edited) is computed on supplied corresponding full-vocabulary rows, using the **maximum per row** as the gate. Caller must supply the measured objective, preservation loss in fraction units, maximum layer relative Frobenius delta, consistent cohort/order and provenance. The first implementation does not validate evaluator provenance or launch model inference. Do not mix tokenizers, positions or unrelated models. Zero dose required and must reproduce base logits exactly. Does not assume monotonicity or interpolate between tested doses. Low KL and orthogonality are not guarantees of unchanged task accuracy.

Example step lines (create JSON specs separately):
```
step balanced_steer spec=balance.json out=balanced_report.json
step vessel_cap spec=dev_doses.json out=dose_report.json
step world_scope spec=depth.json out=layers_report.json
step gate_matrix spec=directions.json out=interaction_report.json
```

Future integration: freeze model/evaluator/prompt hashes; measure real baseline and candidates per fixed dose on development; export a candidate only after existing safety/patch guards and evaluate held-out math/code plus same-norm placebo. Per-layer multi-dimensional dose optimization requires separately verified joint behavior; do not infer independence from per-layer budgets. Relative depth is only a search prior: cross-family transfer must align actual representations using anchor data and verify causal effects. Pairwise energy is not a forecast of benchmark performance; actual compositions still need behavioral gates. C2W can use the same preservation criteria once a native writer has valid evidence.
