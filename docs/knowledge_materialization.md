# Source-bound knowledge materialization (experimental)

The new writer reconstructs a native SafeTensors candidate from the immutable HF base and one compact low-rank knowledge bundle emitted by `compile_knowledge`. It never subtracts a rounded delta from a previously edited checkpoint.

```wspl
experiment rebuild:
budgets:
    allow_write=true
steps:
    step materialize_knowledge model=inputs/base delta=inputs/bundle batches=b0,b1 out=runs/both
    step materialize_knowledge model=inputs/base delta=inputs/bundle batches=b1 out=runs/only_b1
    step materialize_knowledge model=inputs/base delta=inputs/bundle batches=none out=runs/restored
```

All inputs must be local. New compilation records the actual source fingerprint before loading and checks it before export. Older unbound manifests are not accepted by this operation; legacy signed operations remain available with their previous limitations. Do not retroactively label an old bundle source-bound without independent provenance.

The active batch list is explicit, unique and ordered canonically by the manifest. Each reconstruction computes the combined delta in FP64 and casts once to the stored source dtype. Empty selection copies the original flat checkpoint files without arithmetic and verifies the original model fingerprint. Candidate metadata is recorded in knowledge_state.json, including the source, manifest, payload and resulting model fingerprints, active batch IDs and behavior_certified=false. The source fingerprint uses engine.repair_patch.model_id (weights and recognized tokenizer/config files, not arbitrary sidecars). These are integrity checks, not signatures or authentication.

Requires allow_write=true for execution. Dry run checks source and bundle fingerprints, selection and paths without writing or running inference; it does not certify the factors or candidate. Output is staged before publication. Source and bundle must remain unchanged throughout the operation.

Scope: one bundle and flat local HF SafeTensors checkpoint, no GGUF. Rebuilding the active set avoids sequential rounding drift but is not a claim of bitwise equivalence to the original compiler's sequential writes, cross-host determinism or behavioral independence of knowledge. The compiler can fit hidden targets with gradients; materialization itself uses no gradient. All new candidates require fresh cold behavioral tests against base and placebo, including retained facts and unrelated capability preservation. The unit tests use synthetic BF16 tensors only.

`batches=none` is the DSL spelling for an empty active set. Use the original base for every call, not a prior materialization.


## Numerical contract: canonical replay is not sequential compilation

The current native compiler adds a delta cast to the model dtype (`W.add_(dW)`). Canonical materialization instead reconstructs the stored FP32 factors in FP64, accumulates the selected updates and casts the final sum to the original weight dtype. These two rounding paths need not agree even for one batch.

For example, with BF16 source weight 1.0 and FP32 delta 0.00391, the compiler-style addition rounds the delta first to 0.00390625, exactly halfway between BF16 weights 1.0 and 1.0078125. Ties-to-even gives 1.0. Canonical addition of the unrounded delta followed by one BF16 cast gives 1.0078125. With source weight 256 and two deltas of 1.1 each, sequential BF16 additions yield 260, but canonical accumulation yields 258.

These are deliberately constructed regression cases, not measurements of the frequency or behavioral effects of rounding in a pretrained model. Stored factor approximation and numerical kernels may cause further differences. Compare native compiler and canonical candidates separately; never transfer a behavioral certificate from one to the other without evaluation. Exact empty restoration is unaffected. No change to either arithmetic path is made by this documentation or its accompanying tests.


## Optional actual stored-weight budget

```wspl
experiment guarded_replay:
budgets:
    allow_write=true
steps:
    step materialize_knowledge model=inputs/base delta=inputs/knowledge batches=b0,b1 out=runs/guarded max_relative_weight_delta=0.01
```

The optional finite nonnegative fraction limits the actual Frobenius norm of the staged checkpoint difference relative to the immutable source matrix norm, independently for each declared down_proj matrix. Here 0.01 means 1%, not 0.01%. This is measured **after** the canonical addition and destination-dtype rounding, over the complete active batch set. A zero source matrix can only remain unchanged. The guard reads SafeTensors in bounded row blocks, supports the standard single file and shard index, and rejects nonfinite data and layout mismatches. If a target exceeds the budget, materialization raises and the staged model is removed without publishing the output. Successful state includes a weight_budget report with absolute norms and relative differences. Dry-run validates the cap but does not measure a candidate. The original source remains untouched, and omitting the option preserves prior semantics.

The cap is deliberately separate from the represented-factor norm enforced by the budgeted writer. BF16 rounding can amplify a small update; two individually acceptable batches may exceed the cap when linked. This guard checks only declared target matrices of the existing writer, not all model weights, GGUF quantization, or behavioral preservation. It does not automatically rescale or retry an update, and does not certify a skill.


### Read-only budget preview

Capped materialization now first simulates the canonical FP64 sum and destination-dtype cast on each declared target matrix, before creating the destination or copying checkpoint files. It rejects predicted over-budget candidates early. The existing independent audit of staged weights remains mandatory before publication.

Python callers can inspect this preflight without writing:

```python
from engine.knowledge_materialize import preview_knowledge_budget
report = preview_knowledge_budget(
    "inputs/base", "inputs/knowledge", "runs/planned",
    active_batches=["b0", "b1"], max_relative_weight_delta=0.01,
)
```

The report binds the same source, manifest, factor payload and canonical batch order as materialization, checks identities again after calculation, and explicitly records preview_only and written_to_disk=false. It computes full matrix products one target at a time; it avoids copying a model but is not allocation-free. Ordinary DSL dry-run behavior remains unchanged. This preview is not a portable bitwise guarantee or behavioral certificate; the post-cast guard remains authoritative.
