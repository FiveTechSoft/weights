# compile_memory

Candidate-only writer for the validated gradient-free compact C2W extension. Requires explicit permission to create new tensors; never changes base weights or prior memory.

```wspl
experiment append_facts:
budgets:
    allow_write=true
steps:
    step compile_memory model=inputs/qwen prior=inputs/compact_A.safetensors spec=inputs/facts.json out=runs/candidate
```

Local pinned Qwen2.5-0.5B only. The spec binds the source and prior memory SHA256, and provides new fictional entity/color pairs. See [the verified fixture](../lab/probes/pretrained_edits/compile_memory_40_fixture.json). Output directory must be new and outside inputs. The dry run checks paths, spec and prior digest without compiling or writing. Real compilation additionally verifies the actual model, exact address compatibility, unchanged source, and tensor roundtrip. Candidate output is compact_A.safetensors plus report.json; behavior_certified remains false. Use evaluate_memory and independent behavioral controls to validate any new facts. Never interpret successful compilation or a caller-declared PaRDeS contract as automatic promotion or native weight surgery.

The underlying C40 experiment passed all nine gates (run46989467907): 20/20 new learning, 20/20 reformulations, exact 289/289 prior logits, 30/30 inactive controls. This new DSL wiring is tested independently by reproducing the actual 40-fact tensor artifact; it does not introduce additional facts or evidence of semantic generalization.

## Reproducibility policy

Historical strict byte reproduction passed run47024163590 but failed runs47036723102 and47042558994. The first failed artifact was independently replayed in run47042559144: original and failed candidates both passed 9/9 functional gates; 359/359 identical greedy/activity and original full-logit tolerance. Max absolute logit difference 4.8160552978515625e-5. This does not certify the second failed artifact, identify the numerical cause, or guarantee cross-host bitwise portability.

The prospective [integration protocol](../lab/probes/pretrained_edits/COMPILE_MEMORY_INTEGRATION_PLAN.md) requires exact direct-versus-DSL tensors on the same host and all original C40 gates on the freshly compiled DSL candidate, plus 359/359 greedy/activity and full-logit tolerance against the pinned historical candidate. Strict cross-host comparison is still reported, and the original strict script remains available; failures are not rewritten. This is a fixed-fixture integration test, not permission to promote arbitrary new memory or native weights.
