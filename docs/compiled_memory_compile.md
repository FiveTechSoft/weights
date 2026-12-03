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
