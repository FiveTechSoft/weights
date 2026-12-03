# Knowledge libraries (experimental)

`link_knowledge` packages separately compiled source-bound low-rank factor bundles into a portable standard bundle. It preserves factor values without summation or model writes, namespaces batch and fact IDs, and records the originating manifest and payload SHA256 hashes. The linked bundle is consumed by the existing `materialize_knowledge` operation.

Library spec (paths relative to this JSON file, or absolute local paths):

```json
{
  "version": 1,
  "modules": [
    {"name": "alpha", "bundle": "alpha", "manifest_sha256": "<actual 64-character digest>"},
    {"name": "beta", "bundle": "beta", "manifest_sha256": "<actual 64-character digest>"}
  ]
}
```

```wspl
experiment link:
budgets:
    allow_write=true
steps:
    step link_knowledge model=inputs/base spec=inputs/library.json out=runs/linked
    step materialize_knowledge model=inputs/base delta=runs/linked batches=alpha__b0,beta__b0 out=runs/both
    step materialize_knowledge model=inputs/base delta=runs/linked batches=beta__b0 out=runs/only_beta
```

First implementation supports 1..32 local modules with the same exact base fingerprint, tensor prefix and layer set. Unique module names and unique payloads are required. Names are sorted canonically; each original manifest's batch ordering is retained. The linked output contains original tensors under namespaced keys and a new standard version 1.0 manifest. It is not a new compiled model, and does not apply or quantize any weights. Dry run checks pinned manifests, payload hashes, source identity, actual target weight headers and factor keys, shapes, ranks and supported floating dtypes, without allocating full model tensors. It does not check factor values for finiteness. Real linking repeats shape checks and checks finite floating values before writing. Both single-file and indexed sharded SafeTensors checkpoints are supported. Materialization independently rechecks compatibility. Explicit allow_write is required. Existing outputs or paths inside source/bundle directories are refused.

Namespacing prevents identifier collisions, not contradictory facts, semantic overlap or interference. Integrity hashes are not signatures. A linked bundle is always behavior_certified=false. The initial tests are synthetic BF16 tensors; independent compilation and composition on a real model still require cold behavioral validation, including controls for each module alone and the combination. No claim of gradient-free target fitting, cross-family portability, GGUF, or arbitrary new capabilities.
