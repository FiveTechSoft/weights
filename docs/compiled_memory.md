# Compiled memory (C2W)
 
The standalone tensor component was verified on the actual 122312-byte Compact30 file in [run 46864819147](https://github.com/FiveTechSoft/weights/actions/runs/46864819147): exact base, A-world and address tensors on all 289 original queries, zero max difference, 129/129 inactive rows unchanged. PR49 merged. Thirty fictional entities, one color relation; no broad semantic-memory claim.
 
## evaluate_memory
 
```wspl
experiment compiled_memory:
steps:
    step evaluate_memory model=inputs/qwen memory=inputs/compact_A.safetensors queries=inputs/queries.json spec=inputs/binding.json out=runs/memory_report.json
```
 
Use the exact local Qwen2.5-0.5B safetensors checkpoint bound to SOURCE_SHA in engine/compact_memory.py and the A-only memory tensor file. Queries are a JSON array of nonempty arrays of integer token IDs (bare prompts; 1..4096 sequences, maximum 8192 tokens each and within model context). Binding JSON contains exactly the three lowercase SHA256 strings `base_sha256` (engine.repair_patch.model_id of model directory), `memory_sha256` and `queries_sha256` (file hashes). No automatic checkpoint downloads or remote code. Actual source hash, dimensions and tensor shapes are checked in execution. Dry run checks local input structure and memory/query digests, not model inference or actual base fingerprint. Output must be a new JSON file outside every input directory. The operation reuses CompactRecipient from engine/compact_memory.py and executes eager CPU FP32 next-token inference with the original normalized layer-20 feature, exact token-pattern address and unique-hit relation gate. It emits per-row greedy tokens and SHA256 hashes of full base/modified logits and address activations; inactive outputs must be exactly unchanged. Before/after source and loaded-state integrity are checked. 
 
This is a custom tensor extension, not a standard native Qwen or GGUF edit, and is not an autoregressive generation API or automatic knowledge compiler. It does not assert benchmark success. The memory applies only to its bound model, and the query/report hashes are evidence of the supplied inputs, not semantic generalization. The original weights are never modified. The new combined revision requires independent end-to-end CI before promotion.
