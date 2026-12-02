# Balanced governance — WSPLang 0.9 research extension

Inspired by the three pillars, the balance of the three mother letters and the four worlds as architectural metaphors. The Sefer Yetzirah and later Kabbalistic traditions are not a mechanistic proof of Transformer internals. This extension supplies three concrete operations; no new model weights are written, and none of their reports alone certifies behavioral preservation.

## 1. balanced_steer

`step balanced_steer left=inputs/closure.gguf right=inputs/code.gguf model_hint=qwen35 out=runs/balance`

Both inputs must be FP32 GGUF control vectors in the same model/checkpoint residual basis and layer indexing. The caller must establish that provenance; matching dimensions do not establish it. The operator requires identical layer sets, nonzero desired/protected directions, and computes layerwise the closest Euclidean direction to the desired one subject to orthogonality to the protected span. Core Python `project` accepts multiple protected rows; the initial DSL takes one protected control vector. SVD handles dependent rows. No amplification or renormalization. A fully removed layer remains zero; a fully removed bundle is refused. Report records actual FP32 leakage and retained norm, input/output SHA256. The output is a new directory containing `vector.gguf` and `report.json`; no overwrite. Use a separate output directory, outside the input directories. This is **geometric** protection, not proof of HumanEval retention. Verify the proposed direction on disjoint dev/heldout and confirmation tasks, with base, original direction, balanced direction and equal-norm placebo. The existing `compile_control_vector` consumes the resulting GGUF using its existing calibration/G0 pipeline; no new dose=auto syntax yet.

## 2. vessel_cap

`step vessel_cap file=inputs/measured.npz max_kl=0.04 max_ratio=0.02 out=runs/dose.json`

Inputs are already measured, aligned *full-vocabulary* logits on the same development token positions and actual realized weight changes. NPZ (no pickle): base [R,V], edited [C,R,V], doses [C,L], utility [C], norm_ratios [C,L] (nonnegative Frobenius delta/base ratios per layer, defined by caller using consistent tensors). One exact zero-dose baseline required. Float64 forward KL(base || edit), worst row and mean; worst layer ratio. Maximize measured utility among feasible candidates, then minimize KL, norm ratio and input index. No monotonicity assumption, interpolation, fabricated model runs or automatic promotion. Input measurements are caller-supplied; their provenance is not certified by the selector. A zero-dose outcome may be the only safe candidate. Future work: actual candidate generator, layerwise realized update measurement, sealed task floors and checkpoint binding. Do not equate 1-KL with an integrity probability; low average KL can hide task regressions. Use heldout behavioral gates, not this report alone, before writing weights.

## 3. world_scope

`step world_scope file=inputs/model/config.json world=beriah out=runs/depth.json`

Reads decoder depth from HF config (including text_config). For L layers and quartile i=0..3, range [floor(iL/4), floor((i+1)L/4)). Names asiyah, yetzirah, beriah, atzilut, in order from input to output. 24-layer beriah = 12..17; 32-layer = 16..23; 64-layer = 32..47. Also reports indices supported by the existing llama.cpp control-vector convention (layer 0 excluded). This is **only a relative-depth locator**. It does not assert that a particular concept or faculty occupies a quarter, align activation bases or make cross-family vectors portable. Not yet a scope=world:* argument to all existing ops. Future probe-guided alignment must handle hybrid blocks and variable architecture with activation/behavior evidence.

## 4. gate_matrix — pairwise gates

`step gate_matrix file=inputs/adapters.json out=runs/gates.json`

The manifest is JSON, for example:

```json
{"base_model":"Qwen/example","adapters":[{"id":"math","path":"math_adapter"},{"id":"code","path":"code_adapter"}]}
```

Local directories are resolved relative to the manifest. Each must contain exactly one standard adapter_model.safetensors and its adapter_config.json, with the same declared base identifier and revision. Supports 2..22 ordinary linear PEFT LoRAs or rsLoRAs, uniform ranks and alpha; rejects unsupported tensors, bias, DoRA, fan-in/fan-out, rank/alpha patterns, and mismatched shapes. Exact module stems are required; missing support contributes zero. It checks declared identity and hashes source files, not actual shared base checkpoint identity. Establish the exact base separately before any composition.

Each scaled delta is represented in thin QR bases, Delta = Q_B C Q_A^T. Frobenius energy is ||C||^2; pairwise inner products are calculated using rank-sized overlaps of the orthonormal bases. For every unordered pair the report includes shared/union module counts, dot product, normalized cosine (null for zero norm), ||Delta_i + Delta_j|| and normalized cross energy 2<Delta_i,Delta_j>/(||Delta_i||²+||Delta_j||²), globally and for shared modules. No dense base-sized delta is created; one module's factors at a time. With 22 inputs there are exactly 231 unordered pairs.

Positive/negative cross energy describes constructive/cancelling *geometry*, not task benefit or harm. No adapter is created, no weights are modified, no pair is promoted. Pairwise evidence is insufficient to guarantee multi-adapter composition; test actual combinations against frozen behavior and preservation gates. Different bases need verified alignment. A separate report path outside the inputs is required; dry-run does not write. The original metaphor of 231 gates motivates the combinatorics only.

All tests initially CPU, numerical and runtime/format tests. No claim of improvement in mathematical reasoning or HumanEval until actual benchmark comparison, including exact dataset counts, preserved capabilities and frozen gates. No local workstation requirement.
