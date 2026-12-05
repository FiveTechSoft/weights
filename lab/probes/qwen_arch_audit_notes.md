# Qwen4 vs Qwen3.8: first read-only audit (2026-12-04)

Evidence: [Actions run 47427726617](https://github.com/FiveTechSoft/weights/actions/runs/47427726617), [artifact 15890519061](https://github.com/FiveTechSoft/weights/actions/runs/47427726617/artifacts/15890519061). ZIP SHA256 verified: `9561f667103cb620cc88ed45fc9f121693977e612876ef045ec25725cd58b46c`. Self-test and live audit succeeded. Range bytes charged 3,745,496 (metadata requests excluded).

| Model | HF revision | Text tensor count | Stored elements in inventory | PLE elements | Routed expert elements |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 849378c8db0d4537b7c6731738147378729d8920 | 1102 | 55518065827 | 20501487651 | 32212254720 |
| Qwen3.8-27B | 37561816e66b5b9153b1b64c10968c18c1e6f4a0 | 851 | 26895998464 | 0 | 0 |
| Qwen3.8-Flash-Next | 812d96e10a0dd82b69d749e68693698cf6c36daa | 1294 | 176943899555 | 51233085475 | 120795955200 |

Inventory excludes vision and MTP through the existing canonical reader; counts include stored buffers. Name alignment is not functional alignment. Qwen4 vs Flash-Next: 73 equal-shape names, 1029 differing-shape names, 192 Flash-Next-only names and zero Qwen4-only names. Dense Qwen3.8 vs Qwen4: 50 equal, 282 different, 519 dense-only, 770 Qwen4-only.

## PLE follow-up

PLE table contains 128 shards. Total table elements alone: Qwen4 20,480,458,752; Flash-Next 51,200,245,760. Shard 41 center block (32 rows) RMS 0.244303256 vs 0.007587006, ratio 32.20; stable rank 12.90 vs 13.65. This is a single unaligned sample, not proof of global scale or functional significance. No semantic correspondence is assumed for row addresses across models.

Follow-up `qwen_ple_audit.py` pins the same revisions, samples seven shards at three relative positions, reports RMS/rank distributions and stored address metadata. No gradient, no writes, no activation inference. Even a replicated scale difference would need to be interpreted together with normalization and downstream projection weights. Causal PLE edits require verified hash implementation, collision analysis, matched placebos, unseen paraphrases and preservation tests.

## Replication: PLE stratified audit

[Run 47431031915](https://github.com/FiveTechSoft/weights/actions/runs/47431031915), artifact 15893407629, verified ZIP SHA256 `fbbf3084a6dec9d81fb1d82832a7ee6035700c37d6a6febe664750779df25e41`. All 42 blocks completed; 672 rows per model, both BF16. Range bytes charged 491896.

| Metric | Qwen4 | Flash-Next |
|---|---:|---:|
| Block RMS min | 0.239765838 | 0.006984354 |
| Block RMS median | 0.245656982 | 0.007630543 |
| Block RMS max | 0.249673620 | 0.007973076 |
| Median stable rank (32-row blocks) | 14.176836 | 13.324060 |

Median RMS ratio 32.19. Stored hash multipliers identical: [23703573157769, 20109073645365, 8052911324071]. Sixteen head capacities differ (~10M vs ~20M), so addresses are NOT directly interchangeable. Logical rows vs physical rows include padding (Qwen4 498 rows; Flash-Next 90). Same multipliers alone do not prove identical hash algorithm or tokenizer mapping.

Next probe `qwen_ple_projection.py` measures sampled key/value projection rows and raw projected synthetic embedding combinations, separately from normalization and actual token-conditioned activations. It tests scale compensation, not knowledge strength. No model edits or end-to-end inference have been performed.

## Text-to-address validation

[Run 47458786971](https://github.com/FiveTechSoft/weights/actions/runs/47458786971): scalar/Torch hash parity and EOS tests passed; the live audit failed on HTTP 404 when requesting root tokenizer.json. The pinned Qwen4 repository uses a reference tiktoken tokenizer and offers tokenizer-compat/tokenizer.json. The fix is scoped to ordinary raw text, explicitly excluding control token literals; no claim of parity with the production chat formatter. The next live run must validate actual row reads and report shared exact n-grams separately from hash collisions. Do not write checkpoint rows until real token/address parity with the serving engine and a behavior-based target are established.

## Address audit and conservative compilation

[Run 47462055967](https://github.com/FiveTechSoft/weights/actions/runs/47462055967) succeeded, artifact 15906978934, ZIP SHA256 verified `d145c815f88d597ca890997888670b75724dc9d2807d2dc8159231fdf919ec26`. 109848 range bytes, 16 real rows retrieved, zero distinct-context collisions within this ten-prompt English cohort. The Spanish prompt was not actually included by the tokenizer fix. No production tiktoken/chat parity yet.

Against the union of six control prompts, the four target prompts have respectively 8/112, 24/144, 24/144 and 56/128 exclusive rows. The intersection of all four exclusive sets is empty. The 8 exclusive original-prompt rows are shared by the first paraphrase but not the other two. All 16 final-token rows of the original prompt also appear in the population and fictional-country controls; none of those 16 occur in the three target paraphrases. These are cohort-local findings, not global collision guarantees.

`qwen_ple_compile.py` selects a token with rows absent from the control cohort, solves a regularized raw value-projection problem with a key-projection penalty, quantizes back to BF16, and exports an overlay of replacement rows with base revision and source row hashes. Default synthetic reachable target is a plumbing test only. Gates: relative row delta <= 5%, raw target error <= 10% after BF16 conversion. A real behavioral target, engine parity, persistent application and behavioral preservation remain open. No original checkpoint is modified. 

## First compiled patch and persistence gate (2026-12-05)

[Run 47493810348](https://github.com/FiveTechSoft/weights/actions/runs/47493810348) succeeded; artifact 15920893964, published digest `2ccc11c2ea48ad6662c1714ec4e89251893b508a308f82851cb71cd64dfb4dfa`. The 8 selected rows at position 3 (1024 components) exclude the 584 addresses of the six controls. For the synthetic reachable value target, the selected BF16 patch changed row norm by 2.4442%, with relative value error 6.7408%. Key penalty 0.01 yielded 10.5829% value error; the sole passing candidate had zero key penalty. This is NOT a balanced or semantic edit.

`qwen_ple_overlay.py` independently checks revision, row coordinates, source hashes, BF16 replacement values and protected addresses, exports original and replacement rows for rollback, and offers a local safetensors materializer copying affected shards only. Untouched files are linked, not independent writable copies. No full model was materialized in CI. Initial [run 47496717463](https://github.com/FiveTechSoft/weights/actions/runs/47496717463) failed on missing NumPy in safetensors serialization; workflow dependency corrected. The updated audit also measures reference Q5_0/Q8_0 row quantization survival; these are not official imatrix-calibrated GGUF bytes. Official GGUF uses Q5_0 PLE in Q4_K_M and Q8_0 PLE in Q6_K (https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF). Next gate is verified quantized-row mapping/patching plus full inference; do not infer a knowledge improvement from the synthetic target. 

## Verified reversible overlay and reference quantization

[Run 47496810417](https://github.com/FiveTechSoft/weights/actions/runs/47496810417) succeeded. Artifact 15922867260, published SHA256 `2cac7d95df0fb2fdeb0aae548e1b919c4e877881d90a962919647c5d625cabb8`. All 8 actual BF16 source rows verified, 938 changed components, 7544-byte reversible overlay saved/reloaded exactly. Synthetic row-write, untouched tensor and rollback tests passed. No full model was modified.

Reference Q5_0 roundtrip: delta cosine 0.451999, norm ratio 2.18642, relative error 1.95036. Reference Q8_0: cosine 0.963283, ratio 1.06093, error 0.285693. Both retained a nonzero change in all eight rows. Q8_0 is the preferred next test, not yet proof of behavior.

`qwen_ple_gguf_patch.py` now reads the official Q6_K GGUF header and target rows using bounded HTTP ranges. It checks PLE hash metadata, tensor geometry, Q8_0 encoding, and actual quantized row agreement with BF16 (relative error <=2%). It constructs a byte-level edit and same-row randomized placebo using the actual quantized base; gates fixed before execution: edit cosine >=0.90 and norm ratio 0.8..1.2 against BF16 delta; placebo absolute cosine <=0.2 and norm ratio 0.8..1.2 against quantized edit. Original bytes are retained. The official GGUF audit is pending; no full inference or knowledge acquisition has been shown.

## Actual Q6_K GGUF mapping (2026-12-05)

[Run 47497438043](https://github.com/FiveTechSoft/weights/actions/runs/47497438043) failed on HTTP 404; the current official repository had no Q6_K. [Run 47510001998](https://github.com/FiveTechSoft/weights/actions/runs/47510001998) passed after pinned inventory discovery and exact HTTP range checks. Actual source: ggml-org/Qwen4-35B-A3B-GGUF-old, revision `139730111990ae9f6dee8c4660d15a3b7a127c95`, Qwen4-35B-A3B-Q6_K.gguf. PLE tensor per_layer_token_embd.weight shape [128,160003584] in GGUF order, Q8_0 row bytes 136, table offset 436603808. Eight sampled actual source rows match BF16 with relative errors 0.4629..0.5393%. All fixed gates passed: edit cosine 0.978826, magnitude ratio 1.021975, relative delta error 0.209193; placebo/edit cosine 0.016391, magnitude ratio 1.002255. Total HTTP range bytes charged 20972608. This is a verified byte-level overlay of actual GGUF rows, not a fully rewritten GGUF or a semantic edit.

`qwen_ple_causal.py` prepares a local inference smoke test with a Qwen4-capable llama-server and a private copy of the exact source GGUF. Four arms: base, same-row placebo, WSP, and restored base. Before scoring, runtime tokenizer IDs must match the pinned audit; no chat template, temperature -1, one generated token, no prompt cache or speculative decoding. It measures a lower bound on full-vocabulary TV using shared top-64 probabilities plus a remainder bin. This detects a causal next-token distribution change, not knowledge acquisition. The runner needs the source GGUF, a compatible server binary and approximately 51 GB additional free disk. No full inference has been executed. GPU layers default to 24 and may require adjustment for the hardware.

## Local runner validation and native prefix causal gate

[Run 47538304596](https://github.com/FiveTechSoft/weights/actions/runs/47538304596) passed synthetic multishard BF16 binding, isolated write, source mismatch rejection and rollback, and causal runner self-tests. Full-model inference still unexecuted. Main's parallel Qwen4 research (PRs #125, #126, #128, #130; open #131) establishes a native expert inventory, slice writes, and first-layer router capture; it does not demonstrate semantic improvement of Qwen4. PR #132 reports local Qwen4 as an editor of TinyLlama, not of its own weights.

To move beyond linear projections without requiring a full checkpoint, `qwen_ple_native_prefix.py` executes the complete original first decoder layer with actual routed expert slices loaded on demand, then native second decoder PLE, attention and hyper-connections up to the second router. Uses pinned Transformers runtime `08641c5b43aff7e606734299c606e3a62171bc5f` and Qwen4 revision `849378c8db0d4537b7c6731738147378729d8920`. The eager expert implementation is adapted only to load selected slices; native PLE hash IDs must equal the recorded audited addresses. Three frozen prompts: original capital completion, first paraphrase, population control. Compare base, matched same-row BF16 placebo, WSP, and restored base. Fixed gates: target hits, control does not hit, exact restoration, exact untouched-control activations and routing, four native hash checks per prompt, relative L2 change >=1e-5 in target PLE output and router logits. Relative effects, changed components, and top-k changes reported. Cap 1536 MiB HTTP range budget, no full checkpoint; source weights remain unchanged. The edit is still synthetic, and this experiment does not compute final logits or certify knowledge acquisition. Native prefix execution pending in CI; full-model improvement still open.

## Native PLE-to-router causality: supported

[Run 47577064696](https://github.com/FiveTechSoft/weights/actions/runs/47577064696), artifact 15956627399, published ZIP SHA256 `7ee9cc9b4275192808c81754e019b8ccfad1dc5e1a84618e4b8e91e76700b366`. All 7 fixed gates passed; 653648960 range bytes, 68 selected layer-0 experts. Native hash parity on all three prompts and exact activation/router rollback. Original capital prompt WSP: 7864 PLE components, 3913 router-input components, 40 router logits changed; relative router-logit L2 0.00088911684, one token's ordered top-8 changed. First paraphrase: relative router-logit L2 0.00075002166, no top-8 change. Population control: exact zero change under WSP and placebo. Matched BF16 placebo norm ratio 1.0001458 and cosine -0.00190056, original target relative router L2 0.00095605903 and one token's ordered top-8 changed. Thus evidence establishes selective causal influence, NOT superiority of WSP, semantic learning or full-model improvement. A top-8 ordering change is not necessarily a change in expert membership; the next experiment explicitly tests membership.

## Directed routing control

`qwen_ple_directed.py` and opt-in `--directed` prefix runner select the highest-logit inactive expert at the final token of the original discovery prompt, with expert ID as tie-breaker. Estimate directional sensitivity of its margin against the eighth-ranked other expert through 16 orthonormal directions, paired +/-2% probes (BF16-rounded), one fixed final 4.5% dose and total weight delta <=5%. No backpropagation. Eight fixed-seed same-row orthogonal randomized placebos, post-rounding norm ratios 0.95..1.05 and absolute cosines <=0.1. No fitting or dose selection on paraphrase or control. Fixed gates: discovery expert enters top8, margin gain >=0.015625, exceeds all eight placebo gains; positive paraphrase margin gain exceeding all eight placebos; exact all-arm negative control; exact rollback. Original seven prefix causal gates must also pass. Export directed patch only on all directed gates passing. Zero sensitivity or failed gates are negative results, not reasons to loosen thresholds. Scope remains native prefix routing, not expert specialization or factual acquisition. 
