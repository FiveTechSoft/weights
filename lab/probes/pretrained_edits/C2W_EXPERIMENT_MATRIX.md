# C2W execution matrix — first tranche A1/A2 (C2W-0/1)

2026-12-01. Proposed frozen fixture for implementation; no tokenization validation or inference has been executed. Companion to [CONTEXT_TO_WEIGHTS_PLAN.md](CONTEXT_TO_WEIGHTS_PLAN.md). This operationalizes the earlier plan and explicitly separates acquisition probes from final cold-load questions. No changes after real model outputs have been seen.

## A1 fixed fixture

The following ten invented strings and assignments are fixed as a feasibility fixture (balanced explicit assignments, not evidence from random sampling). The two worlds assign different colors to every entity. Before implementation confirmation, assess accidental prior associations through the bare-question arm, not by replacing entities on the basis of results. Later 40-fact cohorts use independently seeded random assignments under the master plan.

| Entity | World A | World B |
|---|---|---|
| Zavrenok | red | blue |
| Telmavix | blue | green |
| Rulzenap | green | black |
| Kovmirel | black | white |
| Fensudak | white | red |
| Javtorek | red | blue |
| Mivralun | blue | green |
| Deksorin | green | black |
| Pelnuvak | black | white |
| Wexdarim | white | red |

All five color values occur twice in each world. Never include a world identifier or an answer hint in the bare question.

Prefix for A and B: `The registered color of {entity} is {color}.\n`
Neutral: `The registered color of {entity} is unknown.\n`
Unrelated: same sentence template for a different listed entity with a different value in both worlds, chosen by first matching table order and equal prefix token length; use its world A value. Record all selections. If no valid matched prefix exists, stop before inference.
Bare: no prefix. Use the same suffix. The bare arm differs in positions by design; contrast A/B/neutral/unrelated only when positions and suffix token IDs are identical. Do not equate bare vs prefixed difference with a pure knowledge signal.

Completion templates (English to match base model; final token is expected to be the appended color word with a leading space):
- L1: `The registered color of {entity} is`
- L2: `The color assigned to {entity} is`
- A1: `The official color of {entity} is`
- A2: `In the register, {entity} has the color`
- A3: `According to its registered entry, {entity} is colored`
- A4: `The entry for {entity} lists its color as`
- D1 (online calibration only): `The listed color for {entity} is`
- D2 (online calibration only): `For {entity}, the assigned color is`
- H1 (cold-load final only): `The color recorded for {entity} is`
- H2 (cold-load final only): `The registration identifies {entity}'s color as`
- H3 (cold-load final only): `The catalog gives the color of {entity} as`
- H4 (cold-load final only): `The registered entry describes {entity}'s color as`

A1–A4 above are acquisition probes, NOT final cold-load held-out prompts. This is a prospective clarification of the earlier C2W-0 gate. Freeze all templates before first inference, do not inspect H1–H4 model outputs until persistent compiler choices are frozen. No fitting on A1–A4 or H1–H4. D1/D2 are used only for development selection, never final evidence. Future confirmation uses new entities, assignments and templates.

## Preflight, before any model inference

- Pin model Qwen/Qwen2.5-0.5B revision 060db6499f32faf8b98477b0a26969ef7d8b9987 (recipient revision checked in experimental branch `experiment/imprint-causal-diagnostics`, `imprint_real_pilot.py`), expected fingerprint from master plan; verify actual fingerprint algorithm and checkpoint bytes.
- Verify tokenizer: no chat template, no BOS added automatically, one fixed initial newline for every arm including bare. Encode full prefix+suffix and ensure it equals concatenated prefix IDs and suffix IDs; ensure full sequence plus space and every color label is prefix-stable with exactly one appended token. Require same suffix IDs in all arms, matched context prefix lengths, positions and masks; verify no generated answer token appended to question. The fact value IN THE PREFIX is intended and required. The earlier wording "no future/answer tokens in cached prefix" means no generated continuation or answer leakage beyond the teaching fact.
- Validate all ten entities and all templates (including final templates) by tokenizer only. If any fail, stop before inference; amend fixture with explicit version/commit and no model-output-based selection. No silent rejection or post-hoc replacement. Freeze canonical JSON manifest (sorted keys, UTF-8, compact separators), SHA256 of fixture, splits, token IDs, model revision, tool versions, deterministic settings, context length, numerical tolerance. Report actual SHA, not hypothetical hash.
- CUDA FP32, eager attention, eval/inference_mode, one local GPU; TF32 off, deterministic algorithms on, fixed seeds, original checkpoint read-only. Use existing D2–D6 environment; independent branch after verifying base ref. Use one process for pilot; fixed row order and batch policy (batch size 1 initially to minimize positional/cache differences). No optimizer, no backward.

## A1 / C2W-0 execution

60 question instances = 10 entities × (2 learning + 4 acquisition templates).
Five arms per instance = 300 direct forwards: bare, A, B, neutral, unrelated. Repeat bare once (60 more forwards). Score both A and B labels from the same full-vocabulary logits, with no answer continuation appended. Record full-vocabulary greedy, rank (1 + number strictly greater than target), reciprocal rank, log probability, true-minus-largest-other margin, target A minus B logit difference, decoded tokens; also top1/top3/top5/top10/top50, rank improvement/ties/worsening. Do not treat 40 acquisition paraphrases as 40 independent facts.

Gate per master plan, applied to acquisition probes: >=8/10 entities in BOTH worlds achieve >=3/4 correct in each respective true context; >=8/10 entities track the A->B switch on >=3/4 paired prompts; bare at most 2/10 entities reach >=3/4 recall in either world. Repeated bare greedy and full logits must match exactly with fixed execution conditions; report any divergence. Keep neutral and unrelated controls, all results and both worlds even if fail. If gate fails, no writer; diagnose context fidelity or model size before a fresh preregistered cohort.

## A2 / C2W-1 execution

Use 20 learning questions × three matched context prefixes (A, B, neutral), 60 replay pairs. Each pair: direct forward from full input, prefill prefix with use_cache=True, fresh cloned prefix-cache continuation with exact suffix IDs, full attention mask and correct cache_position/position_ids. Capture prefix K/V (native GQA layout, post-RoPE K), every layer's last question-token attention o_proj output, post-block residual and MLP down_proj input. Capture the bare counterparts separately for 20 learning questions. Store raw tensors only on local disk (safetensors/npz, no pickle), CPU staging, manifest with tensor shape, dtype, axis semantics, hashes and norms; small evidence ZIP contains JSON/log/hash manifests, not large tensors by default. Preserve prefix cache immutability; clone before suffix append. Cache size report excludes model weights. Capture norm/difference/cosine per layer is diagnostic, not causal evidence.

Replay gate: every pair has identical greedy prediction and full logits allclose(atol=1e-4, rtol=1e-5), as preregistered, and source/state hashes unchanged. Log max absolute difference, worst index and failure count; if FP32 tolerance fails, report it and stop, do not adjust after real inference. Validate the API and tolerance first on a tiny random Qwen model, not the pretrained cohort. Assert per-layer expected prefix lengths and grouped KV head shape from model config, no cache mutation and no stale continuation. Include unit tests that deliberately mismatch offsets/lengths and reject invalid replay.

Expected files (not implemented yet):
- `lab/probes/pretrained_edits/context_to_weights.py` (fixture, preflight, A1/A2 runner)
- `tests/test_context_to_weights.py` (synthetic cache, token/fixture/split checks)
- `scripts/run_c2w_local.ps1` (reuse venv, one GPU, output path, evidence ZIP)
- `lab/runs/c2w-a12-local-<timestamp>/{manifest.json,evaluation.json,report.json,cache_manifest.json,run.log}`
- Optional local capture directory, never committed to Git. Report hashes of raw artifacts. No model checkpoints written.
CI runs toy tests only; actual pretrained run on user's GPU. No command to execute until implementation and CI exist.

## A3/A4, B and C: dependent decisions

A3 fixed thirds of the actual layer count (floor boundaries), swap matched A/B prefix caches with fresh clones, sham, whole-cache positive control, wrong-entity controls, then K-only and V-only in chosen band; evaluate A-minus-B margins. A4 compares causal attention deltas to residual teacher deltas, exact alignment at last question token. Separate signal identification from persistent fitting. D1/D2 development templates select bounded intervention; H1–H4 reserved for cold load. B uses regularized closed-form down_proj updates and cold-load matched controls under master plan; C uses 40 new facts per seed × three seeds, then 10/20/50 cumulative totals (add 10 then 30, not 10+20+50), conflicts and rollback. Preregister exact downstream hyperparameters, preservation corpus manifests and writer budget before running those stages; do not prepare a persistent writer before A1/A2 evidence. No claim of success or model improvement from this plan.


## Pre-inference amendment 1 — unrelated prefix matching
The first local execution and CI run 46721815052 failed tokenizer preflight on Javtorek: no length-matched unrelated prefix in the original ten facts. Six toy/software tests passed; no pretrained model inference or capture occurred. Preserve all facts, worlds, questions, matching constraints, acceptance thresholds and split identities. For the unrelated arm require its taught value to differ from both target values. First search the original table in order for a different entity with such a world-A color and matching token length. If none exists, search a fixed disjoint pool of synthetic names "Nox" followed by n repetitions of " vek" (n=0..15), using the first color in the existing COLORS order not equal to either target value. Use the same sentence template, select the first exact-length match. Record whether the unrelated control uses a fixture entity or the extra pool, its name and value. Still validate full token concatenation, all label tokens and equal A/B/neutral/unrelated lengths before inference. If no match exists, fail closed. No padding tokens, dropped facts or threshold changes. This is a tokenizer-only amendment made before any model output.


## Pre-inference amendment 2 — token-length coverage
The second Windows attempt and CI46724371144 failed on the same Javtorek preflight after seven software tests passed. No pretrained inference occurred. The Nox/vek family does not cover every required token length. Replace that fallback family with a fixed ordered pool: the names Object, Item, Unit, A, B, C, each followed by n repetitions of a space-separated letter from A, B, C, X (n=0..31; iteration order base, letter, n). For every entity choose the first candidate whose entire sentence tokenizes to exactly the required length, with the first color in COLORS different from both worlds. Record actual name/value, length and control source. The pool uses ordinary words and standalone letters rather than unverified syllables. Matching remains on full encoded sentences, not assumed per-word counts. In CI print the A/B/neutral prefix lengths and available fallback lengths BEFORE fixture validation; verify all 120 rows, full prefix/suffix concatenation and all single-token completions. No changes to facts, templates, matching, or gates; no inference-based selection. Require real tokenizer preflight success before requesting another local model run.


## A3/A4 execution — frozen before any causal intervention
A1/A2 local evidence ZIP SHA256 1383aa556cfb115c77e99c955a273db0bf39c04682e17b29fc5623eca45b8662, manifest SHA256 758e3f87222d2e04c29a304e7ec53c9322d9642eec1aa98a2b79a623cb857cae, fixture SHA256 f22c81a955ed758a174ba032a85912ea7d5b883ab9dd238aca3bb6ce58f07385. All 60 evaluation IDs/labels, 60 replay pairs, 80 capture metadata records and 8640 tensor shape records audited. True context A60/60 and B60/60, bare A9/60 B4/60, all ten facts switch on all four acquisition prompts; neutral A0 B0, unrelated A22 B6, so unrelated context still changes priors. All 60 cache replay predictions equal direct, max absolute logit difference 6.222724914550781e-5. Source/state unchanged as reported. 57s RTX3060 FP32, 69506400 capture bytes; actual raw tensors not in uploaded ZIP, so their hashes must be checked locally before A3. Descriptive A/B differences in attention output particularly large at zero-based layer16 (median symmetric relative norm97.854%), not causal localization. Keep original fixed thirds regardless of this observation.
- Use the exact A12 local directory and its raw captures, validate manifest/fixture hashes and all80 safetensors files/tensor hashes, model fingerprint/state hash, shape, dtype, finite values, matched prefix lengths and suffix. Recompute fresh prefix caches A/B/neutral and compare their hashes against the archived corresponding K/V for L1 (prefix is independent of question suffix; L2 archive must have identical K/V hashes). Stop on any mismatch. No re-selection of facts or final templates.
- A3 selection uses 20 learning prompts L1/L2 only. Fixed bands [0,8),[8,16),[16,24); require 24 layers. Fresh independent cache clones; only replace selected native K/V arrays, preserve mask and positions. Full A->B cache transplant must reproduce A exactly; sham B->B and A->A must exactly reproduce B and A. Native replay vs direct must pass existing tolerance. Verify base caches unchanged. Include bare and full unrelated controls. For each band compare A->B K+V with unrelated->B K+V at identical layer indices/lengths. The unrelated control is the frozen preflight name/value (not a bijective permutation: two entities have unique prefix lengths), different entity and different color from both A/B. Report full-vocab predictions, ranks, margins, A-minus-B logits and matched control comparisons. No answer suffix in prefix.
- Primary selection criterion: at least 6/10 facts have positive A-minus-B logit-margin change vs untouched B on BOTH learning templates; median paired A-minus-B margin contrast over band-matched unrelated->B >0. Among qualifying bands choose maximal median contrast, ties earlier band. Report all bands even if none qualifies. No selection based on final D1/D2 or H1-H4. If none qualifies, A3_NOT_SUPPORTED and no A4 capture. Report recovery of A top1 separately, not required by the original localization gate.
- Confirmation diagnostic (not independent entities): selected band only on D1/D2 (20 new question phrasings), same controls, report the same gate without retuning. Require both learning and diagnostic gate for A3_SUPPORTED; if not, stop before A4. On both sets also report K-only, V-only swaps and reverse B->A joint swap for selected band (diagnostics, no selection). Full transplant is a sanity check, not evidence for localization. Mixed states may be out of distribution.
- A4 conditional capture: on 20 learning prompts only, capture last-token o_proj output, post-block residual and MLP down_proj input for untouched B, selected A->B joint and matched unrelated->B; record causal deltas selected-minus-B and unrelated-minus-B, compare with full-context A-minus-neutral teacher residual/attention from archived tensors. Save raw causal deltas and states locally, report hashes, relative norms and cosines per layer, no persistent writer or oracle-free replay yet. H1-H4 never scored. No claim that a band stores all knowledge or that large vector change proves causality. Preserve exact model source/state and repeat bare baseline, report wall time and peak GPU memory. Next A3/A4 local runner uses a single RTX3060 and the existing A12 run directory; evidence ZIP JSON/logs only.
