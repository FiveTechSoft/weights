# K2W-R2: five knowledge blocks, fixed new fixture (2026-12-03)

R1 passed 20/20 gates (run 47089104072, archived results_selective_replay_r1.json). R2 asks whether five distinct relations can be materialized together and separately. These are factual modules, not five general reasoning skills.

Same pinned Qwen2.5-0.5B revision, BF16 CPU, seed 20261202, layers 4..8, 35 residual-vector steps, lr .25, KL .1, clamp .75, variance .99, max preserve .70, lam .05 as R1. One sequential compile of ten new fictional facts in five batches of two. No parameter tuning, donor or model weight gradient; hidden target vector optimization uses gradients. Canonical materialization uses no gradients. New held-out templates, not used to fit, fixed in fixture before execution. Small cohort, no external blind seal.

Arms: base; all five; five singleton sets; five leave-one-out sets; empty. Also report compiler sequential and matched-norm placebo. All candidate inference is plain cold-loaded native model, greedy full answer token sequence, same prompt and budget. Use existing C0 and preservation probes, new unknown subjects per relation (20 queries), fixed ten answers. Score six held-out prompts per block (two facts x three templates). No post hoc exclusions.

Gates:
- Base <=3/30 held-out hits; all >=24/30 and >=5/6 in every block (thus effectively >=25/30). All within 3 hits of sequential cold, at least 15 hits over compiler placebo.
- Each singleton: retained >=5/6 and loses <=1 hit vs all; each inactive block <= its base count +1.
- Each leave-one-out: each retained block >=5/6 and loses <=1 vs all; omitted <= base count +1.
- Every nonempty candidate: >=90% retention of base-correct same-relation and unrelated queries (separately, denominator nonzero); unknown false hits <= base+1/20.
- Empty: original source fingerprint, all original safetensors file hashes, identical greedy predictions for all evaluated rows.
- All gates required; no retries on behavioral failure or redefinition of threshold. Timeout or exception is not scientific failure. Artifact retains actual factors, spec, raw token predictions, states, summary, source fingerprint and compiler report. Report the full 13-arm matrix even if not supported.

This tests scaling the number of modular factual relations while holding total facts at ten. It does not establish scaling to 50 facts, independent compilation of separate bundles, reasoning skills, or general semantic learning. Only after passing consider those distinct questions.
