# WSP-MiMo protocol: improving mathematical reasoning (v1)

Goal: produce ONE improvement in MiMo-V2.6-Distill-Qwen-9B mathematics via WSP that is
verifiable, reproducible and explainable, WITHOUT degrading programming or instruction following.
(human driver: Antonio; scientific executor: opencode agent with wsp.py)

## Golden rules
1. BLIND HOLDOUT: math500 and holdout-code/instructions are NOT used to design the modification.
   They are only evaluated at the end (once per candidate or when closing the iteration).
2. DIAGNOSIS: errors are analysed ONLY on the diag set (GSM8K train fixed sample.
   First 8 task ids with seed 42+i).
3.KEEP-IF-BETTER + HOLD-OUT: the modification is kept only if diag improves AND the 3 holdouts
   do not drop (math >= baseline, code/IF >= baseline-2pts).
4. PLACEBO to distinguish quantisation noise: same edit shape (same target_frac,
   same layers) on a CONTROL tensor (e.g. an uninvolved ffn_down layer: blk.8) ->
   if the placebo "improves" just as much, the effect was noise/requant and the hypothesis is discarded.
5. Budgets (journal): read<=200, write<=20, fwd-evals<=6/session. Blog sampling:
   temp 0.6 top_p 0.95 top_k 20 max_tokens 2048 fixed seed per problem.
6. Each candidate => new file in servidos (never overwrite) + manifest with fingerprint.

## Sets
- diag: data\gsm8k_train.jsonl first 8 (seed 42..49)
- holdout math: data\math500_test.jsonl fixed sample (the first n according to eval, never for designing)
- holdout code/IF: C:\temp\opencode\rl_oss_prompts.json subsets code/general/cyber

## Metric
GSM8K: numeric match (####); MATH-500: \boxed{} and numeric fallback; normalised exact match.

## Procedure
R0. Baseline: eval diag + holdouts of the ORIGINAL model (servidos none). Record.
R1. Diagnosis: classify diag set failures (arithmetic/logic/format/loop/answer
    format). Mechanical identification: rows/tensors with shared drift across layers
    (wsp delta -k), p95 outliers (wsp stats), loop tokens (markers).
R2. Hypothesis: formulate 1 mechanical hypothesis (component X encodes behaviour Y).
R3. Candidate E# : spot edit in ediciones\ (subtract-direction/scale/blend),
    wsp edit -> diff -> placebo -> eval diag. Only if diag improves: eval holdouts.
R4. Verdict: keep/discard + record (journal + AgentBrain). Next hypothesis.

## Status
- R0 baseline pending (after closing E1 agentic loop).
- E1 agentic loop: in progress (technical: validates complete pipeline).

