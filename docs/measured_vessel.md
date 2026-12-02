# Measured dose calibration and pairwise geometry

WSP-Lang 0.9.1 already contains balanced_steer, world_scope and vessel_cap with GGUF/config/NPZ interfaces in balanced_governance.py. Those public contracts are unchanged. This branch ports only the additional measurement API and pairwise diagnostic from PR34.

## Actual measured Qwen result

Original PR34 run [46817986932](https://github.com/FiveTechSoft/weights/actions/runs/46817986932), artifact15574765321. Source pinned Qwen2.5-0.5B, 24 layers, edit layer20 down_proj. 3 arms x 5 doses x 44 prompts = 660 principal evaluations. Status NO_FEASIBLE_GAIN: base and every dose 1/20 factual hits; 19/24 baseline preservation hits (9/12 arithmetic, 10/12 code), zero lost baseline hits. At dose1 raw max KL .05705649, balanced .04524891, both exceed norm budget .05. Balanced retains .961739 of raw Frobenius norm; protected rank84, FP32 relative action6.46e-10. No behavioral benefit, no write. The math/code cohorts are single-token diagnostics, not GSM8K or HumanEval. The artifact digest 6895c45bd81739799154863b71910f24c1010791c011928f212dcb9e37217fbf matches GitHub API; independent audit of exported predictions and per-row KL recomputed all15 candidate aggregates, eligibility and null selection; not an independent logit rerun.

## API

`engine.vessel_measure.measure_doses(model, deltas, doses, objective, preserve, max_kl=..., max_relative_delta=..., max_preserve_drop=...)` takes an exclusive CPU FP32 eval-mode model and fixed tokenized development cohorts. Functional calls use temporary replacements of unprotected untied tensors; exact zero-dose parity, source-state digest and restoration checked. It selects only a measured positive objective gain with worst-row KL and tensor norm inside bounds, and preservation lost baseline-correct answers/cohort size inside budget. A new success cannot conceal a lost old success. The result can be null. It is not a patch authorization, not a joint per-layer dose optimizer, not a full sequence evaluator. Source/evaluator provenance must be fixed by caller. No checkpoints written.

## Language

`step gate_matrix file=directions.json out=pair_report.json`

Input JSON contains only a directions map of names to vectors in a verified common coordinate system, e.g. {"directions":{"close":[1,0],"explore":[0,1]}}. Output includes each pair's cosine, cross term 2 a dot b, and squared norm of sum. 22 directions produce 231 pairs. No prediction of constructive/destructive *behavior*. Existing reports cannot be overwritten. Dry run creates no files.

The existing vessel_cap NPZ API remains unchanged; the measured API adds a preservation veto, and is currently Python-only. A later sealed behavioral validation is needed before linking this to a writer.
