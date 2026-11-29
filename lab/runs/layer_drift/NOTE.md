# Per-layer drift, MiMo-V2.6-Distill-Qwen-9B vs Qwen3.5-9B (2026-11-29)

Status: PROVISIONAL magnitudes, firm shape. Read from weights, no model run.

Method: for ssm_beta, ssm_out and ffn_down of every layer, relative L1 drift per row,
sum|D-B| / sum|B|, D = MiMo (bartowski Q6_K GGUF), B = base (unsloth Q6_K GGUF).
Only those tensors were fetched (HTTP range reads, 3.6 GB per model) by fill_ranges.py;
layer_drift.py computes the table. Output: layer_drift_ssm_ffn_down.json (80 rows).

Quantization floor: an analytic estimate, not a re-quantization. Uniform noise with step
max/levels per block (Q6_K block 16, 32 levels; Q8_0 block 32, 127 levels; F32 = 0), mean
abs error step/4, the two models combined in quadrature. Excess = drift - floor. Expect
roughly +-0.01 error on excess.

Result: floor means ssm_beta 0.007, ssm_out 0.009, ffn_down 0.028; observed drift is 5-20x
the floor except late ffn_down. ssm_out excess is flat (0.054-0.075). ffn_down is 0.08-0.09
for layers 0-27 and falls to 0.039 at layer 31. ssm_beta rises with depth, 0.047 (L1) to
0.12-0.175 (L8-L30). Drift is diffuse (p99 only ~1.5-2x the mean).

Limitations: ssm_beta is F32 in MiMo and Q8_0 in the base, so its floor covers the base only.
No attention, ffn_up or ffn_gate in this table. No link between drift and loop behaviour
was measured; the ssm_beta/loop connection is a hypothesis.

## Addendum: all matrix kinds (same method, attn_*, ffn_up, ffn_gate added)

Question: is ssm_beta an outlier? Mean excess over the floor, per kind (layer_drift_all_kinds.json,
224 rows): ssm_beta 0.124, ffn_gate 0.101, ffn_up 0.086, ffn_down 0.080, attn_q 0.075,
attn_k 0.077, attn_gate 0.073, ssm_out 0.065, attn_qkv 0.053, attn_output 0.036, attn_v 0.032.
Verdict: ssm_beta is the most moved kind but only ~1.2x ffn_gate, so not a clear outlier.
Its rows are short (32 values), so its per-row figure is noisier. Attention output and value
projections move least. Same limitations: analytic floor, base/MiMo quantization types differ
for some tensors (several MiMo tensors are Q8_0 where the base is Q6_K), no link to behaviour.
