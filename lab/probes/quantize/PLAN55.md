# Row 55: where the bits go, Inkling's way — plan fixed before the run

Follows rows 53-54 (§45.38). Inkling 2 Mini (Thinking Machines, `lab/runs/model_report/inkling2mini_vs_varloop.md`)
ships its weights unevenly: routed experts of layers 0-19 in NVFP4, those of the last 4 layers in FP8, and attention,
loop controllers, norms, embedding and unembedding in BF16. Row 53: uniform IQ2_XS on the 9B loops (GSM 4/100,
96 cuts); Unsloth UD-Q2_K_XL, also a per-tensor mix, gave GSM 21 at 3.59 bpw. Question: does the Inkling shape of the
allocation (low bits only on the MLP of early and middle layers; attention, the last layers and the embeddings kept
high) keep long reasoning at 2-bit MLPs, and is it the *place* of the bits or only their *number*?

**Arms** (from A0 Q6_K with `--allow-requantize`, as row 53; imatrix: the row 53 files, base and compiled; all
`rank-2048`, `mix_ink` and `uni3` also `dist-shift`):
| arm | recipe | question |
|---|---|---|
| `mix_ink` | `ffn_gate/up/down` layers 0-27 IQ2_XS; layers 28-31 every tensor Q4_K; every attention and SSM projection (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q/k/v/output`, `ssm_alpha/beta`) Q4_K; `token_embd` Q4_K; `output` Q6_K; `blk.32` (MTP, never run) Q4_K | R1-R3 |
| `uni3` | IQ3_S everywhere (llama-quantize's own mix), same imatrix | same bits, no Inkling placement |
| `compiled_mix` | `mix_ink` recipe on the compiled conclude Q6_K, its own row 53 imatrix | R4 |

Recipe written as `--tensor-type` rules before any build. Estimated `mix_ink` ≈ 3.7-3.8 bpw (from row 53's tensor
sizes); accepted band 3.4-3.9 bpw. If the build falls outside it, one fixed fallback before any measurement:
attention/SSM projections at Q3_K. `uni3` is the uniform type nearest in bpw (IQ3_S ≈ 3.44); the difference in bpw
is reported beside every reading, not corrected for.

**Readings (fixed; GSM8K /100, item-paired, exact binomial, both graders must agree):**
- **R1 placement vs count:** `mix_ink` vs `uni3`. Placement matters if `mix_ink` wins with p < 0.05.
- **R2 against row 53:** `mix_ink` vs `base_iq2xs` (does keeping attention and the last layers high stop the loops:
  cuts, GSM) and vs UD-Q2_K_XL (descriptive: different source, BF16 vs Q6_K).
- **R3 cost:** `mix_ink` vs base Q6_K on GSM, MATH, HumanEval, TriviaQA; `dist-shift` KL against row 53's arms.
- **R4 the edit on the mix:** `compiled_mix` vs `mix_ink`; gains split into recovered cuts and wins on items both
  finish (the row 53 lesson).
- Accuracy among finished items reported for every arm.

**Prediction:** `predictions.md` row 55, written before any build.

**Order:** after chain54 ends (GPU busy until then). Builds (CPU, ~20 min each), `mix_ink` dist-shift, `mix_ink`
rank, `uni3` rank, `compiled_mix` rank, compare. About 7 GPU h.

**Not done here:** quantising from BF16 (needs ~18 GB more disk); protecting only the edited `down_proj` rows
(row 54's QC decides it); NVFP4 itself (llama.cpp has no NVFP4 type in build 11936).

**Build note (2026-11-22, CPU, before any measurement).** `programs/quant55_build.wspl` and `quant55_build2.wspl`.
`mix_ink` 3.735 bpw, inside the band, no fallback; the type of every tensor checked against the recipe (llama-quantize
applies the first matching `--tensor-type` rule: blk.28-31 MLPs are Q4_K, layers 0-27 MLPs IQ2_XS, attention/SSM
projections and `token_embd` Q4_K, `output` Q6_K). `compiled_mix` 3.735 bpw, same types. `uni3` is **3.921 bpw**, not
the ≈ 3.44 estimated: llama-quantize's own IQ3_S mix keeps more tensors high. So R1 compares `mix_ink` against a
uniform arm with 0.19 bpw *more*, not fewer; reported beside the reading as the plan says, not corrected for.
Chain: `lab/runs/quant/chain55.sh` (first the row 54 remainder, then this row).
