# Row 57: trained controllers on a repeated block of Qwen 0.8B, against the same controllers without the loop — plan fixed before any training

Follows row 56 (§45.40): run untrained, `span16x2` (layers 0-19 then 4-23, Inkling's span) cost ×1.25 perplexity and
KL 0.26, the least of the repeats at 40 layer passes. Inkling 2 Mini trains small controllers at every looped layer
(`lab/runs/model_report/inkling2mini_vs_varloop.md`). Question: with a controller trained on the second pass, does
the loop *add* anything, or does the controller only learn to switch it off? The comparison that answers it is not
loop+controller vs the untrained base (training on WikiText alone lowers WikiText perplexity) but loop+controller vs
the **same controller trained on the base order without the loop**.

**Model:** Qwen3.5 0.8B (`hf_cache/qwen35-08b-hf`), CPU, bf16 weights frozen. Same layer objects as row 56.

**Controller:** a per-channel gain on a layer's update, `h_out = h + g ⊙ (layer(h) − h)`, `g ∈ R^1024` in fp32,
initialised to 1 (so an untrained controller changes nothing). 16 gains, 16 384 parameters per arm.
| arm | order | controllers on | at init equals |
|---|---|---|---|
| `ctl_base` | 0-23 | layers 4-19 (their only pass) | `base` |
| `ctl_loop` | 0-19, 4-23 | layers 4-19 of the second pass (first pass untouched) | `span16x2` |

**Training (fixed):** WikiText-2 **train** (`data/bench/wikitext-2-raw-v1.zip`, `wiki.train.raw`), 512-token chunks,
order shuffled with seed 0, the same chunk sequence for both arms; batch 1; Adam lr 5e-3, no weight decay, no
schedule; next-token cross-entropy. **200 steps per arm**, or 100 if the one-step smoke takes more than 25 s per
step (decided from the smoke, before any evaluation). Resumable: gains, optimiser state and step saved every 10 steps.

**Evaluation (as row 56):** WikiText-2 **test**, first 32 chunks of 512 tokens (perplexity, KL to `base`, top-1);
HellaSwag first 200 tasks (mean log-prob per ending token). Arms evaluated: `base`, `span16x2` (both untrained),
`ctl_base`, `ctl_loop`.

**Readings (fixed):**
- **G0 guard:** untrained `base` ppl 20.74 and `span16x2` ×1.25 reproduce row 56 (to 2 decimals); otherwise stop.
- **K1 the loop adds:** `ctl_loop` has lower NLL than `ctl_base` on ≥ 24 of 32 test chunks (two-sided sign test,
  p ≈ 0.007) and lower overall perplexity.
- **K2 recovery:** `ctl_loop` ppl ≤ untrained `base` ppl.
- **K3 collapse:** mean of the 16 384 second-pass gains < 0.25 → reported as "learned to switch the loop off" (K1 is
  then read as nothing about looping). Per-layer mean gains reported for both arms.
- **K4 out of domain:** HellaSwag, `ctl_loop` vs `base` and vs `ctl_base`, paired exact binomial.

**Prediction:** `predictions.md` row 57, written before any training.

**Not done here:** Inkling's gate / forget / down controllers (rank 64); training the loop's weights; more than one
seed; the 9B; generation tasks. One run per arm, so K1 is about this run, not about the method's variance.
