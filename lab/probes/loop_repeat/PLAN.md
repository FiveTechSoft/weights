# Row 56: run a block of Qwen's layers twice, without training — plan fixed before the run

Inkling 2 Mini runs layers 6-17 of 24 three times per token (`loop_config.num_passes = 3`), with small trained
controllers (gain / forget / down, rank 64) at every looped layer; in the release those controllers are what changed
most against the research checkpoint (`lab/runs/model_report/inkling2mini_vs_varloop.md`). Question: does an
untrained model tolerate a repeated block at all, and where? If no block does, looping is an architecture that has
to be trained in, not something to graft on; if one does, it is the candidate for controllers (row 55 notes).

**Model:** Qwen3.5 0.8B (`hf_cache/qwen35-08b-hf`, 24 layers, pattern 3 linear-attention + 1 full-attention).
Blocks are whole units of 4 so the pattern is kept. CPU, bf16, no cache (each repeated linear-attention layer runs
its recurrence again on its new input). No weight changes: the same layer objects are called again.

**Arms** (execution order of layers):
| arm | order | layer passes |
|---|---|---|
| `base` | 0-23 | 24 |
| `mid8x2` | 0-15, 8-23 | 32 |
| `mid8x3` | 0-15, 8-15, 8-23 | 40 |
| `span16x2` | 0-19, 4-23 (Inkling's span: half the depth, in the middle) | 40 |
| `early8x2` | 0-7, 0-23 | 32 |
| `late8x2` | 0-23, 16-23 | 32 |

**Measures** (teacher-forced, deterministic):
- WikiText-2 test (`data/bench/wikitext2_test.txt`), first 32 chunks of 512 tokens: perplexity, KL(base ‖ arm) per
  token, top-1 agreement with `base`.
- HellaSwag (`data/bench/hellaswag_val_full.txt`), first 200 tasks: accuracy by mean log-probability per ending
  token; paired against `base` (exact binomial).

**Readings (fixed):**
- **L1 tolerance:** a repeated block is "tolerated" if its ppl ratio to `base` is ≤ 1.10 and HellaSwag is not
  lower with p < 0.05.
- **L2 where:** order of KL across `early8x2`, `mid8x2`, `late8x2` (same added depth, different place).
- **L3 dose:** `mid8x2` vs `mid8x3` (more passes, same block) and `mid8x2` vs `span16x2` (longer block).

**Prediction:** `predictions.md` row 56, written before the run.

**Not done here:** controllers or any training; generation tasks (GSM8K needs sampling with a cache; this probe uses
no cache); the 9B.
