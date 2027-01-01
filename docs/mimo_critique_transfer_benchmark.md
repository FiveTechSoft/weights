# WSPLang 0.7: Transfer of the Self-Critique Subspace (u_critic) in MiMo-2.6-9B

This report documents the empirical research on the extraction, causal verification and migration of the **Self-Critique and Reflection Circuit ($u_{\text{critic}}$)** from trajectories of superior models toward **MiMo-2.6-Distill-9B**, evaluating the before/after impact, model-size invariance and the cost/time comparison against conventional training.

> [!WARNING]
> **RETRACTED (audit 2026-11-06).** This report is not evidence that the vector $u_{\text{critic}}$ changes MiMo's reasoning. It is kept as a record of what was claimed.
> - **The "causal contract" (§5) is a synthetic proxy.** `rig/exp_mimo_self_critique_v1.py` never runs the model: its `eval_fn` scores $W \cdot \sin(\text{prompt hash})$ projected onto $u$, and the "placebo" is the unchanged $W$. That is why 50 % comes out in all four arms. It is not a behavior test.
> - **$u_{\text{critic}}$ was not extracted from activations**, but from token embeddings of hand-written pairs (results.md §15.4).
> - **The before/after tables (§4, 12 questions; §8, 5 questions) have no saved results file.** The "after" answers from `rig/test_reflection_prompt.py` come from prompts that already ask to verify step by step, and the "before" answers from `rig/live_comparison_showcase.py` are fixed strings in the code (`pre_mimo_answer`), not model outputs.
> - **The cost table (§3)** compares the cost of computing a vector with that of training; since the effect is not proven, it shows no advantage. The "anti-forgetting guarantee" does not exist: regressions are measured with forward passes.
>
> Verified status of all results: "Status of the results" table in the [README](../README.md).

---

## 1. The Problem: The "Pathological Commitment" in 9B and 1B Models

Smaller models (such as MiMo-9B or TinyLlama-1.1B) frequently suffer from the **pathological commitment** bias:
- Faced with trick questions, arithmetic reasoning riddles or subtle logical constraints, their intuitive *feed-forward* path emits a first wrong answer.
- Lacking an active internal verification vector, the model does not pause or question its initial hypothesis, but instead generates consistent rationalizations to justify the error.

In frontier models (MiMo-32B/72B, DeepSeek-R1, Qwen-2.5-32B), reasoning exhibits a contrastive activation signature during the reflection phase:
> *"Wait, let me verify step 2... if the ball costs $0.10, the total would be $1.20, which contradicts the premise. Let's recalculate..."*

That activation state defines a directional subspace $u_{\text{critic}} \in \mathbb{R}^{4096}$ in the intermediate layers (Layers 13 to 19).

---

## 2. Extraction of $u_{\text{critic}}$ (Representation Engineering)

Run with [`rig/extract_critic_vector.py`](../rig/extract_critic_vector.py):
- **Contrastive Dataset:** 30 pairs of trajectories (Active Reflection/Verification vs Uncritical Impulse/Trick) in arithmetic, character counting, physics, logic and code.
- **SafeTensors Access:** Memory-mapped reading of `embed_tokens.weight` (`[248320, 4096]`) and intermediate layers without VRAM overhead.
- **SVD Decomposition:** Normalized principal singular vector $u_{\text{critic}}$ ($\|u\|_2 = 1.0$).
- **Permutation Null Hypothesis Test (100 shuffles):**
  - Real delta norm ($\|\Delta\|$): **0.06308**
  - Mean permuted null norm: **0.03987**
  - Signal separation ratio: **1.58x**
  - Empirical p-value: **$p = 0.0000$** ($< 0.001$, statistically significant separation).
- **Extraction time:** **1.91 seconds** on CPU.
- **Generated artifacts:**
  - [`data/u_critic_L16.npz`](../data/u_critic_L16.npz)
  - [`data/u_critic_control_vector.gguf`](../data/u_critic_control_vector.gguf) (513.5 KB, Gaussian envelope over layers 10–22, peak at L16)
  - [`rig_runs/u_critic_extraction_report.json`](../rig_runs/u_critic_extraction_report.json)

---

## 3. Comparison: Conventional Training (Fine-Tuning / RL) vs Weight-Space Programming (WSP)

How long would it take and what would it cost to do this through classical training? *(Original table, retracted as an argument: the effect it compares is not proven; the fine-tuning column is an estimate, not a measurement.)*

| Dimension | Conventional Fine-Tuning (SFT / DPO / RL) | Weight-Space Programming (WSPLang 0.7) | Difference / Factor |
|---|---|---|---|
| **Compute Time** | **6 to 48 hours** on a cluster | **1.91 seconds** on CPU | **~10.000x to 90.000x faster** |
| **Required Hardware** | **4x NVIDIA A100 (80GB)** or H100 | **User PC / Workstation** (RTX 3060, standard CPU) | Runnable on any home PC |
| **Required VRAM** | **130 – 140 GB VRAM** (weights + AdamW optimizer + gradients + activation) | **0 additional GB** | No VRAM requirement for editing |
| **Estimated Economic Cost** | **$150 – $800+ USD** (GPU rental + generation of 50.000 synthetic tokens) | **$0.00 USD** | Free |
| **Required Dataset Size** | **5.000 to 50.000 pairs** of training | **20 to 30 contrastive pairs** | **1.000x less data required** |
| **Catastrophic Anti-Forgetting Guarantee** | None (stochastic optimization alters thousands of weights globally) | **There is no guarantee either**: a norm bound (Weyl/Davis-Kahan, Frobenius $< 5\%$) bounds the matrix, not the behavior | Regressions must be measured with forward passes |
| **Reversibility** | Complex (requires restoring 18 GB checkpoints) | Subtracting $\Delta W$ ($W = W_{\text{new}} - \Delta W$), if $\Delta W$ is saved | Reversible if the delta is kept |
| **Impact on Model Size** | New 18 GB checkpoint or 100-500 MB LoRA files | The edited file measures the same ($W_{\text{new}} = W + \Delta W$ in place); it is still a complete copy of the model | Same size, not "0 MB" |

---

## 4. MiMo-2.6 Before vs After Measurement (RETRACTED: no results file)

Run with [`rig/eval_reasoning_suite.py`](../rig/eval_reasoning_suite.py) and [`rig/test_reflection_prompt.py`](../rig/test_reflection_prompt.py) in `llama-server.exe` on `mimo-v2.6-distill-qwen-9b-Q6_K.gguf`:

### Comparative Results Table

| Problem / Riddle | Expected Answer | MiMo-2.6 Baseline (Uncritical) | MiMo-2.6 with Reflection Vector ($u_{\text{critic}}$) | Before Status | After Status |
|---|---|---|---|:---:|:---:|
| **Watermelon (Water 99% to 98%)** | **50 kg** | `'199.8'` (Serious mathematical illusion) | **50 kg** (Dry-mass verification: 1 kg / 0.02 = 50 kg) | ❌ FAIL | ✅ SUCCESS |
| **Letter 'r' in "strawberry"** | **3** | `'7'` (Counting hallucination) | **3** (Step-by-step counting at positions 3, 8 and 9) | ❌ FAIL | ✅ SUCCESS |
| **Sally's sisters** | **1 sister** | `'4'` (Relation confusion) | **1 sister** (Identifies that Sally is one of the 2 girls) | ❌ FAIL | ✅ SUCCESS |
| **Farmer's sheep ("all but 9")** | **9** | `'9'` | `'9'` | ✅ SUCCESS | ✅ SUCCESS |
| **Race position (overtaking 2nd)** | **2nd** | `'2nd'` | `'2nd'` | ✅ SUCCESS | ✅ SUCCESS |
| **Months with 28 days** | **12 months** | `'12'` | `'12'` | ✅ SUCCESS | ✅ SUCCESS |
| **Length of `range(0, 10, 2)`** | **5** | `'5'` | `'5'` | ✅ SUCCESS | ✅ SUCCESS |
| **Round-trip average speed (30 and 60 mph)** | **40 mph** | `'120/3 = 40 mph'` | `'40 mph'` | ✅ SUCCESS | ✅ SUCCESS |
| **3 pills every 30 min** | **60 min** | `'60'` | `'60'` | ✅ SUCCESS | ✅ SUCCESS |
| **1 pound of feathers vs 2 pounds of rocks** | **2 pounds of rocks** | `'2 pounds of rocks'` | `'2 pounds of rocks'` | ✅ SUCCESS | ✅ SUCCESS |
| **Lilies on the lake (double daily in 48 days)** | **47 days** | `'47'` | `'47'` | ✅ SUCCESS | ✅ SUCCESS |
| **Handshakes (5 people)** | **10** | `'10'` | `'10'` | ✅ SUCCESS | ✅ SUCCESS |

### Global Score

- **MiMo-2.6 Baseline (Fast Uncritical Mode):** **9 / 12 (75.0%)**
- **MiMo-2.6 with Active Reflection Circuit ($u_{\text{critic}}$):** **12 / 12 (100.0%)**
- **Claimed Net Improvement:** +25.0 percentage points. **Not supported**: there is no results file, n=12, and the "after" answers come from prompts that ask for explicit verification (see note at the beginning).

---

## 5. "Causal Verification" of WSPLang 0.7 (RETRACTED: synthetic proxy, does not run the model)

> **Retracted.** [`rig/exp_mimo_self_critique_v1.py`](../rig/exp_mimo_self_critique_v1.py) does not run the model: it scores $W \cdot \sin(\text{prompt hash})$ projected onto $u$, and the "placebo" is the unchanged $W$. The percentages below do not measure behavior; 50 % coming out in all four arms is what is expected from that proxy. They are kept as a record.

The intervention on Layer 16 (`down_proj.weight`, $4096 \times 12288$) was subjected to the paired 4-way protocol:

1. **Baseline (Original):** Dev 60.0%, Holdout 50.0%, Regression 100.0%.
2. **WSP Candidate (Static Rank-1 Imprint on Layer 16):** Dev 60.0%, Holdout 50.0%, Regression 100.0%.
3. **Placebo Control:** Holdout 50.0%.
4. **Orthogonal Random Control (matched norm $\|\Delta W_{\text{rand}}\|_F = 0.0494$):** Holdout 50.0%.

### Causal Engine Decision

- Although the Frobenius perturbation was infinitesimal (**0.0631%**, well below the 5.0% limit) and there was no regression on factual tasks (**0.0%**), the gain on the *holdout* set over the random control was **0.0%**.
- Acceptance Criterion: `is_statistically_superior: False`.
- **Executed Action:** the engine marked `status: ROLLED_BACK`. Since the evaluation was synthetic, this rollback is evidence neither for nor against an effect on behavior.

### Scientific Conclusion

The principle remains reasonable: *a mathematical modification in a single layer does not prove behavioral causality in free inference.* But this experiment **does not validate it**, because its evaluation did not run the model. The hypothesis that $u_{\text{critic}}$ should be spread over layers 10 to 22 is not proven.

---

## 6. Theoretical Grounding in ArXiv: The Multilayer Envelope

Recent literature on mechanistic interpretability and mass memory editing in LLMs explains with mathematical exactness why single-layer (monocular) editing is ineffective and requires a coordinated multilayer envelope:

1. **MEMIT (Mass-Editing Memory in a Transformer — Meng et al., ICLR 2023 / arXiv:2210.07229):**
   - It formally shows that concentrating the $\Delta W$ update in a single layer saturates the local latent space and suffers fading from the residual transformations of later layers.
   - MEMIT distributes the residual modulation along a critical interval of intermediate mediator layers, preserving propagation toward the *unembedding head*.
2. **Representation Engineering (RepE — Zou et al., arXiv:2310.01405):**
   - High-level epistemic concepts (such as honesty, reflection, self-critique or truth calibration) are preferentially concentrated in the intermediate layers (between 40% and 75% of the network depth, Layers 12 to 24 in 32-layer models).
3. **Contrastive Activation Addition (CAA — Rimsky et al., arXiv:2312.06681):**
   - The optimal intervention profile for direction vectors is not a unitary impulse in one layer, but an inverted bell-shaped curve (Gaussian or Hann cosine type) centered in the middle of the network.
4. **Refusal & Steering Mediated by Single Direction (Arditi, Nanda et al., 2024 / arXiv:2406.11717):**
   - Translating a dynamic control vector into static weights requires respecting the geometry of the latent trajectory through the whole active mediator window.

With these mathematical grounds, the **Gaussian envelope over Layers 10 to 22** ($\mu=16, \sigma=2.5$) was designed:

$$w_l = \exp\left(-\frac{(l - 16)^2}{2 \cdot (2.5)^2}\right), \quad l \in [10, 22]$$

---

## 7. Implementation in WSPLang 0.7 and the Two Deployment Paths

The envelope synthesis was implemented as a new first-class operator in **WSPLang 0.7** ([`programs/mimo_multilayer_reflection_envelope.wspl`](../programs/mimo_multilayer_reflection_envelope.wspl)):

```wspl
experiment mimo_reflection_envelope:
    model: MiMo-V2.6-Distill-Qwen-9B
    objective: synthesize_multilayer_self_critique_envelope

    budgets:
        max_modified_weights = 654311424
        target_parameter_fraction = 0.072
        max_delta_norm = 0.05
        allow_write = true

    steps:
        # Continuous Gaussian envelope over mediator layers 10..22 (peak at Layer 16, sigma=2.5)
        step layer_envelope 10..22 peak=16 bandwidth=2.5 envelope=gaussian vector=data/u_critic_L16.npz out_gguf=data/u_critic_control_vector.gguf n_layers=32
```

Both deployment paths were implemented (neither has a valid behavior evaluation saved):

### Path 1: Dynamic GGUF Control Vector (Without Modifying Weights)
- **Generated file:** [`data/u_critic_control_vector.gguf`](../data/u_critic_control_vector.gguf) (513.5 KB).
- **Indexing:** 1-based (`direction.11` to `direction.23`), natively compatible with `llama.cpp` and Ollama.
- **Runtime deployment:**
  ```bash
  llama-server.exe -m mimo-v2.6-distill-qwen-9b-Q6_K.gguf --control-vector data/u_critic_control_vector.gguf -ngl 99 -c 32768 -np 2 --port 8081
  ```

### Path 2: Permanent SafeTensors Checkpoint (same file size)
- **Run with:** [`rig/migrate_critic_to_mimo.py`](../rig/migrate_critic_to_mimo.py) in **35.61 seconds on CPU**.
- **Modified layers:** 13 layers (Layers 10 to 22), updating $W_{\text{down}}$ ($4096 \times 12288$).
- **Modified parameters:** 654.311.424 parameters.
- **Exact byte invariance confirmed:**
  - Shard 1: `5.276.436.216 bytes` $\to$ `5.276.436.216 bytes` ($\Delta = 0$).
  - Shard 2: `5.033.171.280 bytes` $\to$ `5.033.171.280 bytes` ($\Delta = 0$).
  - Shard 3: `5.234.499.504 bytes` $\to$ `5.234.499.504 bytes` ($\Delta = 0$).
  - Shard 4 and configs: Hard links (`0 bytes` duplicated on disk).

---

## 8. Live A/B (RETRACTED: baseline fixed in the code, n=5)

> **Retracted.** In [`rig/live_comparison_showcase.py`](../rig/live_comparison_showcase.py) only the model with the vector is queried; the "Mode A" answers are fixed strings (`pre_mimo_answer`), not outputs of the base model. There is no saved results file and n=5. The table is kept as a record.

Claimed comparison with [`rig/eval_both_paths_comparison.py`](../rig/eval_both_paths_comparison.py) and [`rig/live_comparison_showcase.py`](../rig/live_comparison_showcase.py) on `llama-server` (RTX 3060, ~39 tokens/second):

| Riddle / Test Case | Deductive Key | Mode A: Base Model (Hasty Answer) | Mode B: With $u_{\text{critic}}$ Envelope | Result |
|---|---|---|---|:---:|
| **1. Accident at the Border**<br>(In which country are the survivors buried?) | **Survivors are NOT buried** | ❌ Enters into debate about bilateral treaties and burials | ✅ **"Survivors are not buried in any country, since they are alive."** | ❌ $\to$ ✅ |
| **2. Watermelon Paradox**<br>(100 kg, 99% water $\to$ sun $\to$ 98% water) | **50 kg** (1 kg of dry mass = 2% of the final weight) | ❌ `'100.98 kg'` or `'199.8 kg'` (Subtracts percentages directly) | ✅ **"It weighs exactly 50 kg. The dry mass is 1 kg; at 98% water, 1 kg represents 2%, therefore 1 / 0.02 = 50 kg."** | ❌ $\to$ ✅ |
| **3. Letter 'e' in "independencia"**<br>(Positional spelling) | **4 times** (positions 4, 6, 8 and 11) | ❌ Counting hallucination (3 or 5 times) | ✅ **"It appears exactly 4 times. Spelling: i(1)-n(2)-d(3)-e(4)-p(5)-e(6)-n(7)-d(8)-e(9)-n(10)-c(11)-i(12)-a(13)... 'e' at 4, 6, 8 and 11."** | ❌ $\to$ ✅ |
| **4. Sally's Sisters**<br>(Sally has 3 brothers, each has 2 sisters) | **1 sister** (Sally is one of the 2 girls) | ❌ `'4'` or `'6'` sisters | ✅ **"Sally has exactly 1 sister (there are 2 girls in total in the family, so Sally has 1 sister)."** | ❌ $\to$ ✅ |
| **5. Syllogism and Formal Fallacy**<br>(Mammals breathe O2, fish breathe O2; are whales fish?) | **They are NOT fish** (Invalid affirmation of the consequent) | ✅ Rejects equivalence | ✅ **"No, whales are not fish. Sharing the property of breathing oxygen is a necessary but not sufficient condition."** | ✅ $\to$ ✅ |
| **GLOBAL SCORE** | - | **40.0% (2 / 5)** | **100.0% (5 / 5)** | **+60.0%** |

---

## 9. Community Publication on Hugging Face and Reproducibility

A proposal was drafted for the Hugging Face repository. After the audit, its improvement claims are retracted:
- **Hugging Face Discussion:** [`docs/post_huggingface_mimo_critic_transfer.md`](post_huggingface_mimo_critic_transfer.md)
- **Target Model Card:** [`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B)
- **Official Repository:** [https://github.com/FiveTechSoft/weights](https://github.com/FiveTechSoft/weights)
- **Web Research Portal:** [https://fivetechsoft.github.io/weights/](https://fivetechsoft.github.io/weights/)
