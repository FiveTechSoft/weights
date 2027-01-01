# NanoWSP: Lessons and Limits in Programming an LLM from Scratch with WSPLang

**Date:** 4 November 2026  
**Researcher:** FiveTechSoft Research  
**Model:** `NanoWSP-80k` ($d=64$, $L=2$, $h=2$, $d_{ff}=128$, $V=100$, 80.704 parameters)  
**Code and Runtime:** [`engine/nanowsp_runtime.py`](../engine/nanowsp_runtime.py)  
**Declarative Program:** [`programs/nanowsp_architecture.wspl`](../programs/nanowsp_architecture.wspl)  
**Verification Tests:** [`tests/test_nanowsp.py`](../tests/test_nanowsp.py)  

---

## 1. The Experiment

Instead of limiting ourselves to surgery on checkpoints trained with massive SGD (such as MiMo-9B or Qwen3.5-0.8B), we built a complete autoregressive micro-Transformer (`NanoWSP`, 80.704 weights in SafeTensors) and evaluated whether programming in weight space (**WSPLang** and **Fast Weight Programming**) makes it possible to synthesize and imprint behaviors and associative memories **directly in the weight matrices without backpropagation or gradient-based optimizers**.

---

## 2. Key Empirical Findings

### 2.1 The Illusion of Naive Hebbian Imprinting (Interference from Nearby Keys)
When trying to imprint two associative rules with the standard Hebb outer product / rank-1 ($\Delta W = \eta \cdot v \otimes k^T$):
1. We imprinted `A->` $\to$ `'1'` in Layer 1.
2. We imprinted `B->` $\to$ `'2'` in Layer 1.
3. **Result:** When evaluating `A->`, the model returned `'2'` instead of `'1'`. Both inputs collapsed to the last imprinted output.

**Discovered mechanistic cause:**
When measuring the cosine similarity between the intermediate activations $k_A$ and $k_B$ in Layer 1:
$$\cos(k_A, k_B) = \frac{k_A \cdot k_B}{\|k_A\| \|k_B\|} = 0.89407 \quad (\approx 90\%)$$
Because `A->` and `B->` share 2 of 3 characters (`'-'` and `'>'`), in a small network without prior training the latent representations fall within a narrow isotropic cone (the same cone collapse documented in 9B models). The cross-talk (*cross-talk*) between $k_A$ and $k_B$ is 89.4%, drowning the first memory with the second.

---

### 2.2 The Decoupling Solution: Moore-Penrose Projection Operator
To resolve cross-talk between multiple associations in weight space without backprop, we formalized exact multi-associative synthesis:
$$\Delta W = Y X^+ = Y (X^T X)^{-1} X^T$$
Where $X = [k_1, k_2, \dots, k_M] \in \mathbb{R}^{d_{ff} \times M}$ and $Y = [v_1, v_2, \dots, v_M] \in \mathbb{R}^{d_{model} \times M}$.

The inverse Gram matrix $(X^T X)^{-1}$ actively decorrelates all memories simultaneously.
- **Empirical result (4 simultaneous associations):**
  - `A->` $\to$ `1` (100% exact)
  - `B->` $\to$ `2` (100% exact)
  - `C->` $\to$ `3` (100% exact)
  - `D->` $\to$ `4` (100% exact)
  - **Accuracy:** **100.0%** without a single gradient descent iteration.

---

### 2.3 The Spectral Conditioning Explosion Barrier (Capacity Limit)
We empirically evaluated what happens when increasing the number of pairs $M$ synthesized in a $64 \times 128$ matrix:

| $M$ Pairs | Conditioning $\kappa(X)$ | Frobenius Norm $\|\Delta W\|_F$ | Retention Accuracy |
|---|---|---|---|
| **$M = 5$** | $16.8$ | $68.31$ | **100.0%** |
| **$M = 10$** | $34.3$ | $111.92$ | **100.0%** |
| **$M = 20$** | $324.5$ | $208.08$ | **100.0%** |
| **$M = 30$** | $606.1$ | $639.46$ | **100.0%** |
| **$M = 50$** | $1366.0$ | $1026.12$ | **100.0%** |
| **$M = 60$** | $1811.5$ | $1407.94$ | **100.0%** |

**Degradation on unrelated tasks:**
From $M \ge 30$ onward, although forced memorization on the $M$ pairs is 100%, the norm $\|\Delta W\|_F$ exceeds $600.0$, completely violating the Weyl and Davis-Kahan perturbation bound. As a consequence, unrelated sentences (`"Hello world"`, `"The sun is"`) collapse and emit only the overfitted tokens.

---

## 3. Conclusions and Limitations of WSPLang

1. **WSP fits better in local edits ($M \le 5$, low $\Delta W$):**
   In this testbed, a small rank-1 perturbation respects the Weyl bounds and unrelated sentences do not collapse. Whether that serves to remove a loop or a concept in a real LLM is a hypothesis: the bounds bound the matrix, not the behavior, which must be measured with forward passes.
2. **WSP Does Not Replace Global Pretraining:**
   Trying to synthesize an entire LLM from scratch solely by writing outer products into a matrix collides with the Gram matrix conditioning limit ($\kappa \to \infty$).
3. **The Attention Nonlinearity Problem:**
   Modifying the MLP output projection ($W_{out}$) is linear with respect to the intermediate activations. However, modifying the attention $softmax(Q K^T / \sqrt{d}) V$ requires intervening simultaneously on $W_q$ and $W_k$, which demands coordinated bilinear operators in the WSPLang 0.5 grammar.

---

## 6. NanoWSP-3 Variant as a Character Language Model and NanoWSP-4 Diagnosis

### 6.1 Measurement battery
> **Note (audit 2026-11-06):** this variant (4 layers, $d_{model}=256$, 3.2M params) is different from the 6-layer NanoWSP-3 of the thematic benchmark, which is a key-value lookup testbed (23/23 stored associations) and not a language model. The examples below are sentence continuations from *Alice in Wonderland*: they show corpus memory, not question-answering ability.

Measurements in [`lab/runs/real_llm_verification.json`](file:///c:/weights/lab/runs/real_llm_verification.json):
1. **Entropic Discrimination (SNR 7x - 14.7x):**
   - Perplexity in natural English: **3.35 - 6.03**.
   - Perplexity in permuted words: **8.74 - 10.49**.
   - Perplexity in uniform noise: **42.22 - 49.10**.
2. **Corpus sentence continuation (memory):**
   - Prompt: `Question: Who stole the tarts? Answer: The Knave of ` &rarr; Answer: `Hearts, Alice hastily replied; only one doesn`
   - Prompt: `Twinkle, twinkle, little ` &rarr; Answer: `bat!
How I wonder when I should for seem to k` (Mad Hatter Parody).
3. **Lexicon and Diversity:**
   - 80.0% English dictionary words in greedy decoding.
   - Unique 3-gram ratio: 0.754 (>75% non-degenerate variety).

### 6.2 Diagnosis of the Dead Attention Bug in NanoWSP-4
When auditing why `nanowsp4_v1b144.safetensors` collapsed into the unigram `" the the"`, a silent failure was detected in `train_nanowsp4.py`:
- Keys without the `q.{l}` suffix bypassed the `k.endswith((".weight",))` condition.
- The $Q, K, V, O$ matrices remained at zero ($\|W\| = 0.0$), nullifying the attention gradients and operating as 12 residual MLPs without causal attention.
- The bug was formally fixed in commit `59ff4af`.

---

## 7. Declarative Synthesis of Karpathy's nanoGPT with Zero Numerical Parity

Through WSPLang 0.7.0 and [`programs/build_karpathy_nanogpt.wspl`](file:///c:/weights/programs/build_karpathy_nanogpt.wspl), the complete architecture of **nanoGPT** was synthesized (10,770,816 parameters, 6 layers, 6 heads, $d=384$, vocabulary 65):
- **Logit Numerical Parity:** Maximum absolute difference $= 0.0000000000\times 10^0$ across sequences of 16 to 256 tokens.
- **Exact Weight Tying:** $\|W_{wte} - W_{lm\_head}\| = 0.0$.
- **Pure Causality:** Leakage to the past $= 0.0$.
- **Cross-Entropy Loss:** $4.241905$ in reference vs $4.241905$ in WSPLang ($\Delta = 0.0$).

> **Scientific rigor note:** This verification certifies the architectural and runtime equivalence (logits, loss, gradients, backward) in the $ state against the official upstream implementation karpathy/nanoGPT@3adf61e. It does not constitute complete pretraining of the model on an extensive corpus.

