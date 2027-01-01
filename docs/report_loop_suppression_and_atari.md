# Scientific Report: Reasoning Loop Suppression and Atari Policy Decompilation

**Authors:** FiveTechSoft Research Team  
**Date:** November 2026  
**License:** MIT License  
**Models Evaluated:** `Qwen3.5-0.8B` (BF16 and Q6_K), `MiMo-V2.6-Distill-Qwen-9B` (Q6_K GGUF)

---

## 1. Qwen3.5-0.8B and Astra's edit (Exp 8): what the data show

> **Audit correction (2026-11-06).** An earlier version of this section claimed that, in GSM8K #2, the edited model "finishes in fewer than 100 tokens (`is_cut: false`)" and that the edit "excised the loop". It is **false**: in `exp8_control/results_eval_n5.json` the 10 answers (base and edited) are cut off at the 512-token limit (`is_cut: true`, `cut_share = 1.0`). The conclusion of "90 % of the failures" also had no measurement behind it. The section has been rewritten with the saved data.

### 1.1. What was spread and what can be claimed
On social media it was spread that *"editing 0.016% of the weights injected advanced mathematics capabilities into Qwen3.5-0.8B, raising its score from 7.9% to 48.1% on MATH-500"*.

The hypothesis of **Jacob Lauritzen (@jacsebl)** is that the edit does not teach new mathematics, but rather reduces a recursive doubt pattern that prevents closing the answer. Our data are **compatible** with that hypothesis, but **do not demonstrate it**: we did not measure a mechanism.

### 1.2. The reproduced edit
The edited tensors are bit-identical to Astra's (SHA-256 against `exp8_control/p50c_edit/manifest.json`); 130.188 entries differ (0,016 %).

### 1.3. GSM8K smoke test (n=5): does not show the breaking of the loop
Harness: `exp8_control/base` versus `exp8_control/edited`, `max_new_tokens=512`, results in `exp8_control/results_eval_n5.json`.

* Base: 0/5. Edited: 1/5.
* **The 10 answers are cut off at the 512-token limit** (`is_cut: true`, `cut_share = 1.0` in both models).
* **Problem #2** (*"A robe takes 2 bolts of blue fiber and half that much white fiber..."*, gold = 3):
  * Base: cut off without prediction (empty `pred`), FAIL. Its generation tail keeps doubting between interpretations of "half that much".
  * Edited: `pred = 3`, correct, **but also cut off at 512 tokens** (`is_cut: true`). Its generation tail reaches "Total = 3" and continues with "*Self-Correction/Alternative Interpretation:*". It did not finish earlier; the extractor took the number from the cut-off text.

With n=5 and everything cut off, this smoke test does not allow saying that the edit breaks the loop.

### 1.4. The real evidence: MATH-500 holdout
MATH-500 holdout, Q6_K, n=20, seed 1337, temperature 0.3, `max_tokens 2048` (`rig_runs/holdout-08b-{base,edit,placebo}-20.json`):

| Variant | Correct answers |
| :--- | :--- |
| Base | 1/20 |
| Edit (Astra) | **14/20** |
| Placebo | 0/20 |

Fisher: p ≈ 3,9e-5 edit vs base; p ≈ 3,3e-6 edit vs placebo. It is a real effect in this model and this harness, with n=20.

### 1.5. Limits
* Replicating the same idea in a trained nanoGPT (results.md §36) **does not pass the preregistered criterion 4**: one of 3 random edits of the same norm gave the same result.
* The "loop fix" in MiMo-9B was **discarded**: blind holdout n=40, loops 17/40 with the edit versus 20/40 with placebo, p = 0,654; GSM8K n=50, accuracy 45 → 46.

## 2. Decompilation and Interpretation of Atari Game Weights (Simon Willison & MIT Exp 1)

### 2.1. Anatomy of the Prompts
We downloaded the original prompts used in the study:
* [`data/exp1_pong_prompt.txt`](../data/exp1_pong_prompt.txt) (115.269 characters).
* [`data/exp1_breakout_prompt.txt`](../data/exp1_breakout_prompt.txt) (115.478 characters).

Both files contain a complete MLP neural network with **17.253 parameters** trained with PPO on a 10x10 grid with 5 channels:
* Layer 1 ($W_1$): $500 \times 32$
* Layer 2 ($W_2$): $32 \times 32$
* Layer 3 ($W_3$): $32 \times 5$ (Actions: `0: noop`, `1: up`, `2: down`, `3: left`, `4: right`)

### 2.2. Why the Prompt Occupies 104.794 Tokens
Due to BPE tokenization, each decimal number such as `0.054 -0.026` is fragmented into 5–7 tokens. The 17.253 numbers add up to **104.794 tokens**.
* **Simon Willison:** Used Qwen 27B on a Mac with 64GB of RAM with a 128k window, taking between **45 and 64 minutes** per game to evaluate the prompt on CPU/Metal.
* **On standard local hardware (12GB GPU):** A 104k context on a normal server with a 32k window (`-c 32768`) throws `HTTP 400 Context Exceeded`.

### 2.3. The Mathematical Verification of the Weight Signature
Using WSP and [`rig/verify_atari_interpretability.py`](../rig/verify_atari_interpretability.py), we calculated the variance distribution and maximum weight of the output layer ($W_3$) for both games:

| Game | Vertical Actions Variance (Up / Down) | Horizontal Actions Variance (Left / Right) | Maximum Absolute Weight | Mechanistic Signature |
| :--- | :--- | :--- | :--- | :--- |
| **Pong** | **$\text{std} = 0.896$ / $0.956$** (Power: 1.852) | $\text{std} = 0.602$ / $0.601$ (Power: 1.203) | Up: 1.95, Down: 1.90 | **Vertical Axis Dominates (1.54x)**: the paddle only moves up/down. |
| **Breakout** | $\text{std} = 1.128$ / $1.138$ (Power: 2.266) | **$\text{std} = 1.930$ / $1.546$** (Power: 3.476) | Left: 5.34, Right: 3.06 | **Horizontal Axis Dominates (1.53x)**: the paddle at the bottom only moves left/right. |

### 2.4. One query to MiMo-9B (anecdote, n=1)
**A single query** was made to MiMo-9B (port 8081). It did not receive the raw weights, but rather the **hand-calculated $W_3$ statistics** from the previous table. It answered "Pong" with a 90 % confidence **self-declared by the model itself**, not measured. It is an anecdote: one query, one game and the clue already summarized in the prompt.

```text
Observations: Vertical action weights (up: max |w| = 1.95, down: max |w| = 1.898; std 0.896/0.956)
are both significantly larger than horizontal (left: 1.283, right: 1.282; std 0.602/0.601),
and the summed vertical activity (1.8522) exceeds horizontal activity (1.203).

Reasoning: The dominant axis of motion is vertical (up/down), which matches a paddle that moves
only along the vertical axis to intercept a ball — the defining control of Pong.
Breakout and Space Invaders both require horizontal movement.

Game: Pong
Confidence: 90%
```

---

## 3. Summary of Conclusions for the Community

1. **Qwen3.5-0.8B:** Astra's edit, reproduced bit by bit, improves MATH-500 holdout from 1/20 to 14/20 (placebo 0/20). The GSM8K n=5 smoke test does not show a breaking of the loop (all answers cut off). The same idea in a trained nanoGPT does not pass the preregistered criterion.
2. **MiMo-9B:** the loop fix was discarded (17/40 vs 20/40 with placebo, p = 0,654). MiMo-9B does have loops (35/60 in the base, results.md).
3. **Atari:** the $W_3$ statistics separate the axes (1,54× Pong, 1,53× Breakout). The identification of the game by MiMo is an anecdote from one query with already-calculated statistics.

