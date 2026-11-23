# Row 58: LittleBit on our nanoGPT (Shakespeare, char-level) — plan fixed before any loss is measured

LittleBit (Samsung Research, arXiv 2506.13771, NeurIPS 2025) writes every linear weight as two binary latent factor
paths, `diag(h) sign(U) diag(l) sign(V)^T diag(g)` (primary + residual), initialised by Dual-SVID and then trained
with distillation (QAT). It reports Llama2-7B at 0.1-1.0 bits per weight, all after QAT, with a "cliff" between 0.3
and 0.1. WSP-Lang gets it as `step binary_factor` (`engine/littlebit.py`, training-free part); QAT lives in this probe
(`LittleBitLinear` in the same module). Question: on a model we trained ourselves and can retrain in minutes, what does
the training-free factorisation keep, what does QAT recover, and where is the cliff?

Retracted before this plan: applying it to the conclude edit of the 9B. That edit is rank 1 per layer
(`dW = v u^T`), which the LittleBit form at r = 1 reproduces exactly with scales as large as the edit itself.

**Model:** `models/nanogpt_shakespeare_char` (6 layers, 384 wide, 6 heads, block 256, 10.7 M parameters; best val
loss 1.459 at iter 1750 of its own training). 24 linear matrices factorised: `c_attn` (1152 × 384), `attn.c_proj`
(384 × 384), `c_fc` (1536 × 384), `mlp.c_proj` (384 × 1536); embeddings (tied `wte` / `lm_head`), `wpe`, LayerNorms
and biases kept in fp32 (paper: embeddings and lm_head kept in FP16). CPU only.

**Bit targets:** 1.0, 0.55, 0.3, 0.2 bits per weight over the factorised matrices (rank per matrix from the paper's
Eq. 17, floored). 0.1 is impossible at this size: the 16-bit scales of a 1152 × 384 matrix alone cost 0.11 bpw
(`rank_for_bpw` returns None). Already seen in the op's smoke run (reconstruction only, no loss): 0.545 bpw keeps
42 % of the weight energy.

**Arms per bit target:**
| arm | what |
|---|---|
| `svd` | float truncated SVD at the same total rank (2 r): the cost of the rank alone, no binarisation (not at the same bits) |
| `lb_init` | LittleBit Dual-SVID + residual, no training (what `step binary_factor` writes) |
| `lb_qat` | `lb_init` trained by distillation from the original model |
Plus one anchor: `sign1`, every factorised matrix as `sign(W)` times its per-row mean |W| (≈ 1.04 bpw, no training).

**QAT (fixed):** teacher = the original model, frozen. Loss = KL(teacher ‖ student) on next-char distributions
+ 10 × MSE of the residual stream after every block (paper Eq. 11, λ = 10). SmoothSign k = 100. Adam (0.9, 0.999),
lr 5e-4, cosine decay with 2 % warm-up, 1 500 steps, batch 32 × 256 from the train split (first 90 % of `input.txt`),
seed 0, the same batches for every target. All latent factors, scales and biases of the factorised layers trainable;
everything else frozen. Resumable.

**Measures:** val loss (cross-entropy, nats per char) on the val split (last 10 %) in non-overlapping 256-char windows,
all of them; top-1 agreement with the original model on the same positions; 300 sampled characters (seed 0, T 0.8,
top-k 200) from the same prompt per arm, shown not scored.

**Readings (fixed):**
- **B1 init collapses:** `lb_init` val loss ≥ 2.5 (the char unigram level is ≈ 3.3) at every target ≤ 0.55.
- **B2 QAT recovers:** `lb_qat` at 1.0 within 0.15 nats of the original (1.46); at 0.55 within 0.30.
- **B3 cliff:** the QAT loss step from 0.3 to 0.2 is larger than from 0.55 to 0.3.
- **B4 binarisation cost:** `lb_init` vs `svd` at each target (how much of the init loss is signs, not rank).
- **B5 one bit, no structure:** `lb_qat` at 1.0 vs `sign1` (similar bits).

**Prediction:** `predictions.md` row 58, written before any loss is measured.

**Not done here:** QAT longer than 1 500 steps or other lr; the Llama-size regime (the paper's numbers); speed (no
bit kernels: the reconstruction is run as a float matrix); edits; the 0.8B or the 9B.
