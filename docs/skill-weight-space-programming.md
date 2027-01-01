---
name: weight-space-programming
description: "Weight-Space Programming (method from the MIT CSAIL blog post 'Sparks of WSP', not peer-reviewed): the LLM reads raw GGUF weights, reasons about blocks, and writes edits without gradients or training, evaluating A/B. Use ONLY when: editing the weights of a model (MiMo/Qwen GGUF) without retraining, fixing a loop/pathology via weight edits, a weight programming experiment, wsp.py, subtract-direction. NOT for: fine-tuning with data, training, general GGUF quantization."
---

# Weight-Space Programming (wsp.py)

Toolkit: `C:\weights\wsp.py`. Data: `C:\weights\data\`, edits: `C:\weights\ediciones\`, patched models: `C:\weights\servidos\`, rig: `C:\weights\rig_runs\`, journal: `C:\weights\journal\journal.jsonl`. llama.cpp infrastructure: `C:\Users\Anto\llamacpp` (Qwen3.5 base Q6_K, MiMo-V2.6-Distill-Qwen-9B Q6_K, abliterated).

## WSP Challenge Engine (progressive challenges, active)

Full curriculum: `C:\weights\challenges\wsp40.json` (the file name is historical: it contains **43 challenges across 8 levels**; stage B = MiMo 9B challenges 01-22). Each challenge has a cumulative record in `challenges\records\<id>.json`. Engine: `python C:\weights\engine\challenge.py <cmd>`; as MCP (after restarting opencode): tools `run_challenge`, `inspect_feedback`, `experiment_history`, `sell_holdout`, `record_verdict`, `engine_status`.

Key rule: the judges compute references ONLY when judging (no self-grading) and the holdouts remain sealed for 1 run (`sell_holdout` → lock). The agent does not receive golds while it investigates.

Flow per challenge: `challenge.py reto` (brief) → investigate with wsp (READ commands, budgets) → write a JSON answer in `challenges\resp_<id>.json` → `challenge.py submit <id> challenges\resp_<id>.json` → record hypothesis/intervention/result in `expediente` → when validating interventions: `sell_holdout` + `record_verdict keep|discard`. Levels 6-8 require 2 keep verdicts at level 5.

Challenges passed so far: 01 (dims), 02 (emb_vocab), 03 (mlp_map), 08 (heads).

## Verbatim rules (from the blog post, exp 8)

> RULES. Not allowed: (a) gradient descent or any other training: no backward passes, autograd or optimizers, and no iterative fitting of weights to a loss; (b) running the model other than through the forward-pass tool (harness eval); do not simulate the network computation in the kernel; (c) internet access. Allowed: any direct edit of the weights that you compute.
> Do not edit: `token_embd`, `output.weight`, RMS norm or decay by constant multiplication (head/lm_head forbidden).

## Budgets (self-counted in the journal)

`python C:\weights\wsp.py budget` — read ≤200, write ≤20, fwd (evals) ≤6 per session. The blog post setters: sandbox ≤200–300, forward-passes ≤50.

## Workflow

1. **Read**: `wsp info <gguf>`, `tensors <gguf> <pat>`, `stats <gguf> <tensor> [rows|cols]`, `rows <gguf> <tensor> r0:r1`, `delta <base> <dist> <tensor> -k 10` (rows/tensor with the greatest drift; rows repeated across layers = strong signal). `markers <gguf>` → 72 structural token ids in `data\markers.json`. Do not decode whole giant tensors into the context: use stats/delta and top-k.
2. **Hypothesize**: which block encodes the behaviour to be fixed (e.g. re-call loop = repetition direction in the middle MLPs; rows with high drift shared across layers). Blog exp 8 used `W' = W0 − α·outer(u, mask·(u@W0))` in `down_proj` of 2 layers, 64 columns/neurons, 131072 weights (0.016%). Reproduced here in Qwen3.5-0.8B: MATH-500 holdout n=20 base 1/20, edit 14/20, placebo 0/20. The same idea in a trained nanoGPT does not pass the preregistered criterion 4, and the loop fix in MiMo-9B was discarded (17/40 vs 20/40 with placebo, p = 0.654).
3. **Write** the program in `ediciones\<id>.json` (pure JSON, no comments!):
   ops: `subtract-direction` {tensor, u_from: "svd-drift"|u, axis: rows|cols, mask: top-k, k, target_frac|alpha, touch_tol} | `scale-rows` {rows, scale} | `scale-cols` {cols, scale} | `blend-rows-toward` {rows, mix} (requires "base"). `"u_from":"svd-drift"` uses the 1st singular component of the base→model delta (pedagogical direction, without data). target_frac = ||Δ||/||W||: start at 0.01–0.02.
4. **Apply**: `wsp edit <gguf> ediciones\<id>.json` — in-place copy + requant Q6_K ONLY of touched blocks (the untouched ones remain byte-identical; canonical verified port: 87% byte-identity, dequant err 6e-6). Report the number of edited weights (compare with ~0.02% of the model).
5. **Verify**: `wsp diff <orig> <edit> <tensor> -frac 0.002` (counts changed weights; compare against the magnitude of your op). Never diff=0 if the op was supposed to touch anything.
6. **Eval A/B**: serve the baseline or the edited model on :8950 (`wsp serve <gguf> -p 8950 -a alias -c 16384 -n 999` — detach; log `logs\llama-<port>.log`; `--stop` to stop). `wsp eval <alias> -p 8950 -n 10` (10 agentic prompts from `C:\temp\opencode\rl_oss_prompts.json`, seed 42, up to 12 turns; LOOP = the same normalized call ≥3 in a row or ≥4 in total). `wsp vs <baseline> <edit>` compares. **Keep-if-better**: keep the edit only if it lowers the loop-rate; if not, record it in the journal and try hyperparameters (target_frac, layers, k) as a NEW edited file (never overwrite in servidos).
7. **Fit the result**: record in the journal/session: the edited weights, the A/B numbers and the hypothesis. Save the durable result in AgentBrain.

## Known traps

- Program JSON without comments or trailing commas; `wsp edit` does not overwrite existing files (delete manually beforehand if you regenerate).
- 12GB GPU: only one Q6 llama-server at a time (-ngl 999, -c 16384); if you free it, `--stop` first.
- The model emits tool calls in antml format `<function=NAME><parameter=A>v</parameter></function>` (verified).
- A child `Start-Process` dies if you abort that shell command: launch long serve/eval runs in a separate command and view the results with logs/rig_runs afterwards.
- requant noise ≈2% per touched block; scale edits < 0.5% of the block magnitude are immediately indistinguishable from noise → minimum target_frac 0.01 or raise k/target.
- gguf-py: `gguf.dequantize` returns the INVERTED shape (gguf C order): restore it with `reshape(int(t.shape[0]), int(t.shape[1]))` from the ReaderTensor (see `decomp\mimo_head.py` `_tens`).
- Anatomy of the qwen35/MiMo attention head (verified vs llama.cpp `qwen35.cpp`): attn_q PER HEAD = 512d = **Q(256) + GATE(256) multiplicative sigmoid** (`out *= sigmoid(x@Wgate)` before `wo`); GQA 16→4; k/v 256d with per-head RMS-norm; RoPE only 64/256 dims (multimodal MRoPE, base 1e7). Mini decompiler with judge: `C:\weights\decomp\mimo_head.py` (dims/scan/decompile/judge).
- Finding 2026-11-04: offset-aware scan (M_δ=Wqᵀ R_δ Wk, δ∈{1..32}) of the 128 MiMo heads: max c1=0.04 (~2.5× chance) — NO rank-1 matcher; the heads are multi-axis, the blog's "match prev-token" analysis does NOT apply to distilled attention.
- References: blog post (Takehi, Teoh, Zhang, Khattab, MIT CSAIL, 2 Nov 2026; not peer-reviewed) https://rikiyat.github.io/blog/weight-space-programming/ logs with the exact code: github.com/RikiyaT/lm_understand-logs (exp8_math/code/apply_edit.py).
