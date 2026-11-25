# Row 62: does a blind script without an LLM repair Bench-the-Weights-style bugs? (plan fixed before any scored run)

Bench the Weights: Repair (rhinelab.ai, 2026-11-24) hides structural bugs (channels reordered, signs flipped,
tensors swapped, channels rotated; ≤ 3 % of weights, bugs that cover for each other) in 42 networks and asks LLM
agents to undo them in 25 min with 50 forward passes. The best agent (GPT-6.2 Astra) recovers 80 %; its winning move
is "comparing each layer with its neighbours". The benchmark has no non-agent baseline. This row asks whether a short
deterministic script that does exactly that recovers a bug family of the same kind. Our own model and bugs: the
answer says whether **this family** yields to a script, nothing about their ranking or their 42 problems.

**Model.** nanoGPT Shakespeare-char (`models/nanogpt_shakespeare_char`, 10.7 M, 6 layers, d 384, no biases, val loss
1.46 nats/char), CPU. Residual-side tensors (24): per layer `attn.c_attn` and `mlp.c_fc` (read the residual; columns
= residual channels) and `attn.c_proj`, `mlp.c_proj` (write it; rows = residual channels).

**Development already done (declared).** Before this plan I probed layers 0-2 only: identifying one residual channel
among 32 by its row of the channel Gram matrix (columns normalised, LN weight folded) against the mean Gram of the
same tensor kind in the other layers gives 0.85-1.00 in layers 1-2 and 0.06-1.00 in layer 0 (chance 0.03). I also
looked at in/out neuron norms in all layers (Spearman 0.76-0.87; not used). Bugs are injected **only in layers 3-5**,
which no probe looked at; problem seeds 62_000+ are new.

**Bugs (families).** `perm`: permute k = 96 residual channels of one tensor (a random derangement of 16 random
channels). `sign`: negate 96 residual channels of one tensor. A problem has 2 bugs on 2 different random residual
tensors of layers 3-5; family per problem: perm+perm, perm+sign, sign+sign (8 problems each, 24 in all).
Weights touched ≤ 2 × 96 × 1 536 = 295 k (2.75 %, under 3 %).

**Problem acceptance (their tests, as far as they apply).** Damage: the modified loss must be ≥ 0.02 nats above the
original. Cover (reported, not required): undoing either bug alone recovers < 20 %. No shortcut: zeroing the modified channels of both
tensors recovers < 50 %. Exact repair: undoing both recovers 100 % (by construction). Candidates failing a test are
redrawn from the next seed; the number redrawn is reported.

**Repair script (blind).** It sees only the modified weights and a dev split; it is not told which tensors, which
channels, which family, or whether anything changed. For each of the 24 tensors: Gram of its residual channels vs the
mean Gram of the same kind in the other 5 layers; a channel is suspect when its best match by |correlation| over all
384 channels (rows restricted to non-suspect channels) is not itself, or is itself with negative sign. On the suspect
set: exact assignment (Hungarian, signed: maximise |corr|, sign from the correlation) and apply the permutation/sign.
Only cycles of the assignment whose mean gain in |correlation| over leaving the channels in place is ≥ 0.2 are
applied. Two passes. A repair to a tensor is kept only if the dev loss does not rise by more than 0.0005 nats; forward passes
counted (budget 50), no gradients.

**Metrics.** Hidden split = val windows 33-end (dev = windows 0-31, used only by the script). Recovery =
(repaired − modified)/(original − modified) on hidden loss; solved ≥ 75 %, untouched < 5 % (their thresholds).
Second method: fraction of modified tensors put back within 10 % of the bug's displacement (their definition),
from the weights alone. Clean control: the script on the unmodified model must change nothing (or change loss
by < 0.002).

**Readings (fixed).**
- **R1 script solves:** ≥ 75 % recovery in ≥ 18 of 24 problems.
- **R2 sign is easier than perm:** mean recovery sign+sign ≥ perm+perm.
- **R3 clean control:** no tensor edited on the clean model.
- **R4 agreement:** solved problems are exactly the ones with all modified tensors restored (two methods agree).

**Changes after smoke tests on layers 0-2 (before any scored run).** (1) k 16 → 96: 16 channels cost only
+0.0002-0.002 nats, 128 channels +0.01-0.03; this residual is very redundant, and 2 × 128 would exceed 3 %. Damage gate
0.10 → 0.02. (2) Two independent bugs here are additive, so "undoing one recovers < 20 %" would reject every
candidate; the cover test is reported, not required. This makes the problems easier than theirs for any repairer
that uses the score; this script uses the score only to reject edits. (3) Gram diagonal set to 0 (the self entry
biased every channel toward identity and hid sign flips). (4) Cycle-gain filter τ = 0.2 and tolerance 0.0005 (the
clean control accepted 26 junk edits with τ off and 0.005). (5) I also looked at clean self-match reliability in all
layers: 0.86-1.00 (layers 3-5: 0.99-1.00), which makes layers 3-5 the easy case. Dev smoke (4 problems in layers 0-2):
2 restored exactly (recovery 1.04), 1 partial (layer 0 sign not found, 0.60), 1 untouched (layer 0 c_fc and layer 1
attn.c_proj, the two weakest tensors, 0.003); clean control 1 small edit (−0.001 nats).

**Not done here:** rotations, tensor swaps, hidden-side (MLP neuron) bugs, other networks, LLM agents.
Stop rule: no tuning of the script after the first scored run; a failure is reported as such.
