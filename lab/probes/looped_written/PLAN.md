# Row 61: does training wash out a hand-written looped transformer's length generalization? (plan fixed before any run)

Looped Weight-Space Programming (Elsayed, Heakl et al., MBZUAI, blog 2026-11-23) writes the weights of one transformer
block that runs in a loop, one algorithm step per pass, and gets exact answers far beyond the sizes it was checked on;
gradient descent on the same architecture from random weights found nothing. Their open question ("what's next"):
if training **starts** from the written weights, does it keep the size generalization or wash it out? This row asks
that on a task small enough for CPU, with our own written block (no download of theirs).

**Task (1D reachability, "flood").** A strip of L cells, each open or wall, exactly one open source cell, framed by a
boundary token at each end. Target per cell: 1 if it is reachable from the source through open cells, else 0. The
looped model runs T = L + 2 passes (enough: the wave moves one cell per pass). Score: exact-sequence accuracy (every
cell right). Wall probability 0.25, source uniform over open cells.

**Architecture (identical for every arm).** Residual width d = 8, no normalisation. Embedding: 4 token types
(boundary, wall, open, source) → d. One block, looped T times: 2 attention heads (Q, K, V: d → 2 each, output 4 → d)
with a learned relative-position bias per head over offsets −4..+4 (farther offsets share one bucket), then an MLP
d → 8 → d (ReLU), both residual. Readout d → 1 logit per cell, BCE.

**Written weights (W).** Dims: open, reached, readL, readR, rest spare. Head 1 attends to offset −1 (bias +20, Q = K
= 0), head 2 to +1; values copy `reached` into readL / readR. MLP: s = reached + readL + readR + 2·open − 2,
new = relu(2s − 0.5) − relu(2s − 1.5) (a snap to 0/1), writes new − reached into `reached` and −readL, −readR to
clear the scratch. Readout 10·(reached − 0.5). Checked only on training lengths (L 4-16) while writing.

**Arms** (3 seeds each unless noted; AdamW, 3 000 steps, batch 64, L uniform 4-16, weight decay 0):
| arm | init | lr |
|---|---|---|
| `W` | written | no training (1 run) |
| `R` | random (PyTorch default, embedding/readout std 0.5) | 3e-3 |
| `WT_lo` | written | 1e-4 |
| `WT_hi` | written | 3e-3 |
| `WN_hi` | written + Gaussian noise, std 0.1 per weight | 3e-3 |

**Evaluation** (fixed seeds, never used for training or for writing W): ID L 4-16 (n 1 000), OOD L 64 (n 500),
OOD L 256 (n 200), each with T = L + 2; overthinking: L 64 with T = 4·(L + 2) (n 500). Exact-sequence accuracy and
weight distance ‖θ − θ_W‖ / ‖θ_W‖.

**Readings (fixed):**
- **G1 written block is exact:** `W` = 100 % on all four sets.
- **G2 washout:** for `WT_hi`, OOD-256 accuracy < 90 % in at least 2 of 3 seeds while ID ≥ 99 %.
- **G3 small lr keeps it:** `WT_lo` OOD-256 ≥ 99 % in 3 of 3 seeds.
- **G4 random init does not find it:** `R` OOD-256 < 50 % in at least 2 of 3 seeds.
- **G5 repair:** `WN_hi` reaches OOD-256 ≥ 99 % in at least 2 of 3 seeds (training pulls a perturbed solution back).

**Prediction:** `predictions.md` row 61, written before any run. CPU only (GPU stays with Inkling).

**Not done here:** 2D mazes, their released weights, curricula, longer training, other tasks.
