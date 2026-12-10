# Pre-Core State Bridge & Zero-Gradient Recurrent Depth (`step state_bridge`)

This document summarizes the verified implementation and falsifiable experiments for **pre-core state patching** and **closed-form geometric state bridging** in WSP-Lang (`engine/state_bridge.py`).

## 1. Motivation & Scope

Two independent empirical patterns in weight-space / representation-space research motivate this module:

1. **Pre-core state injection & bandwidth (`K` placeholder tokens):** Injecting aligned states *before* a model's main computational core recovers nearly all of the oracle text logit margin, whereas injecting *after* the core collapses to ~0%. Multi-token slots (`K=4`) outperform single-token bottlenecks (`K=1`) in mid-depth layers.
2. **Recurrent depth without retraining base weights:** Repeating a central block of decoder layers `[a..b]` twice per forward pass breaks naive models because the distribution at layer `b` (`h_b`) differs from the input distribution expected at layer `a` (`h_{a-1}`). A **closed-form Ridge bridge `T_{b -> a-1}`** with residual mixing `(1 - alpha) * h_{a-1} + alpha * T(h_b)` stabilizes the loop with **zero backpropagation**.

> **Scientific honesty note:** `step state_bridge` is a `READ_ONLY_OPS` operator (`weights_modified = False`, `behavior_claim = None`). Geometric reconstruction (`R^2`, held-out cosine) is never treated as proof of behavioral gain; every behavioral claim requires paired evaluation against a matched-Frobenius-norm placebo (`T_placebo`) and the unmodified `base` model.

## 2. WSP-Lang Usage

```wspl
experiment fit_state_bridge:
    budgets:
        forbid_stubs = true
    steps:
        step state_bridge spec=bridge_spec.json out=lab/runs/state_bridge_out method=ridge reg_lambda=0.1 holdout=0.2 seed=42
```

- `mode="anchors"` in `spec`: fits `T: R^{d_in} -> R^{d_out}` via `engine.wsplang.compute_geometric_bridge` (`ridge` or `procrustes`), evaluates held-out cosine and `R^2` against a same-Frobenius-norm random placebo `T_placebo`, and writes `state_bridge.pt` + `state_bridge_report.json`.
- `mode="depth_sweep"` in `spec`: sweeps `layers × k_values` against per-token matched-L2-norm random placebos and selects the optimal pre-core `best_layer`.

## 3. Verified Results on Hybrid `Qwen3.5-0.8B`

### A. Pre-Core Depth × `K` State Patching (`results_qwen35_08b_v2.json`)
2-shot single-token binary task (`animal` vs `object`, oracle accuracy `100%`, oracle mean logit margin `+2.844`), patching hidden states with **no description text in the prompt**:

| Layer (`L`) | `K=1` recovery (placebo) | `K=1` acc | `K=4` recovery (placebo) | `K=4` acc (placebo) |
| :--- | :---: | :---: | :---: | :---: |
| **`L2`** *(pre 1st `full_attention` `L3`)* | `+1.025` (`-0.016`) | `1.00` | **`+1.026`** (`-0.064`) | **`1.00`** (`0.42`) |
| **`L6`** *(pre 2nd `full_attention` `L7`)* | `+0.284` (`-0.071`) | `0.92` | **`+0.785`** (`-0.025`) | **`1.00`** (`0.50`) |
| `L10` *(pre 3rd `full_attention` `L11`)* | `+0.243` (`-0.026`) | `0.50` | `+0.287` (`-0.039`) | `0.75` (`0.50`) |
| `L14` *(pre 4th `full_attention` `L15`)* | `+0.128` (`-0.002`) | `0.50` | `+0.162` (`+0.040`) | `0.50` (`0.50`) |
| `L18` *(pre 5th `full_attention` `L19`)* | `+0.074` (`+0.003`) | `0.50` | `+0.107` (`+0.049`) | `0.50` (`0.50`) |
| **`L22`** *(post-core, pre `L23`)* | `+0.002` (`+0.000`) | `0.50` | **`+0.005`** (`+0.000`) | **`0.50`** (`0.50`) |

- Reproduces both laws cleanly: **pre-core (`L2`/`L6`) recovers `78.5%–102.6%`** while **post-core (`L22`) collapses to `0.5%`**, and at mid-depth `L6`, **`K=4` recovers nearly 3× the margin of `K=1`** (`+2.233` vs `+0.807`).

### B. Zero-Gradient Recurrent-Depth Loop Bridge `T_{15 -> 7}` (`results_qwen35_loop_bridge_n100.json`)
Looping the central 8-layer block `L8..L15` twice (`×2`) with a closed-form Ridge bridge fitted on `2,665` WikiText-2 tokens (`R^2 = 0.7139`, held-out cosine `0.8495` vs `-0.0059` placebo), evaluated on strictly disjoint WikiText-2 PPL and `N=100` deterministic reasoning probes:

| Arm (`L8..L15 × 2`) | WikiText-2 PPL (↓) | Reasoning `N=100` (↑) | Transitive `N=50` | Arithmetic `N=50` | Mean Margin (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` (1 pass) | `31.210` | `0.89` (`89/100`) | `0.78` (`39/50`) | `1.00` | `+1.432` |
| `loop_raw_a1.0` | `35.694` | `0.82` (`82/100`) | `0.64` (`32/50`) | `1.00` | `+1.194` |
| **`loop_ridge_a0.25`** | **`31.060`** | **`0.91` (`91/100`)** | **`0.82` (`41/50`)** | **`1.00`** | **`+1.459`** |
| `loop_placebo_a0.25` | `33.482` | `0.88` (`88/100`) | `0.76` (`38/50`) | `1.00` | `+1.164` |

- **vs matched-norm placebo (`loop_placebo_a0.25`):** `Δmargin = +0.2950 ± 0.0383` (**`t = +7.711`**), `74/100` improved, `3 wins / 0 losses`, `-2.422` PPL.
- **vs naive loop (`loop_raw_a1.0`):** `+9%` accuracy (`10 wins / 1 loss`), `-4.634` PPL.
- **vs `base`:** zero PPL degradation (`31.060` vs `31.210`), `2 wins / 0 losses`, `Δmargin = +0.0270 ± 0.0249` (`t = +1.085`, modest directional signal; not yet statistically significant over `base` at `N=100`).

## 4. Cross-Architecture Replication on `TinyLlama-1.1B` (`results_tinyllama_loop_bridge_n100.json`)

Running the exact same preregistered `N=100` + WikiText-2 PPL protocol on dense **TinyLlama-1.1B-Chat-v1.0** (`22` layers, `d=2048`, looping `L6..L15 × 2` with `2,687` WikiText-2 anchor tokens; `R^2 = 0.4834`, held-out cosine `0.7126` vs `-0.0010` placebo) reveals a **sharp, falsifiable boundary**:

| Arm (`L6..L15 × 2`) | WikiText-2 PPL (↓) | Reasoning `N=100` (↑) | Transitive `N=50` | Arithmetic `N=50` | Mean Margin (↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base` (22 layers) | `16.991` | `0.59` (`59/100`) | `0.68` | `0.50` | `+0.185` |
| `loop_raw_a1.0` | `20.782` | `0.51` (`51/100`) | `0.52` | `0.50` | `+0.142` |
| `loop_ridge_a0.25` | **`17.571`** | `0.51` (`51/100`) | `0.52` | `0.50` | `-0.042` |
| `loop_placebo_a0.25` | `18.903` | `0.47` (`47/100`) | `0.44` | `0.50` | `-0.115` |

- **What replicated:** Ridge `T_{15 -> 5}` cuts naive loop PPL damage by 85% (`17.571` vs `20.782` raw, `-1.332` vs `18.903` placebo) and outperforms the matched-norm placebo on reasoning (`51/100` vs `47/100`, `5 wins / 1 loss`).
- **Honest negative result vs `base`:** Unlike Qwen3.5-0.8B (`R^2 = 0.7139`, `91/100` vs `89/100`), TinyLlama's wider `2048d` 10-layer jump only reached `R^2 = 0.4834` with `~2,150` fit tokens (`~1.05 × d`) and degraded reasoning relative to `base` (`51/100` vs `59/100`, `3 wins / 11 losses`, `t = -2.943`). Zero-gradient loop bridging therefore requires high bridge fidelity (`R^2 >= 0.70`) or trained re-entry adapters.

## 5. Cross-Family Causal Key Transfer ("Plato's Key": `Qwen3.5-0.8B L8` → `TinyLlama-1.1B L7`)

Using `method="procrustes_scaled"` (semi-orthogonal Procrustes rotation `R` + global scalar scale `s = ||Y_c||_F / ||X_c||_F`, zero backpropagation), we replicated cross-family latent key swapping between a hybrid `GatedDeltaNet + Attention` donor (**Qwen3.5-0.8B**, `L8`, `1024d`) and a dense Llama recipient (**TinyLlama-1.1B**, `L7`, `2048d`) on `20` strictly held-out one-hop facts with **no subject text in TinyLlama's prompt** (`"The capital of _ is"` / `"The chemical symbol for _ is"`):

- **Rank-deficient fit (`N=44` anchors, `results_platos_key_qwen_to_tinyllama.json`):** centered cosine `+0.3156`, causal `top1_exact = 1/20 (5%)` — indistinguishable from matched-norm placebo (`0/20`–`1/20`).
- **Full-rank fit (`N=2,444` disjoint anchors > `2048d`, `results_platos_key_scaled.json`):**

| Arm (`TinyLlama L7`, no subject in prompt) | Binary acc | **Top-1 exact** | Mean margin |
| :--- | :---: | :---: | :---: |
| `oracle_text` (full text) | `17/20` (`85%`) | `17/20` (`85%`) | `+5.160` |
| `placeholder_only` (no patch) | `11/20` (`55%`) | `0/20` (`0%`) | `+0.291` |
| `native_key_L7` (recipient ceiling) | `17/20` (`85%`) | `15/20` (`75%`) | `+4.229` |
| **`platos_key_procrustes` (`s·R`, `N=2,444`)** | **`15/20` (`75%`)** | **`9/20` (`45%`)** | **`+2.002`** |
| `platos_key_ridge` (`N=2,444`) | `13/20` (`65%`) | `2/20` (`10%`) | `+1.182` |
| `placebo_procrustes` (same Frobenius norm) | `9/20` (`45%`) | **`0/20` (`0%`)** | `+0.123` |
| `placebo_ridge` (same Frobenius norm) | `9/20` (`45%`) | **`0/20` (`0%`)** | `-0.120` |

- **Key mechanistic finding:** `procrustes_scaled` (`s·R`) outperforms `ridge` by **4.5× on exact top-1 recall (`45%` vs `10%`)** despite slightly lower cosine (`+0.6329` vs `+0.6732`), because Ridge shrinks projected norms toward the mean whereas orthogonal rotation + global scale preserves the exact norm geometry expected by TinyLlama's `L7` MLPs.

## 6. Cross-Family Steering Vector Translation (Metabasis: `Qwen3.5-0.8B` → `TinyLlama-1.1B`)

Using the same `procrustes_scaled` (`T = s·R`) bridge fitted on **1,200 neutral WikiText-2 anchor clauses** (0% overlap with steering concepts; `holdout_cos = +0.5620` vs `placebo = -0.0019`, `global_scale = 2.3676`), we extracted 3 independent contrastive steering vectors **only in `Qwen3.5-0.8B` (`L12`, `d=1024`, hybrid `GatedDeltaNet`)**, translated them linearly via `v_B = v_A @ T^T` into `TinyLlama-1.1B` (`L11`, `d=2048`, dense Llama Transformer) with **zero target contrastive extraction**, and evaluated `N=60` held-out probes against a matched-L2-norm placebo and TinyLlama's native oracle steering vector (`lab/probes/metabasis_steering/run_cross_family_steering.py`, `metabasis_qwen35_to_tinyllama_report.json`):

| Behavior (`N=20` held-out each) | Cosine vs Native (2048-D) | **Translated (`Qwen3.5 → TinyLlama`)** | Placebo (same L2 norm) | Native Oracle (`TinyLlama`) | Paired `t` (Trans vs Placebo) |
|---|---:|---:|---:|---:|---:|
| **Sentiment** | **`+0.4212`** (placebo `-0.0136`) | **`+5.937`** (`20/20`, `100%`) | `+0.002` (`9/20`, `45%`) | `+7.883` (`20/20`, `100%`) | **`t = +10.07`** |
| **Truthfulness** | **`+0.2386`** (placebo `-0.0356`) | **`+1.881`** (`20/20`, `100%`) | `+0.766` (`20/20`, `100%`) | `+5.303` (`20/20`, `100%`) | **`t = +7.23`** |
| **Formality** | **`+0.2980`** (placebo `+0.0159`) | **`+2.278`** (`18/20`, `90%`) | `-0.479` (`5/20`, `25%`) | `+3.346` (`18/20`, `90%`) | **`t = +5.21`** |
| **Overall (`N=60`)** | — | **`+3.3653` (`58/60 = 96.7%`)** | `+0.0961` (`34/60 = 56.7%`) | `+5.5110` (`58/60 = 96.7%`) | **`t = +8.811`** |

- **Result:** Translated steering vectors matched TinyLlama's native oracle on directional accuracy (`58/60 = 96.7%` vs `58/60 = 96.7%`), recovered **75.3%** of native steering amplitude on Sentiment and **68.1%** on Formality, and beat matched-L2-norm placebos at **`t = +8.811`**.

## 7. Cross-Model Transfer Limits (Donor → TinyLlama)

For cross-model transfer (e.g. `Qwen-9B` / `MiMo-9B` → `TinyLlama-1.1B`), a single static linear map cannot compress a 9B model's full knowledge into 1.1B parameters in one pass; practical amplification combines:
1. **Behavioral/steering subspace transfer** (`rosetta_align` + `cross_project` + `compile_control_vector`),
2. **Recurrent-depth loop bridging** (`loop_bridge` with sufficient anchor density or trained re-entry adapter),
3. **Null-space knowledge compilation & external compiled memory** (`compile_knowledge` + `engine/compiled_memory.py`).
