# W2/W3 infrastructure (not a cross-model behavioral result)

Source: https://github.com/divergentlabsxyz/platos-imprint/blob/main/scripts/run_h60.py (WhitenedProcrustesMap, paired_layers, woodbury_consolidation_apply).

This stacked change implements CPU-capable thin-factor centered spectral Procrustes across unequal hidden sizes, position-aware subject capture, and ascending-layer edits with frozen normalized background keys and recomputed residual gaps. Uses the W0 solver from PR #25; no target labels are needed by these primitives. It restores all edited tensors if a layer fails. Unit tests use constructed paired representations, not pretrained model transfer.

Differences from original: float64 NumPy solver and factorized maps, numerical-rank clipping, explicit device selection, post-block state capture via callbacks, reject position-zero subjects. No attempt to claim equivalent behavior from these changes alone. The prefix is configurable, not a universal correction for every tokenizer. No model-specific assumptions about auto-BOS should be made before verifying token offsets.

Next gate: preregister a small cross-family CounterFact experiment, pin both checkpoints and dataset, separately select shared alignment anchors, background keys, donor-correct/recipient-wrong target facts, preservation and paraphrases. Capture states with each tokenizer separately, compare online aligned vs shuffled trajectories before editing, compare single vs multicapa, and verify exact saved weights and donor-free behavior after reload. Report same-prompt recovery and paraphrase separately. No production opcode or accepted checkpoint in this PR.
