# Preserving VESK recovery (experimental)
 
Goal: recover the failed VESK preservation gate on pinned Qwen2.5-0.5B, without changing defaults.

Two fixed arms: legacy native compilation and constrained detector fit with domain gate. Both use the same existing VESK discovery, stage acceptance and prose controls; those controls have been used in the earlier published experiment and are not an independent confirmation set. No tuning on acceptance results. Use the existing native compiler acceptance thresholds, report task scores, matched placebo, causal removal, retained original prose hits and solver residuals. Record failures as failures even if CI completes successfully.

The constrained fit solves multiple right-hand sides in the null space of the screening inputs. It does not guarantee unchanged model outputs: removing the original units, finite precision and unseen inputs may introduce drift. The two-arm experiment tests a combined intervention (domain gate and constrained fit), not their separate causal contributions. A future independent confirmation must use new text and prompt families and include a domain-gate-only arm.

Five-skill linking is a separate gate; no claim of five-skill success follows from this experiment.
