# PaRDeS — four levels of evidence for Weight-Space Programming

Design note, 2026-12-02. Inspired by the traditional four modes of interpretation (Peshat, Remez, Derash, Sod). Their correspondence to software, numerical geometry, behavior and circuit construction is a project metaphor, not a historical identification or a mechanistic proof. Complement Tikun's intervention governance; do not duplicate runtime operations or invent new claims.

| Level | Question | Required evidence | Existing WSPLang tools |
|---|---|---|---|
| P — Peshat | What was actually executed? | Frozen program, exact base/tokenizer/checkpoint identity, artifact hashes, runtime revision, data splits, seed, execution status and rollback | parser, execution manifests, model_report, require |
| R — Remez | What numerically changed? | Actual changed tensor support, measured delta norm/rank/spectrum, basis provenance, activation and realized dose; compare equal-norm controls | audit, delta_stats, probe_columns, probe_neurons, gate_matrix, balanced_steer, vessel_cap |
| D — Derash | What causal functional effect was demonstrated? | Base, edit, placebo and wrong controls; disjoint development and untouched confirmation, preservation denominators, actual inference and cold reload; explicit negative outcomes | bench_run, bench_compare, evaluate_benchmark, require; evaluate_memory pending PR53 |
| S — Sod | What constructive rule explains and reproduces the effect? | Explicit executable circuit or transformation, scope and invariants, counterfactual predictions, independently checked composition and transfer when claimed, native deployment evidence when claimed | compose_verified, compile_control_vector, compile_knowledge, subspace_transfer |

The four levels are evidence dimensions, not a single scalar progress score. A geometrically plausible edit is not functional evidence. A successful benchmark does not identify a unique circuit. A constructive theory can generate a candidate before behavioral verification, but it does not license promotion. A numeric equality alone is not semantic understanding. Orthogonal weight directions may interact nonlinearly. Weights can be treated as programmable parameters within demonstrated mechanisms; the existence of a general high-level weight-space language remains a research goal.

## Closed loop

Intent -> specify capability and falsifiable test -> hypothesize circuit -> calculate candidate -> execute immutable program -> measure realized changes -> compare actual behavior -> revise or reject hypothesis. Record failed branches. Tikun governs candidate magnitude, geometric balance, scope and interference; PaRDeS governs the evidence necessary to interpret and promote a candidate.

No universal numeric threshold is mandated by this metaphor. Preregister task-specific gates and controls, preserve sealed confirmation, avoid selecting on confirmation. Use `require` with actual report fields to stop subsequent promotion on absent or failed evidence, rather than inventing a second assertion language. Report-only outputs never automatically authorize writes.

## Example grounded in existing results

- T1: actual Qwen matrix changes measured; zero selected by vessel_cap. P/R evidence present, D improvement absent. Do not promote the intervention.
- C7/Compact30: actual cumulative 10/20/30 checkpoints, 54/54 original gates, 5202/5202 historical hashes and 1445/1445 compact-vs-dense logit comparisons within fixed tolerance. [Run](https://github.com/FiveTechSoft/weights/actions/runs/46835895928).
- Single-world compact file: 122312 bytes; exact base, A and activity tensors on 289/289 queries, 129/129 inactive outputs unchanged. [Run](https://github.com/FiveTechSoft/weights/actions/runs/46864819147), merged PR49. Constructive rule: signed binary token-pattern convolution, unique-hit relation gate, and projection of stored hidden-state differences through the original lm_head. This is a demonstrated bounded extension, not fixed-shape native surgery or broad semantic recognition.
- S1/S2: partial geometric selectivity, failed full gates; no behavioral or native-write evidence.
- `compile_knowledge` currently uses Adam/backpropagation to find target residual displacements (engine/nullspace_write.py, compile_knowledge_hf), then algebraic null-space weight writing. Distinguish gradient-free computation, auxiliary-vector optimization with frozen base, full/partial parameter training, native fixed-shape edits, native architecture expansion, and custom inference extensions. Never label all operations gradient-free merely because the final write is algebraic. Gradient methods are meaningful optimization, not inherently blind.

## First implementation milestone (proposal, not implemented)

Use existing artifacts and existing require syntax. Define a machine-readable evidence bundle binding model/checkpoint, program and candidate hashes, measurement cohort, controls, evaluated metrics and constructive method. Validate provenance and recompute supported claims from actual reports; don't let a self-reported Boolean alone certify them. Distinguish planned, measured, passed, failed, inconclusive, and not applicable evidence. Promotion requires the specific requested guarantees, not a blanket S-level label. First apply the schema retrospectively to Compact30 and T1 with their contrasting outcomes; add runtime primitives only if existing reports and require cannot express a necessary check. No new model experiment is required simply to establish this documentation.
