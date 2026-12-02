# Tikun T1 result — 2026-12-02

Actual Qwen FP32 CPU execution [46817743750](https://github.com/FiveTechSoft/weights/actions/runs/46817743750), job143243509338, head86f5de6381095f11cf92d1a6989673f00838dbe5. Artifact15573988621 (93,314,211 bytes), archive digest sha256:6f3a32517d300b80595366a4b64f6d4c903063537b34fb640d63f2911b0b69fa. Logs inspected; archive not independently audited. Original run46814969626 failed token boundary before candidate inference; amended to score full two-token sequences, no prompt or budget changes.

Scientific result T1_NOT_SUPPORTED. All three directions select zero. Dev utility (mean log probability of correct sequence; higher better), exact greedy hits:
| Dose | Original utility/hits | Balanced utility/hits | Random utility/hits |
|---:|---|---|---|
|0|-1.497906 /3|-1.497906 /3|-1.497906 /3|
|.1|-1.507088 /4|-1.515932 /4|-1.523858 /3|
|.2|-1.520293 /4|-1.537329 /4|-1.551665 /3|
|.35|-1.550082 /5|-1.577707 /4|-1.596242 /3|
|.5|-1.596370 /6|-1.633297 /5|-1.643196 /3|
|1|-1.954357 /6|-2.046634 /5|-1.798997 /3|

All denominators eight. At dose .35, realized weight ratio original .02261249, balanced .02137509, random .02137509, exceeding .02 budget. Zero-dose holdout 4/8, utility -1.613578, preservation top1 8/8, KL0, exact weights and logits restored. Gates nonzero/dev/holdout false; KL/preserve/random_control true trivially at zero. Do not equate increased greedy accuracy in dev with improvement of the preregistered objective. No nonzero heldout candidate, no proof of balanced protection, no HumanEval evaluation. Close this particular direction and dose grid; no retrospective selection. Measured-dose selection successfully abstains. Runtime tests1088 passed/28 skipped on previous corrected revision, all four workflows green on measured revision. Port to current 0.9.1 main to retain concurrent materialize_candidates changes; revalidate before merge. Future work: apply the existing regulator to independently justified beneficial interventions, not repeated searches for a positive result on these eight prompts.
