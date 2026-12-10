# M2A results — fixed acoustic order variant rejected
2026-12-03. Actual [CPU run 46990927912](https://github.com/FiveTechSoft/weights/actions/runs/46990927912), job143857374821, technical success, scientific M2A_NOT_SUPPORTED. M1 and runtime CI also green (1181 passed,28 skipped,230 subtests). Archive 15665655736 SHA256 0500fd207c9ad6b4e3b5d5c55d5763a7fd63031c39838a247c779a74c29c37f8 independently verified and inspected. No new model forward during inspection.

| Arm | First | Second | Total |
|---|---:|---:|---:|
| Text oracle | 96/96 | 48/96 | 144/192 |
| Exact slot oracle | 96/96 | 48/96 | 144/192 |
| Ridge | 72/96 | 48/96 | 120/192 |
| Wrong | 53/96 | 55/96 | 108/192 |
| Random | 48/96 | 48/96 | 96/192 |
| Bare | 48/96 | 48/96 | 96/192 |

48/96 paired order flips, 20/20 text preservation, original weights/state intact, zero gradients. Only slot_oracle and text_preservation gates pass (2/9). Text oracle misses the preregistered .85 floor, and causal injection gains only 12.5pp over bare, 6.25pp over wrong. Not evidence of general listening.

Archived calibration-dev geometry: first slot relative error .0012261248749941527 (24 rows, R2 .9999984966177909); second .8015248451521718 (24 rows, R2 .35755792260378694). Independent row inspection shows exact text/slot oracles answer all second-tone same-pitch pairs correctly, all opposite-pitch pairs incorrectly. This suggests two separable bottlenecks: recipient order interpretation and second-slot contextual representation. Causal preceding-tone dependence is a hypothesis, not isolated by M2A. No refit or changed gates on this variant. Close it.

Next qualify a fixed stronger frozen recipient using the same text and exact slot oracle prompts before any new audio fitting. If qualified, test a new causal-prefix feature bridge (x1 for slot1, concatenated x1,x2 for slot2; interaction features only under separate preregistration). No layer or prompt sweep. If qualification fails, stop and document rather than fitting more audio bridges.
