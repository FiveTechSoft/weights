# Probabilistic NERAL V1 — rejected; prospective V2

V1 executed at `6ab744eee1b0a7ba9ae8439b4954002641c3e635` on 2026-11-30.
[Run 46472700466](https://github.com/FiveTechSoft/weights/actions/runs/46472700466), job 142038534465.
[Report 15404002803](https://github.com/FiveTechSoft/weights/actions/runs/46472700466/artifacts/15404002803).
V1 is **rejected**, not a released checkpoint.

| Metric | Calibration (311) | Independent Austen (256) |
| --- | ---: | ---: |
| Mean KL | 0.00037266 | 2.51801562 |
| P95 KL | 0.00157074 | 13.41139311 |
| Max KL | 0.00205128 | 73.27547544 |
| Delta NLL | +0.00144063 | +2.52050862 |
| Original hits lost | 0 | 16 |

Selected ridge 0.0001, cutoff 1.15, strength 0.3, negative weight 1. This is strong evidence of calibration-to-test distribution shift in preservation, not proof of any particular cause. Calibration mixes 32-token Shakespeare and arithmetic; acceptance uses 48-token Austen. The effects of author and length were confounded. The model was also below the per-format 90% gate.

| Format | Unseen pairs | Familiar pairs |
| --- | ---: | ---: |
| repeat | 20/20 | 80/80 |
| single | 16/20 | 80/80 |
| question | 16/20 | 76/80 |
| new | 4/20 | 27/80 |

Runtime CI [46472700263](https://github.com/FiveTechSoft/weights/actions/runs/46472700263): 1035 passed, 28 skipped, 214 subtests; 80.00% coverage.

## V2 prospective protocol

Use the original pinned Qwen2.5-0.5B again. Fit on 320 task prompts covering four formats and 20 operand pairs, plus 631 negative examples: 512 prose windows from Shakespeare and Austen (16 and 48 tokens), 55 arithmetic prompts and 64 unrelated questions in similar grammar. The fourth format was previously evaluated in V1 and is now explicitly used for discovery. Use 160 distinct familiar-pair task prompts and 288 separately sampled negative prompts for candidate selection, never for fitting. The fifth format is new. All 500 acceptance prompts use fresh record IDs; the five withheld semantic pairs are withheld from the current fit, not unknown to the researchers from V1. Acceptance prose uses 512 40-token windows from Conan Doyle (Git commit 7e5dd2703fbf503c004063e96ab7c61262375e5f, blob 70349ec04e577406123e9d89af4863cd610ccc1e). All prose windows are disjoint by token sequence. This is still a limited test, not a certificate of general language preservation.

Search fixed ridge penalties .01/.1/.3, negative weights 1/8, extra domain guards 0/1.5. The guard subtracts a learned constant in proportion to out-of-domain detector response; it is a linear-form modification of the native gate, not a runtime router and not a guaranteed bound on arbitrary unseen prompts. Candidate ranking uses the worse conditional KL of fit and selection controls. Exact full-vocabulary metrics on both are required before the candidate is fixed. The final gate retains V1 limits (mean KL <= .10, p95 <= .30, delta NLL <= .10, original hits lost <=2pp, each format/split >=90% and >=20pp over controls). No donor, no model backpropagation, no inference coprocessor. No selection using new acceptance results.

Preservation of multiple skills under these stricter gates remains open. Scale-ten timeout is a separate engineering problem, not a successful behavioral experiment.
