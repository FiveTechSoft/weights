# Native linker A+B+NERAL — first joint acceptance (2026-11-30)

**Result: PASS** on the fixed joint experiment at commit `053d6f064fb44213a4c53073cc84bea2572bcd5a`. This is a narrow three-skill native linking result, not a general intelligence or broad preservation claim.

- [Executed workflow 46405329493](https://github.com/FiveTechSoft/weights/actions/runs/46405329493), job 141802066312, printed `LINK True`.
- [Report and sequential patches, artifact 15373204935](https://github.com/FiveTechSoft/weights/actions/runs/46405329493/artifacts/15373204935). ZIP SHA256 independently checked: `6f301d2ba63c5df6a78955ec0f04b5b3bf40870c9c57a3614df37a1f95ae16d5`.
- Model: Qwen/Qwen2.5-0.5B, revision `060db6499f32faf8b98477b0a26969ef7d8b9987`, CPU.
- Source fingerprint: `584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a`.
- Final checkpoint fingerprint: `9f44dc3eea257fe8b3c49b119153a286e697feb8b6fc45acb56e7059a8f6827e`.

| Fresh final task | Base | Candidate | Matched output-direction placebo | Own group removed |
| --- | ---: | ---: | ---: | ---: |
| Repair A | 0/32 | 32/32 | 0/32 | 0/32 |
| Repair B | 0/32 | 32/32 | 0/32 | 0/32 |
| Neral unseen pairs | 0/30 | 30/30 | 0/30 | 0/30 |
| Neral familiar pairs | 0/120 | 120/120 | 0/120 | 0/120 |
| Total | 0/214 | 214/214 | 0/214 | 0/214 |

All final task gates and all stage-retention gates passed. Removing another group retained every final correct hit, as required by the final gate. The final controls retained 121 of 123 original hits across 512 prose windows (loss 2/512 = 0.390625 percentage points, limit 2 points).

| Stage | Units | Modified coordinates | Prior discovery hits retained |
| --- | ---: | ---: | ---: |
| A | 1 (2063) | 2687 | 0/0 |
| B | 1 (637) | 2687 | 32/32 |
| Neral | 25 | 67179 | 64/64 |
| Total | 27 distinct | 72553 | |

The edits are confined to the final native SwiGLU gate/up/down projections. Budget 100000 coordinates. No donor, no LLM backpropagation, no inference-time external rule. The compiler uses fitted probes and a discovery selection grid, not training-free in the sense of requiring no examples or numerical fitting.

The separate runtime job [46405329490](https://github.com/FiveTechSoft/weights/actions/runs/46405329490) passed 1017 tests, 28 skipped, 214 subtests and 79.89% coverage. The linker job passed 7 focused tests.

## Scope and next gate

The registry tasks are single-token conditional repairs; Neral is a five-symbol affine rule in one prompt grammar (five unseen operand pairs, six records each). Prose preservation measures retention of originally correct greedy next-token predictions, not perplexity or broad capabilities. The matched placebo randomizes the output directions while retaining the fitted gate/up branch; it is not a completely randomized full-weight perturbation. Final prompt records are new, but the five unseen semantic pairs are also used in stage validation (not discovery). The CI artifact contains the report and sequential patches, not the full model. Independent byte-exact replay, wider preservation and scaling beyond three skills remain separate gates.

The result supports disjoint allocation plus prior-task screening as a practical linking method. It does not establish that allocating disjoint units alone caused success, nor that sharing units or arbitrary composition is solved.
