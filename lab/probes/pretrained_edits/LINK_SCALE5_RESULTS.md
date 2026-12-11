# Scale-5 native linking — accepted (2026-11-30)

**PASS**, executed at commit `3c7127bbb529f2920682b815028c57fee07e4642`.
[Workflow 46413979420](https://github.com/FiveTechSoft/weights/actions/runs/46413979420), job 141831976869.
[Artifact 15375189552](https://github.com/FiveTechSoft/weights/actions/runs/46413979420/artifacts/15375189552).
The downloaded ZIP was independently SHA256 checked: `bbc33d1709d938687f69d86e846c4e3dabd1d5d0bc8e425aa71536ae73c7c7f1`.

Source model fingerprint: `584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a`.
Resumed accepted three-skill fingerprint: `9f44dc3eea257fe8b3c49b119153a286e697feb8b6fc45acb56e7059a8f6827e`.
Five-skill checkpoint fingerprint: `6348c602f0daf38bfbef821d4f749385868c20c1677aa7d8b2235e4476ac0c2c`.

| Skill | Fresh final | Base | Placebo | Own ablation | Added units | Added coordinates |
|---|---:|---:|---:|---:|---:|---:|
| A | 32/32 | 0/32 | 0/32 | 0/32 | 1 | 2687 |
| B | 32/32 | 0/32 | 0/32 | 0/32 | 1 | 2687 |
| Neral | 150/150 | 0/150 | 0/150 | 0/150 | 25 | 67179 |
| Doran | 32/32 | 0/32 | 0/32 | 0/32 | 1 | 2686 |
| Sorel | 54/54 | 0/54 | 0/54 | 0/54 | 9 | 24188 |
| Total | 300/300 | 0/300 | 0/300 | 0/300 | 37 | 99427 |

All final gates and stage retention gates passed. Previous final tasks: 214/214 retained. Final prose: 116 of 121 original hits retained on 512 windows, loss 5/512 = 0.9765625 percentage points (limit 2). The two new skills add 26874 coordinates; total under the 140000 budget. The final archive contains five sequential patch stages and their specs. No recompilation of the first three was performed. All task-specific removal gates include independence of the other tasks.

Runtime CI [46413979637](https://github.com/FiveTechSoft/weights/actions/runs/46413979637): 1019 passed, 28 skipped, 214 subtests passed, coverage 79.89%. Focused linker tests: 9 passed.

The original three-skill result is narrower than a general preservation claim; the same applies here. The two modular instructions use finite input domains and fixed grammars. Only the current fresh prose suite was gated, not all earlier prose controls. Wider and historical prose preservation is the next gate. No broad reasoning benchmark or quantitative intelligence improvement established. The archive provides the patches; independent replay of all five stages is still a separate verification.
