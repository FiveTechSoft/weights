# C2W B5a — measured negative result, 2026-12-02
Source: GitHub Actions [46801316967](https://github.com/FiveTechSoft/weights/actions/runs/46801316967), job 143188159473, head ab29e197822dbadacba2d8b01b512aebe29e5ab9. Four unit tests passed; pinned pretrained Qwen2.5-0.5B CPU run completed. Scientific status B5A_ADDRESS_NOT_SUPPORTED.
- Learning 0/20 selective (0/10 complete facts), median target-minus-best-other activation +.562702; development 0/20 (0/10 facts), median +.0429413. Positive margin alone does not satisfy the one-unit threshold gate.
- False-positive prompt counts: same entity other relation 1/20; unknown entity 10/10; general preservation 1/39; earlier development tokens 0/20. Unknown gate fails; no claim of factual preservation from activation statistics.
- All source/state unchanged assertions passed in runner. No weights or activations modified; no H1-H4 evaluated. Logs inspected, raw artifact not independently audited.
- Close B5a detector variant: no B5b writer and no threshold/layer/dose sweep. C1 attention decomposition already in progress, distinct line. Continue autonomous CPU tests; do not require local execution.
Interpretation: positive margins are compatible with multiple units activating; the critical failure is lack of exclusivity and generalization to unknown identities. These results do not prove every nonlinear address mechanism fails.
