# S2 result — 2026-12-02

Executed [run46826917196](https://github.com/FiveTechSoft/weights/actions/runs/46826917196), job143274153421, head3ae1d8457a8e9755e4b3dfb85da50b26645c04ed. Two numerical tests passed; all three workflows green. Logs verified, archived tensors not independently audited. S2_NOT_SUPPORTED; neither matched linear nor factorized selector passes, no candidate selected.

36 fit sequences,797 rows, ridge .01, RMS48.36047. Weighted RMSE domain gate1.455904, phase .0784514, linear .1832600, uniform .0569558 (different regression targets; not directly comparable).
| Worst per-sequence error | Uniform | Linear | Factorized |
|---|---:|---:|---:|
| Math median |.110973|.266606|.546660|
| Math prefix p95 |.958881|.465514|.352946|
| Code p95 |.841697|.367196|.094809|
| General p95 |.713407|.307249|.073199|
| Prose p95 |.664474|.224954|.051036|

Aggregate protected p95 .86715460 uniform, .38887474 linear, .22309725 factorized (74.27% reduction vs uniform). Factorized passes code/general/prose/relative, fails math and prefix; linear passes math/relative only. Gate thresholds unchanged. No writes or behavior tests, base integrity checked. These are new heldout cohorts, not directly matched to S1; do not compare across cohorts as a controlled effect. Close fixed S2 without retuning. Neither S1 nor S2 licenses native deployment. A future useful intervention should be bound to actual functional response evidence, not increasingly complex selectors fitted to teacher-forced domain labels. Prioritize a verified cumulative C7 artifact and compact deployment representation; no further selector sweep.
