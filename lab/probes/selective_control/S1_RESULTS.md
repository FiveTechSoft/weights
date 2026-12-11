# S1 result — 2026-12-02

Executed [run46820119502](https://github.com/FiveTechSoft/weights/actions/runs/46820119502), job143251455577, head32dd3c923c6ed67af0146c76c592dd007c240e8a. Artifact15574537922 (47,512 bytes), archive digest sha256:9a2dc793828ace63090123f11cf0d644916814fdac4be094727670654648198f. Logs inspected; archive not independently audited. Three numerical tests passed; runtime1099 passed,28 skipped,225 subtests,79.14% coverage. S1_NOT_SUPPORTED, 4/5 gates pass.

Fit: 183 target keys/12 sequences; 442 protected keys, rank325; uniform/protected RMSE .08682774/.24143465, protected training max .9763144/8.2587e-9, coefficient norm .06790130/.12040525. On heldout 8 sequences per group:
| Worst per-sequence error | Uniform | Selective |
|---|---:|---:|
| Math median |.109302|.342390|
| Math prefix p95 |.921659|.124200|
| Code p95 |.668908|.116986|
| General p95 |.741141|.382359|
| Code max |.731233|.336093|
| General max |.794603|.390968|

Aggregate code p95 .57466953 -> .08156988 (85.8058% reduction). Gates math/code_relative/math_prefix/code true, general false (p95>.15). No weights written, no behavior measured. Exact source/state checks executed. The protected fit is not a general domain guarantee. The result supports substantial suppression of code gain in this limited teacher-forced fixture; not a HumanEval improvement. Close the fixed S1 linear selector without threshold/dose/layer search. Next separate mechanism: native multiplicative SwiGLU detector with explicit diverse negatives, independent heldout cohorts, matched linear controls to distinguish benefit of richer data from multiplication. No automatic promotion.
