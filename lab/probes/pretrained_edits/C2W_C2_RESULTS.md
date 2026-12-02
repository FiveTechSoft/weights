# C2W C2 — measured negative result, 2026-12-02

Actual pretrained CPU execution [46801992633](https://github.com/FiveTechSoft/weights/actions/runs/46801992633), job 143190472187, head 9bd1d3fb56111bc4e1665f3601535c7faee4b5fd. Evidence artifact 15567166382, 51395 bytes, GitHub archive digest sha256:b265406e7c7d23d8b3469dedc404009f6b03cd1e44783f104cf4c26c22b08df1. Logs inspected; archive not independently audited. CI success, scientific status C2_ORACLE_NOT_SUPPORTED.

| Intervention | A correct/20 | A complete facts/10 | A median margin delta | B correct/20 | B complete facts/10 | B median margin delta |
|---|---:|---:|---:|---:|---:|---:|
| Base/sham | 4 | 0 | 0 | 0 | 0 | 0 |
| Neutral | 4 | 0 | .075517 | 0 | 0 | .050358 |
| Wrong entity | 1 | 0 | -.300299 | 0 | 0 | -.361707 |
| Random | 2 | 0 | -.013076 | 0 | 0 | -.004493 |
| Exact total | 17 | 7 | 1.210046 | 12 | 4 | 1.034901 |
| Exact prefix | 11 | 3 | .719283 | 10 | 4 | .852399 |
| Exact suffix | 4 | 0 | .148032 | 0 | 0 | .128721 |
| Cross total | 13 | 4 | .998079 | 12 | 3 | 1.099916 |
| Cross prefix | 12 | 2 | .731399 | 9 | 1 | .850272 |
| Cross suffix | 5 | 2 | .163383 | 1 | 0 | .166788 |

All preregistered component/world/mode gates false; no candidate. Native reconstruction checks, zero-sham parity, final-token-only scope, original model/source fingerprints and baseline restoration passed as asserted by executed runner. Interventions use externally selected experimental row identity; no weights edited, no independent behavioral holdout scored. The exact and cross-template effects show that context-derived attention corrections can causally move the output toward taught facts, but neither a fixed explicit prefix vector nor its sum with the suffix correction is sufficient at this single locus. These are not estimates of percentages of knowledge stored in attention.

Close C2 single-layer additive replay family without layer, dose, or threshold sweep. C3 tests native query selection from one common memory, not new per-fact injection. C3 external KV is only a diagnostic; successful retrieval would not itself establish permanent learning. Continue CPU-first autonomous research; no workstation commands or local artifact requests as default.
