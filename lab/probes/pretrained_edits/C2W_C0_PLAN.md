# C2W-C0: from contextual computation to reusable weight patches
2026-12-02. C2W remains an active research line. B4's negative console result closes that bridge variant, not the general hypothesis; independent B4 ZIP audit still pending. No new B4 sweep or threshold changes.

## Motivation
- Chen et al., ICML 2024, https://proceedings.mlr.press/v235/chen24r.html — exact conversion for linearized attention, approximate for regular transformers.
- Dherin et al., https://arxiv.org/abs/2507.16003 — implicit context-dependent parameter changes.
- Mazzawi et al., https://arxiv.org/abs/2510.08734 — static thought patches, template transfer limitation in synthetic knowledge tasks.
- Goldwaser et al., ICML 2026, https://proceedings.mlr.press/v306/goldwaser26a.html — token-dependent equivalence in modern transformer blocks; not a guarantee of a single query-independent patch.
- Hase et al., NeurIPS 2023, https://arxiv.org/abs/2301.04213 — causal localization need not predict editability.

## C0 (implemented read-only diagnostic; no empirical result yet)
Use the original audited A12 local archive; verify all 80 raw files and existing canonical digests through a.audit_a12. No model load, no new captures, no gradient, no H1-H4 or D1/D2 use, no behavior score. L1/L2 are previously seen acquisition templates: split them in both directions for exploratory transport, not independent validation. Analyze all 24 layers, both worlds separately, attention and block-residual vectors, A/bare and B/bare total contrast, A/neutral and B/neutral fact contrast (not a clean causal decomposition). 384 cells, ten paired entities per split. Bare last-token MLP key x, contextual-minus-reference signal y. Separate world-specific maps, never fit contradictory worlds simultaneously. Output is diagnostic, not a deployable patch.

For each cell, row matrix X of bare keys and Y of target differences:
- thin SVD X=USV^T; retain s>1e-8*s_max; report spectrum, rank, residual of projecting Y onto retained column space (numerical-cutoff least-squares training floor, not a universal impossibility result).
- ridge map with lambda=.01 mean squared key norm, fixed prior to run; use the factors to predict the other template with no refit; report relative Frobenius errors, map norm, target spectrum and best rank-one target approximation error.
- report test key distance to training row span, same-entity transfer of Y without a map (diagnostic oracle, not a native runtime mechanism) and global mean target comparator. Zero target denominator -> null, no fabricated score. Full results, no layer cherry-pick or behavior gate. Do not equate reconstructing a hidden state with factual recall.
- Read-only software self-test for full-rank, contradictory identical keys, out-of-span test keys, zero keys, nonfinite rejection.

Windows from repo root in existing .venv-d2:
```powershell
python -m lab.probes.pretrained_edits.context_to_weights_c0 --self-test
python -m lab.probes.pretrained_edits.context_to_weights_c0 --a12-run "<original A12 local run directory>" --output lab/runs/c2w-c0-report.json
```
Send report.json; never overwrite existing evidence.

## What next (not authorized to infer success from C0)
If same-entity contrast itself is unstable, derive a context operator at the attention level, rather than copying residual vectors. If contrast is stable but bare keys are not transferable, investigate subject/relation factorization and query-conditioned maps. If both are stable but fixed maps fail, investigate conditioning and simultaneous preservation constraints. These are exploratory interpretations; preregister a fresh cohort before confirmatory model behavior tests.

C1 candidate: reconstruct attention contributions from prefix vs suffix using identical frozen queries and suffix KV, with the original causal mask, RoPE and GQA conventions. For query q, split softmax normalizers Zp and Zs, normalized value averages op and os. Exact conditional identity o_full=os+[Zp/(Zp+Zs)](op-os). It does not account for upstream changes to q or suffix KV across layers; measure those separately. Compare query-dependent oracle vs fixed map; enforce numerical reconstruction before interpreting anything. No runtime prefix retrieval qualifies as persistent C2W. A static map must work without contextual data, external router or answer labels at inference. Freeze all hyperparameters, held-out templates, preservation corpus and matched controls before any new physical writer. No C1 implementation/run claimed here.

Maintain K2W as a parallel line; use its isolation and key geometry as inspiration, not evidence that pretrained C2W already works.

## Autonomous CPU reproduction (2026-12-02)
Prioritize GitHub-hosted tests over requesting workstation runs. The dedicated workflow `.github/workflows/wsplang-c2w-cpu-replication.yml` runs the pinned pretrained Qwen2.5-0.5B FP32 on CPU, with the original fixture, acquisition gate and replay tolerances unchanged. The C0 --cpu-replication option requires a fresh A12_SUPPORTED result, pinned fixture/model/source-code hashes, recomputed acquisition summary, complete replay identities, unchanged-state/source flags and validated raw archive bytes and tensor hashes. It is not the historical CUDA archive seal; retain separate provenance and fresh hashes in C0 report. CPU numerical differences may prevent passing A2; if so, do not relax tolerance or run C0 on failed evidence. Upload raw captures and JSON even on failure. No claim of pretrained replication until the run actually produces and passes its gates. No dependency on user workstation for this route.
