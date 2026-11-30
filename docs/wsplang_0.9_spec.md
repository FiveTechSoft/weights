# WSP-Lang 0.9.0 — candidate ranking and promotion protocol

Status: runtime preview. `rank_candidates` ranks precomputed edit candidates. It does not discover tensor locations,
run benchmarks, apply patches, or make a behavioral claim.

## 1. Candidate manifest

`file=` points to a UTF-8 JSON object:

```json
{
  "protocol": "wsplang-candidates-v1",
  "candidates": [
    {
      "id": "layer17-column203",
      "edit_manifest": "lab/runs/candidates/c203/edit_column.manifest.json",
      "patch": "lab/runs/candidates/c203/edit.weightpatch.json",
      "comparison": "lab/runs/candidates/c203/dev_compare.json",
      "notes": "pre-registered column 203"
    }
  ]
}
```

Paths may be absolute, relative to this manifest, or relative to the repository root. Candidate ids must be unique; a
manifest may contain at most 30 candidates so ranking stays tied to a bounded, preregistered search.
Every candidate must have the edit manifest from `edit_column` / `edit_neurons`, its edit patch, and a `bench_compare`
report. The edit manifest must certify equal support and near-equal edit/placebo norms; both patch delta hashes are
checked. The comparison must include full base, arm, and suite hashes. The operation validates the report fields and
artifact links it can inspect; it cannot prove when the manifest was frozen, so preregistration must happen before
reviewing any candidate results.

## 2. Ranking rule

```wspl
experiment rank_dev_candidates:
steps:
    step rank_candidates file=lab/runs/candidates/dev_candidates.json out=lab/runs/candidates/ranked.json
    step require lab/runs/candidates/ranked.json:selected.id != null
```

All comparisons must use the same base model and suite hash, and the suite name must start with `dev-`. A candidate is
eligible only when its comparison says `improves`, includes the structural placebo, includes passing preservation
evidence, includes a measured base-repeat noise band, and at least one benchmark beats the base at `p < 0.05` under
both graders while clearing twice that benchmark's measured noise band. Any significant placebo gain makes the
candidate ineligible. Eligible candidates are sorted
by their largest per-benchmark minimum gain across the two graders; ties use the candidate id. Ineligible candidates
remain in the output with reasons. The report records manifest and artifact hashes, the selected patch path, and
`stage: development_rank_only`.

The command refuses mixed suites or bases, missing patch material, malformed manifests, and every `sealed-*` suite.
It writes a new JSON report and refuses to overwrite an existing output. It never writes a model or reads sealed data.

## 3. Promotion, holdout, and rollback

1. Freeze candidate ids and edit instructions before reviewing development comparisons.
2. Generate each edit and its structural placebo; benchmark base, edit, and placebo on the same `dev-*` suite. Include
   a base repeat when a measured noise band is required. Compare with `bench_compare` and provide the edit manifest,
   patch, and comparison paths to `rank_candidates`.
3. Review the report and apply the selected patch explicitly with `apply_patch`. The ranking step does not apply it.
4. Evaluate the one selected candidate and its placebo on untouched `sealed-1` as the held-out gate. If it passes the
   preregistered criterion, confirm once on independent `sealed-2`. Keep `sealed-3` unused for later replication.
5. If a gate fails, record the failure and use `rollback_last` to return to the prior model directory. Nothing is
   deleted; the base and generated artifacts remain available for exact reconstruction.

This protocol controls candidate selection against development scores. It does not show that the selected columns
cause a general capability, and the held-out / sealed stages still require an experiment-specific preregistration.
WSP-Lang 1.0 remains gated on a separate preregistered case of creating a new capability.
