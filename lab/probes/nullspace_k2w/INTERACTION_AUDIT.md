# Knowledge interaction audit (R4d, read-only)

R4b showed that blanket cross-talk suppression recovered capital recall but removed some of geography's combined recall. R4c reduced the factor storage by 80% without changing any of 213 scores, yet two token sequences differed. Both original negative verdicts remain unchanged.

This audit consumes the archived R3 query specification and R4c expanded-correction predictions. It independently recomputes every hit from token IDs, rejects missing/duplicate queries or inconsistent scores, and pairs outcomes by query ID. It distinguishes:

- Harmful interaction: singleton correct, combined incorrect.
- Beneficial interaction: singleton incorrect, combined correct.
- Retained and unresolved cases.
- Which harmful cases the correction recovers, and which beneficial cases it loses.
- Changes to singleton recall, unrelated knowledge, and unknown-entity false hits.

The retrospective union of raw and corrected correct predictions is an upper bound for a hypothetical selector restricted to those two candidates. It uses evaluation labels, is not a deployable method, and cannot be used to select correction strengths or directions. No gradients, model loading, weight writing, or behavioral certification are involved.

```sh
python -m engine.knowledge_interactions --queries r3/queries.json --predictions r4c/predictions.json --out interaction_audit.json
```

The CI workflow downloads the exact archived runs (R3 47178255343, R4c 47223300986). It verifies the 24 held-out queries and 12 queries per relation. The raw archived records remain the source of truth. This audit is retrospective and does not provide sealed generalization evidence.

Decision: use these paired outcomes to identify the failure mode, not to tune on this cohort. Before promoting a selective correction method, freeze a separate calibration/validation protocol on new facts and compare against raw linkage and a matched correction placebo, with explicit preservation and omission gates. Do not equate geometric overlap with harmful behavioral interaction.
