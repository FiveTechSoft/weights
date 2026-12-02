# Four-level evidence contracts (PaRDeS-inspired)

The four senses of interpretation are an organizational metaphor, not scientific evidence about language models or a literal equivalence between religious traditions. WSP-Lang separates four obligations:

| Level | Obligation |
| --- | --- |
| letter | Artifact identity, reproducible execution, exact checkpoint/source provenance |
| allegory | Numerical geometry and evidence of the claimed mechanism |
| moral | Allowed intervention, preservation, negative controls and constraints |
| anagogy | Predeclared capability, unseen performance and intended composition/transfer |

The compiler descends from the intended capability to an intervention; the audit climbs back from evidence to the intended outcome. A report that proves geometry alone is not evidence that the final behavior improves. In particular C2W rank-24 inverse transport improved median target rank but failed the preregistered top-1 gates.

## Operation

```text
step pardes_audit file=contract.json out=reports/audit.json
```

Use a new report directory outside the contract and evidence directories, as required by existing report guards (e.g. `file=evidence/contract.json out=reports/audit.json`). Dry-run validates the contract structure and report destination, writes nothing. The audit never modifies weights.

Version 1 contract fields: version=1, intent (nonempty text), scope (nonempty text), reports (map of report aliases to relative file and lowercase SHA256), levels (exactly letter/allegory/moral/anagogy). Each level contains a nonempty list of checks with unique id within that level, report alias, path (list of JSON object keys), op (eq/ge/le), value (finite scalar). No array indexing or coercion of booleans to numbers. Example check:

```json
{"id":"unseen_accuracy","report":"evaluation","path":["compiled","unseen_acc"],"op":"ge","value":0.95}
```

Each referenced evidence file must be inside the contract directory; report bytes must match its pinned digest. Duplicate JSON keys, malformed schemas, missing metrics, nonfinite or incompatible values are rejected or marked inconclusive. No check can silently disappear. The result contains all criteria and actual scalar values, per-level and aggregate PASS/FAIL/INCONCLUSIVE. A failed or inconclusive audit returns guard_failed in WSP-Lang. A valid PASS checks the stated report criteria only, not the truth of every assertion in the reports. Hashes bind evidence bytes, not evaluator trust, preregistration chronology, source identity claims or generalization. In particular, patch_authorized and behavior_certified remain false for every result. Use existing freeze_evaluation/evaluate_candidate and native write guards independently; never replace them with a caller-provided report or this aggregation.

Freeze intent, required evidence, cohorts, thresholds and admissible controls before seeing the outcome. A post-hoc audit of existing evidence is descriptive, not a prospective test. For a transfer/composition claim require direct evidence for that claim; a single-model fit cannot satisfy it by inference. This operation is an evidence bookkeeping foundation, not a completed semantic compiler.
