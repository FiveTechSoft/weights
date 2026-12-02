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

## Freeze the intention separately from evidence

Evidence SHA256 values are generally unknown before an experiment. The policy digest binds version, intent, scope, report aliases and relative paths, and every level/check/threshold, excluding only the report SHA256 values. A policy can be frozen using valid placeholder report hashes (e.g. 64 zeros), and later populated with the actual report hashes without changing the policy digest.

```python
from engine.pardes_audit import read_contract, policy_digest
spec, _, _ = read_contract("evidence/contract.json")
print(policy_digest(spec))
```

Record that value in an independent preregistration before running the experiment. After collecting and pinning the actual reports, run:

```text
step pardes_audit file=evidence/contract.json out=reports/audit.json policy_sha256=<recorded digest>
```

Replace the placeholder with the actual 64 lowercase hex characters. The runtime verifies the supplied policy digest before auditing evidence, including in dry-run. A changed criterion, scope, intention or report path causes rejection. The report distinguishes verified policy pin from an unpinned descriptive audit. This binds content, not the timestamp of preregistration or the truth of reported metrics. The caller must independently verify chronology and evaluator provenance.

A failed, inconclusive or malformed audit stops every subsequent step of its execution plan even under failure_policy=continue. This is a conservative control-flow guard, not a transaction rollback: it cannot undo earlier writes or prevent separate programs from writing. A successful audit is not write authorization.
