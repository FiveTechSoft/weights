# Native PLE observed-row preflight

Q1e executed the complete first decoder layer with 117 actual routed experts, accessed 544 native PLE rows and captured the second router (37 tokens, 961848344 bytes of tensor payload, 7/7 operational gates). See results_second_router_q1e.json. This was not full-model execution.

Q1f independently recomputes native row addresses from token IDs, using the checkpoint hash parameters. Every archived Q1d address matches exactly. Recompute addresses for the 72 Q1c sequences; Q1c's historical router replay remains INVALID_REFERENCE, but the verified token IDs and checkpoint config are usable as a fixed read-only cohort. The expanded rows are computed addresses, not additional downloaded or verified row values. Verify both input ZIP SHA256 digests before audit.

```bash
python -m lab.probes.qwen4_wsp.ple_alias_audit --ple github-actions-artifact-15939624836.zip --routes github-actions-artifact-15928207462.zip
```

Q1d observed 928 unique rows in 1184 accesses. Q1c expanded address audit gives 2784 unique rows in 11616 accesses, with no distinct n-gram collisions observed. For arithmetic discovery (4 prompts × 3 suffix variants) versus all remaining 60 sequences, 392 target rows are eligible, 360 shared rows vetoed, and 2032 protection-only rows excluded. Distinct n-gram hash aliases are also vetoed even if confined to target cases. Single-prompt and whole-category partitions are descriptive, not alternative settings to select on future results.

The engine's require_eligible API rejects unobserved, duplicate, shared or colliding requested rows, requiring a complete disjoint cohort partition. It does not write any checkpoint. Callers must bind the actual row IDs and physical shard offsets to the same checkpoint and verify byte-level identities independently before a future write.

A row eligible in a finite cohort is not proven safe: unseen text can reuse or collide with it; later layer activations can change. Q1f is a direct-address exclusion guard, not a proof of semantic locality or preservation. Future Q1g should use the frozen arithmetic discovery/protection partition and compare actual in-memory row interventions to matched controls with a predeclared norm budget, measuring native second-router effects and protected-sequence drift; full-model behavioral testing remains a separate requirement. Do not select dose or target on Q1c/Q1d held-out behavior.
