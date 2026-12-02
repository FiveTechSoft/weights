# Retrospective four-level audit of C2W

Two distinct, bounded intentions, using the merged engine/pardes_audit.py (Git blob 17b1eb1f714caac90c2d18ef6d85e3b409b608c7). Executed locally against exact archived report bytes; both contract Git blob identities verified.

| Intent | Letter | Allegory | Moral | Anagogy | Overall |
|---|---|---|---|---|---|
| 30-fact compact single-world extension replay | 3/3 PASS | 3/3 PASS | 4/4 PASS | 5/5 PASS | 15/15 PASS |
| Causal layer-8 vector from context, no backward optimization | 3/3 PASS | 3/3 PASS | 2/2 PASS | 0/12 FAIL | 8/20 FAIL |

The contracts are retrospective, not prospective preregistrations (policy_pin_verified=false). Each PASS is scoped to the specified evidence, not a comprehensive guarantee. The extension is not a native weight edit; the transport oracle failed before native writing. No new model forward or weight write was performed for this audit.

## Evidence provenance

- Compact30 run [46835895928](https://github.com/FiveTechSoft/weights/actions/runs/46835895928), artifact 15581329404, archive SHA256 5a6432549377daaa8075f84fef87b4d59955182ca5f3fb1d9fa64e6bace25ab8. Both actual SafeTensors hashes verified. Exact single-world four-tensor subset, 30,506 FP32 parameters/122312 file bytes. All 1445 unique stored comparisons marked pass and identical greedy, max recorded absolute error 4.57763671875e-5; 289 distinct query sequences. Report states 54/54 original gates and 5202/5202 historical hashes; raw logits are not archived, so this offline audit cannot independently reproduce them.
- Unified runtime run [46928140647](https://github.com/FiveTechSoft/weights/actions/runs/46928140647), artifact 15633935227, archive SHA256 fd647919083454101018b6a89f0faaed53e67c13ee367acff6550de1bf2f8ec4. Recounted all 289 unique recorded rows, 289 exact, 160 active/129 inactive, matching memory digest.
- Transport run [46834910143](https://github.com/FiveTechSoft/weights/actions/runs/46834910143), artifact 15582410973, archive SHA256 c7d33e41c4e20e9fc2a0eb7af6f3ce3e48465a6441b130bcebe708863fbdc7e7. Recomputed correctness for all 720 predictions against manifest labels, fit/unseen hit counts and paired median margins, plus all 14 original gates (2 passed). Unseen A2/20 B0/20 vs teacher19/20 each; median target rank12.5/31.5 versus base113.5/173; paired margins +1.62219/+1.43317. No thresholds changed.

## Reproduce

Download the original ZIPs by artifact ID. Run the verifier with their local paths from the repository root:

```bash
python -m lab.probes.pardes_c2w.verify --compact compact.zip --transport transport.zip --runtime runtime.zip
```

The verifier checks archive and report hashes, invokes the actual audit on copies in a temporary directory, validates the stored record counts and recomputes transport gates. It does not evaluate a model or claim independent inference. The output is descriptive. No permission to write follows from either verdict.

Contract digests:
- compact30: 0b82d6f35fd6513d3452e5dab5127cf5652c4aba45e5d6a1b0d18d0bb6aabe53
- transport: bd56118b24fce4dcfc404b40987e5e8da86a88acd939af8b0d0573639990f131

Future contracts should be pinned before collecting outcomes. The next native-C2W hypothesis must not be a mere rank/dose sweep of the rejected linear transport; require fresh evidence of causal transport and actual native writing only after the prospective gate passes.
