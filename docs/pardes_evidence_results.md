# PaRDeS evidence — independent archive inspection, 2026-12-02

An independent assistant-side Python/NumPy/safetensors inspection of the original downloaded archives completed successfully. This was a separate implementation of the key audit checks, not an execution of scripts/audit_pardes_evidence.py or the pending PR CI. No model was loaded or rerun.

| Artifact | Bytes | SHA256 |
|---|---:|---|
| T1 15573988621 | 93314211 | 6f3a32517d300b80595366a4b64f6d4c903063537b34fb640d63f2911b0b69fa |
| C7 15570253543 | 166186700 | 1ff863a1ae32ab97c4346df61e0eb405ece02ad080aee755236b31a6e6811a41 |
| Compact30 15581329404 | 618251 | 5a6432549377daaa8075f84fef87b4d59955182ca5f3fb1d9fa64e6bace25ab8 |
| Single runtime 15593849740 | 107220 | e6b9aed416aed885835cca0c973b98f6ebe3aa9a34bff2e5f6eba2374475ec97 |

All four ZIP digests match GitHub's published artifact digests.

T1: recomputed 18 dev candidate KL/norm/utility decisions from actual NPZ arrays and checked archived row utility/hit arithmetic. Selected original=0, balanced=0, random=0. Holdout utility -1.61357819410819 for each. Reconstructed six gates: nonzero=false, dev=false, holdout=false, kl=true, preserve=true, random_control=true. Original negative remains. The holdout measurements are saved records, not newly inferred.

Compact30: verified actual compact and three dense stage checkpoint hashes; equal 289 bare query sequences; exact final relation and previous dense value rows; exact A-only tensor subset. Checked historical base/inactive/prior-row hash invariants and all 5202 stored hash records. Recomputed 265.3931288308x and 603.1217465416639x parameter ratios; actual A-only122312 bytes. Checked equality of archived 54 gate maps, 1445 unique row/arm comparison records, original tolerance and greedy-equality flags, max abs4.57763671875e-5. Standalone file digest matches A-only and saved 289/289 base/A/activity, 129/129 inactive, max abs0. No new logits computed; stored replay hashes and comparison flags are not independently regenerated. Bounded exact-address extension only, not native weight surgery or a semantic/general intelligence claim.

PR53 evaluate_memory and PR54 formal archived audit have no workflow runs returned at time of review; neither promoted on this evidence alone. This inspection independently corroborates the principal results but does not replace CI on their exact heads.
