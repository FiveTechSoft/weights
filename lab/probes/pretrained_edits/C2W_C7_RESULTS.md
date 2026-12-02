# C7 — cumulative compiled head result, 2026-12-02

Executed CPU run [46810128956](https://github.com/FiveTechSoft/weights/actions/runs/46810128956), job143217969173, head327a7acebd8f637d0f48cf92cc5b41fba72b5285. Initial run46809846307 stopped at lint (unused import) before inference; corrected without scientific changes. Final status C7_CUMULATIVE_SUPPORTED, all54 gates true. Three independent processes cold-loaded 289 bare queries per stage. 10 -> 20 -> 30 facts. Exact old and past logits/active indices retained in all arms, base logits identical at each stage, future/other-relation rows inactive, original base and relation tensor unchanged, as asserted by executed runner. Logs verified; C7 checkpoint archives not independently audited.

| New batch | World | Learning | Fresh | Complete fresh facts |
|---|---|---:|---:|---:|
| 1 | A |20/20|18/20|9/10|
| 1 | B |20/20|19/20|9/10|
| 2 | A |20/20|20/20|10/10|
| 2 | B |20/20|20/20|10/10|

Final new learning80/80, fresh77/80, wrong and neutral each0/160. First batch scores unchanged after second write. Original cohort reproduced and exact full-logit preservation compared to stage0. No gradient steps. This supports cumulative exact-token-addressed factual memory on a frozen pretrained recipient with a persistent custom tensor head. Does NOT demonstrate a standard Qwen/GGUF checkpoint, semantic recognition of aliases, general reasoning or strict native fixed-shape surgery.

Independent C6 artifact audit [46810129166](https://github.com/FiveTechSoft/weights/actions/runs/46810129166), job143217969412: audit_pass true, 169 rows, six arms (1014 prediction records), 31/31 gates, reconstructed exact token-address matrices and wrong controls, checkpoint SHA256 ce3f41bb6079ab020bce7eff2fee4045d00e17553b733072328c5b856ab4cb6d. 13,221,188 stored FP32 elements (52,884,752 tensor bytes, including control arms), 37 unique address tokens, width5. Audit reconstructs tensors and recorded scores; not independent model inference. Native appended C6 layer failed its gates and remains closed.

Next: compress the address/value representation without changing old logits, and distinguish exact lexical addressing from genuinely semantic binding. No additional symbolic scaling until representation work is justified. Tikun governance PR35 is a separate runtime safety/selection track, not evidence that these compiled heads can be written into native Qwen weights.
