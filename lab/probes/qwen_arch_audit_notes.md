# Qwen4 vs Qwen3.8: first read-only audit (2026-12-04)

Evidence: [Actions run 47427726617](https://github.com/FiveTechSoft/weights/actions/runs/47427726617), [artifact 15890519061](https://github.com/FiveTechSoft/weights/actions/runs/47427726617/artifacts/15890519061). ZIP SHA256 verified: `9561f667103cb620cc88ed45fc9f121693977e612876ef045ec25725cd58b46c`. Self-test and live audit succeeded. Range bytes charged 3,745,496 (metadata requests excluded).

| Model | HF revision | Text tensor count | Stored elements in inventory | PLE elements | Routed expert elements |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 849378c8db0d4537b7c6731738147378729d8920 | 1102 | 55518065827 | 20501487651 | 32212254720 |
| Qwen3.8-27B | 37561816e66b5b9153b1b64c10968c18c1e6f4a0 | 851 | 26895998464 | 0 | 0 |
| Qwen3.8-Flash-Next | 812d96e10a0dd82b69d749e68693698cf6c36daa | 1294 | 176943899555 | 51233085475 | 120795955200 |

Inventory excludes vision and MTP through the existing canonical reader; counts include stored buffers. Name alignment is not functional alignment. Qwen4 vs Flash-Next: 73 equal-shape names, 1029 differing-shape names, 192 Flash-Next-only names and zero Qwen4-only names. Dense Qwen3.8 vs Qwen4: 50 equal, 282 different, 519 dense-only, 770 Qwen4-only.

## PLE follow-up

PLE table contains 128 shards. Total table elements alone: Qwen4 20,480,458,752; Flash-Next 51,200,245,760. Shard 41 center block (32 rows) RMS 0.244303256 vs 0.007587006, ratio 32.20; stable rank 12.90 vs 13.65. This is a single unaligned sample, not proof of global scale or functional significance. No semantic correspondence is assumed for row addresses across models.

Follow-up `qwen_ple_audit.py` pins the same revisions, samples seven shards at three relative positions, reports RMS/rank distributions and stored address metadata. No gradient, no writes, no activation inference. Even a replicated scale difference would need to be interpreted together with normalization and downstream projection weights. Causal PLE edits require verified hash implementation, collision analysis, matched placebos, unseen paraphrases and preservation tests.
