# Compact C2W memory runtime

Engineering follow-up to C7 compact30, run [46835895928](https://github.com/FiveTechSoft/weights/actions/runs/46835895928), artifact 15581329404. 30 facts, 1445/1445 comparisons, 54/54 original cumulative gates and 5202/5202 recorded historical logit hash matches. Independent archive audit confirmed both tensor digests, exact single-world tensor subset, 289 unique queries, and 1445 unique recorded comparisons; no independent raw-logit reproduction in that audit.

Single-world file compact_A.safetensors: 122312 bytes, 30506 FP32 parameters, SHA256 305114e6b5889f5ba00adbfae4ac4446f10d12679835aa0f852583a4e582eff8. Recipient: exact Qwen2.5-0.5B revision 060db6499f32faf8b98477b0a26969ef7d8b9987 with source fingerprint 584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a. The artifact is downloaded from the original workflow, not committed as a model binary. It contains fictional associations for research.

```bash
python -m engine.compact_memory --model /path/to/pinned/snapshot --memory compact_A.safetensors --sha256 305114e6b5889f5ba00adbfae4ac4446f10d12679835aa0f852583a4e582eff8 --prompt "The registered color of Zavrenok is"
```

The original standalone PR50 passed 289/289 same-process full-logit comparisons (run 46864957455) and 1153 runtime tests; main now contains engine/compiled_memory.py, so this follow-up reuses that tensor kernel rather than maintaining two implementations. The CLI loads the pinned model and memory together, verifies source/file fingerprints and calculates model features internally. This API/CLI is read-only, CPU FP32, one unpadded query, next-token scores. It is an architecture extension using Qwen's hidden state and output projection, NOT a conventional merged HF checkpoint or GGUF patch. No external fact table or label router is needed; the fixed token address patterns and relation vector are in the small tensor module. Does not certify multi-token generation, other models, fresh facts or unknown templates. The unified wrapper CI replays all 289 original queries comparing the A-only consumer with the original all-arm formula and exact inactive/base parity; it must actually pass before claiming standalone runtime verification.

Native C2W inverse transport run46834910143 was negative: 4/60 A,0/60 B, 2/14 gates. The rank24 variant is closed; no original model write.
