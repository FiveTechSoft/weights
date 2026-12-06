# Q1i — precision and propagation diagnostic

Q1h failed: 16 actual nonzero rounded row changes, no change to the final-token margin. Q1h historical comparisons were all exact despite Q1g's earlier reference veto. The tied baseline top-two logits were both -3.765625 (experts 161 and 190). A flat scalar margin does not establish that the entire router is insensitive.

Fixed source: same Q1d/Q1c/Q1e SHA-bound ZIPs, archived native first-layer output for arithmetic-0, code-0 and prose-0. Bind every loaded layer-1 tensor and row to the original source records. Same guarded row 86401543, head 8, zero-based position 12 (one observed occurrence in 72 sequences); same eight orthonormal directions, seed 20261206, both signs, 1% ideal source norm and existing 5% actual cap. No row, direction, layer or dose selection. Each actual BF16 rounded patch is constructed once and replayed unchanged in both arms. Run native BF16 first, then cast the frozen layer-1 calculation and archived input to FP32; original row bytes remain BF16, cast for lookup only. This is a compute-precision counterfactual, not an FP32 checkpoint or a native BF16 improvement.

Measure PLE output, router hidden state, full logits, IDs and routing weights at every position; record changed element counts, per-position L2, final-token L2 and maximum absolute difference. Also retain the original fixed pair's margin in both arms. Do not select another pair on results. Require exact repeated baseline and restoration within each precision, exact code/prose controls, source-bound row patches, exact native address and router self-replay and all 16 patches in both arms. Historical differences are descriptive, not a passed historical gate. Record CPU/runtime and tensor payload cap 384 MiB.

Interpretation:
- FP32 signal with flat BF16 stage indicates precision sensitivity of the local computation; not proof that BF16 rounding alone explains every earlier failure.
- PLE signal but flat downstream state suggests attenuation or cancellation, not absence of a PLE write.
- Changes to full logits with flat selected margin demonstrate that margin is not sufficient to measure all local effects.
- No signal in either arm at the measured stages leaves this locus/dose unsupported.
- Diagnostic completion certifies measurement only, not effect, behavioral improvement, learned knowledge, or global preservation. No model checkpoint write; two executed protection cases only. Q1g and Q1h verdicts retained.
