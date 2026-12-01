# MIR-1 interoperability — exporting, importing and undoing neural weight patches

**Research result, 1 December 2026.** Implemented and tested in [PR #29](https://github.com/FiveTechSoft/weights/pull/29) at [cf4cfdac](https://github.com/FiveTechSoft/weights/commit/cf4cfdac335471c02fce67255c74ce9a25639e76). Experimental Python tools, not released WSPLang opcodes. Integrated into main in [merge 76863dc](https://github.com/FiveTechSoft/weights/commit/76863dc8af5c59002c822e54d86c51e18b8e0115).

## What is MIR-1?

[Model Intervention Records](https://github.com/MIR-1-WSP/model-intervention-records) is an external standard for recording weight-space interventions: base checkpoint, claim, evidence, invariants, falsifier, evaluation harness, cost and lineage. MIR-1.1 Weight Patches (WPP 0.1) describes actual tensor edits and their inverse. MIR-1.2 adds evidence qualifiers. WSPLang is the compiler and native writer; MIR is the interchange format. Neither a valid record nor a patch hash proves semantic improvement.

## How it works

1. **Export:** replay a known native intervention and check the target fingerprint. Encode each disjoint changed coordinate as an absolute WPP set operation (tensor name, flattened row-major index, new value). Store the original values in an exact prior inverse.
2. **Import:** obtain the WPP JSON and independently trusted payload SHA-256, source directory fingerprint and expected target directory fingerprint. Verify base Safetensors hash, protected tensors, coordinate budget, index ordering, exact numeric representation and original bytes. No external code is executed.
3. **Apply:** lower the WPP operations into native descriptors using the existing repair_patch.export/PatchSession writer. Work on a private clone, not the original. Require the exact expected target fingerprint.
4. **Undo:** apply the prior values on another independent copy of the modified model. Require identical original Safetensors bytes and directory fingerprint, and verify that the source remained unchanged. Publish only after both gates pass.

For example, if an original coordinate has value 0.125 and WSPLang changes it to 0.5, the patch stores 0.5 in its forward set and 0.125 in its prior inverse. This is assignment of native values, not an approximate subtraction, a training step or a runtime adapter. Unchanged coordinates remain unchanged. The example is illustrative, not an actual neuron from the experiment.

## Verified experiment

| Measurement | Result |
|---|---|
| Model | Qwen2.5-0.5B, pinned revision 060db6499f32faf8b98477b0a26969ef7d8b9987 |
| Historical tasks A, B, NERAL, DORAN, SOREL | Base 0/300, programmed 300/300, canonical prompts only |
| Modified coordinates | 99,427 across 15 original native patches |
| Original native ZIP | 461,408 bytes |
| MIR export ZIP (including evidence) | 2,388,322 bytes |
| Standalone WPP JSON | 4,681,824 bytes |
| WPP-only apply and undo | Exact source, target and restored directory fingerprints |
| CPU apply + undo wall time | 8.692818046 s, excludes downloads |
| Source checkpoint | Unchanged |
| Focused tests | 23 passed |
| Branch runtime tests | 1,040 passed, 28 skipped, 214 subtests; 79% coverage |

Evidence: [five-skill run](https://github.com/FiveTechSoft/weights/actions/runs/46540047744), [MIR export](https://github.com/FiveTechSoft/weights/actions/runs/46566455051), [independent coordinate parity](https://github.com/FiveTechSoft/weights/actions/runs/46567033290), [WPP-only round trip](https://github.com/FiveTechSoft/weights/actions/runs/46567520433), [runtime tests](https://github.com/FiveTechSoft/weights/actions/runs/46567520410). The round trip received only patch.json and the base model, not the original native patch archive. Behavioral tests were not repeated during import; checkpoint identity was measured. Previous [format audit](https://github.com/FiveTechSoft/weights/actions/runs/46420341930) showed substantial failures on reformulations and 27 lost original prose hits out of 1,024 windows. The five skills are not general semantic abilities.

## Reproduce the verified round trip

The code is now available in main; use a fresh clone or worktree at the pinned tested revision for historical reproduction. Install the project dependencies and a compatible PyTorch build first (the CI pins are in the workflow). From the repository root, with GitHub CLI authenticated and enough space for checkpoint copies:

```sh
git fetch origin main
git checkout --detach cf4cfdac335471c02fce67255c74ce9a25639e76
python -m pip install -r requirements-dev.txt
gh run download 46566455051 -n mir1-native-five-draft -D mir-draft
hf download Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --include '*.safetensors' '*.json' '*.txt' --local-dir models/qwen-link
python -m engine.mir1_roundtrip --model models/qwen-link --patch mir-draft/patch.json --out mir-roundtrip --payload-sha d7707712e7bee4f244da4218e7f0a7310a5e314b28ed528cf8a28487e01fe082 --source-sha 584b7f1a6bceda4d1f8e5d8c0dd26832a74366e5ef4445598c784ea42884419a --target-sha 6348c602f0daf38bfbef821d4f749385868c20c1677aa7d8b2235e4476ac0c2c --budget 99427
```

The output directory must not exist. The result is a normal checkpoint in mir-roundtrip/model and a report.json. The inverse is checked internally; the restored temporary copy is discarded. The source remains intact. The linked Actions artifact expires; an unavailable artifact is a reproduction blocker, not permission to substitute another payload. The workflow at the pinned revision is the authoritative dependency and invocation reference.

## Limits and scientific integrity

- Supported subset: hash-pinned standalone WPP 0.1 sparse absolute set, exact prior, no dependencies, one Safetensors file, finite exactly representable BF16/F16/F32 values. No arbitrary remote registry, no GGUF or cross-architecture patch conversion. Hashes verify identity, not authorization or trust; obtain them independently.
- MIR draft record: C-01–C-06 and C-08–C-11 passed, C-07 failed because historical per-arm time and cost are missing. P-01–P-04 passed; P-05 was not run by the official validator for this Safetensors base. The WSPLang round trip is a separate executable proof, not a P-05 pass. C-03 contains locators that were not remotely checked by the validator. Historical aggregate falsifier is not independent behavioral replication.
- The imported modification is tied to a specific base checkpoint, tokenizer/config fingerprint and expected target. Copying numeric coordinates into a different architecture does not transfer knowledge. Plato's Imprint alignment/compilation experiments address that separate problem.
- The long-term goal is a library of small, reusable, reversible capabilities with measured scope, compatible base identity and provenance. Generalization and composition still require fresh behavioral tests.

[Back to research portal](https://fivetechsoft.github.io/weights/) · [Web explanation](https://fivetechsoft.github.io/weights/mir1.html) · [Roadmap](../roadmap.md).
