# Verified edits on pretrained decoders

`repair_columns` can produce a portable repair for NanoGPT or a local Hugging Face Qwen text decoder. `compile_affine_mod` installs a bounded two-input modular instruction into existing SwiGLU units of a pretrained decoder. Both publish a standard checkpoint, the patches and a behavioral report after reloading the edited weights.

## Reproduce the checkpoint experiments

Run the following from the repository root with the dependencies in `requirements.txt`. These snapshots need approximately 1 GB and 19 GB of weights respectively, plus space for model copies. The command-line runner defaults to CPU. The MiMo benchmark used the text path of the published multimodal Qwen3.5 checkpoint on Apple MPS.

```sh
hf download Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 \
  --include '*.safetensors' config.json generation_config.json tokenizer.json tokenizer_config.json \
  --local-dir models/qwen-acceptance
hf download XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B --revision 4ebd5043501b335f24e4968767f3995ab43e60a4 \
  --include '*.safetensors' '*.safetensors.index.json' config.json generation_config.json tokenizer.json tokenizer_config.json \
  --local-dir models/mimo-acceptance

runner=lab/probes/pretrained_edits/run.py
python "$runner" --case repair-a --model models/qwen-acceptance --out runs/qwen-a
python "$runner" --case repair-b --model models/qwen-acceptance --out runs/qwen-b
python "$runner" --case repair-a --model models/mimo-acceptance --out runs/mimo-a --device mps
python "$runner" --case neral --model models/qwen-acceptance --out runs/neral
python "$runner" --case compose --model models/qwen-acceptance --out runs/replay \
  --bundles runs/neral/result/bundle.json
python "$runner" --case compose --model models/qwen-acceptance --out runs/overlap \
  --bundles runs/qwen-a/result/bundle.json runs/qwen-b/result/bundle.json
```

The follow-up case `repair-c` learns the alloy grade in a different record format. Combine its bundle after repair A to reproduce a compatible overlap with the same answer token.

Each invocation uses a fresh output directory. The last command reproduces an expected rejection. Use `--case kelm` and `--case vesk` to reproduce the two rejected instruction experiments. Full grids, seeds, revisions, selection decisions and acceptance criteria are described in the [initial protocol](../lab/probes/pretrained_edits/PLAN.md), [Vesk protocol](../lab/probes/pretrained_edits/VESK.md) and [Neral protocol](../lab/probes/pretrained_edits/NERAL.md). Measured outcomes are in [RESULTS.json](../lab/probes/pretrained_edits/RESULTS.json).

## Measured outcomes

| Checkpoint and task | Reloaded candidate | Preservation | Verdict |
| --- | --- | --- | --- |
| NanoGPT Shakespeare, Austen punctuation repair | 122/122 and all 97 edited coordinates replayed bit-for-bit, including a bias | 506/512 original hits | Passed |
| Qwen2.5-0.5B, registry repairs A and B separately | 32/32 for each, base and placebo 0/32 | 14/14 original hits on 64 windows for each | Passed |
| MiMo-V2.6-Distill-Qwen-9B, registry repair A | 32/32, base and placebo 0/32 | 13/13 original hits on 64 windows | Passed |
| Qwen, Kelm | 5/18 novel, 36/36 familiar | 14/14 original hits on 64 windows | Rejected on novel pairs |
| Qwen, Vesk | 30/30 novel, 120/120 familiar | 9/11 original hits on 64 windows | Rejected on control loss |
| Qwen, Neral | 30/30 novel, 120/120 familiar | 54/56 original hits on 256 windows | Passed, identical checkpoint fingerprint on replay |

Repair A and the exploratory alloy-grade repair C each scored 0/32 on the other task in isolation. Their combination shared 2,685 coordinates, scored 64/64 and retained all 14 original prose hits. Both tasks requested the same one-token output in distinct contexts. Combining A and B, which requested different outputs, lost all 32 independently certified B hits. Combining A with Neral kept Neral's gains and lost all 32 earlier A hits. Both rejected combinations produced only a report.

## Using the language

```wspl
experiment native_rule:
budgets:
    allow_write = true
    max_modified_weights = 75000
steps:
    step compile_affine_mod spec="neral-spec.json" out="compiled"
    step compose_verified spec="compiled/bundle.json" out="replayed"
```

Pass the local model directory with `--model`. A Hugging Face repair spec uses `method: "native_gate"` and four nonempty arrays, `discovery`, `heldout`, `preservation` and `sealed_preservation`. Each row has an `ids` array of input token IDs and a single `target` next-token ID. The conditional repair learns one output for its discovery context. The prose controls contain the actual next tokens and include examples the original model gets right. An optional `device` selects the PyTorch device.

For a modular instruction, also pass an ordered `output_tokens` alphabet and a `familiar` evaluation split. Each task row carries `operands: [a,b]`. Discovery labels must identify a unique affine law using both operands modulo the alphabet size (3–8). The two evaluation splits must cover every unseen and familiar operand pair respectively, with fresh prompts. The compiler fits probes on discovery and screening data, selects low-impact units in the final native layer, and writes its gate, up and down projections. With `domain_gate: true`, the multiplicative branch also detects task contexts. Acceptance uses unrestricted greedy predictions, a matched random output-direction placebo, causal removal and disjoint preservation controls. Normal inference uses the reloaded model directly.

The Neral instruction used 25 existing units. It passed on five novel symbol pairs in six records per pair and on twenty familiar pairs in fresh records. The two single-operand baselines each scored 30/150. The result covers this five-symbol operation and prompt format. The experiments measure prose next-token retention on the recorded windows. Broader language preservation remains unmeasured.

## Moving and composing repairs

Copy `bundle.json` and its `patches/` directory together. The original checkpoint can reconstruct the repair. Version 2 coordinate descriptors address individual tensors, including one-dimensional biases. Their payloads contain sorted flattened indices and the before/after bytes in the native dtype. Both the original tensor and the payload are hash-checked. The public `apply_patch` operation accepts individual descriptors. Use `compose_verified` to replay a complete behavioral bundle.

Two independently exported bundles can be supplied in a recipe:

```json
{
  "schema": 2,
  "bundles": ["repair-a/bundle.json", "repair-b/bundle.json"],
  "overlap": "add"
}
```

Bundle paths resolve relative to the recipe. Each bundle is bound to the same base fingerprint. On a shared coordinate, `add` adds the independent displacement from that base to the current value and rounds to the native dtype. Use `reject` to refuse any physical overlap. After every group the engine reloads the checkpoint, tests all active tasks, checks previously certified hits and preservation, and records overlap. A failed behavioral gate publishes only `report.json` and exits unsuccessfully. A malformed artifact or exceeded write budget aborts without publishing an output. Existing version 1 column patches and parity bundles retain their original format.


## Portable patches with MIR-1 (experimental, 2026-12-01)

See [MIR-1 interoperability](mir1_interoperability.md) for the exact WPP-only apply/undo experiment, commands, hashes and limits. Merged PR #29 verified 99,427 coordinates on the pinned Qwen2.5-0.5B base. This does not establish cross-model transfer or general semantic skills.
