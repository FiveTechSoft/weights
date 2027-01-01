# Localisation, Composition and Compilation in NanoGPT

These three operations write float32 SafeTensors checkpoints that can be loaded with the repository's NanoGPT. Inference uses the saved model with its usual attention, MLP and output. The experiments were run on CPU on 28 November 2026.

| Operation | Result on held-out data |
| --- | --- |
| `repair_columns` | In a character model trained on Shakespeare, neuron 60 of the last MLP made it possible to correct the full stop after “Mr” in Austen. The base model got 0/122 right, the placebo 0/122 and the edited model 122/122. It kept 506/512 control successes. The edit changed 97 parameters. |
| `compose_verified` | It applied 24 patches in 12 groups. After each group it re-evaluated the previous successes and the control task individually. The last checkpoint preserved the 684 task successes and the 64 control successes. A test that undoes the first improvement during the second edit rejects the whole set. |
| `compile_parity` | It inferred 12 distinct rules from seven observations per rule and wrote their weights without a donor or gradients. On the remaining 57 combinations per rule, with the tokens in reverse order, the base obtained 342/684, the placebo 318/684 and the compiled model 684/684. |

The third test uses a structured six-bit vocabulary and a model prepared with free slots for instructions. The verified generalisation covers unseen combinations of those six bits. The text repair starts from a normally trained model. The user defines the failure through examples and the engine chooses where to intervene. The declared preservation margin for the repair was two percentage points.

Repair packages can also be exported and composed on top of pretrained checkpoints. [Editing and replay in Qwen and MiMo](pretrained_edits.md)

## Reproducing

From the repository root, install `requirements-dev.txt`. The Austen text used in the trial has SHA-256 `48e0522844402a86a3ea98f0947ba85ea54838db3c59022299298ed968a5a163`.

```sh
curl -fL https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/81db45c9c48c592f0b77f01fc59e677ad0a5634e/1342-0.txt -o /tmp/pg1342.txt
python lab/probes/verified_capabilities/run.py --out /tmp/wsp-acceptance --austen /tmp/pg1342.txt
```

The output folder must be new. It contains the `.wspl` programs, their inputs, the manifests, the models and the reports per operation. `--part symbolic` runs only compilation and composition. The plan records the previous failed tests, the splits and the criteria fixed before each measurement. [Experimental plan](../lab/probes/verified_capabilities/PLAN.md) · [Results by task and model fingerprints](../lab/probes/verified_capabilities/RESULTS.json)

## Using the operations

The `--model` argument accepts a checkpoint or a folder containing `model.safetensors`. The three steps accept `spec=<JSON>` and `out=<new folder>`. The program needs `budgets allow_write = true`. Relative paths start from the repository root. The input checkpoint keeps its weights. A failed behaviour test produces `report.json`, stops the program and returns a non-zero code. An integrity or write failure aborts publication.

```text
experiment compile_and_replay:
budgets:
    allow_write = true
steps:
    step compile_parity spec=/tmp/wsp-acceptance/parity.json out=/tmp/new-compiled
    step compose_verified spec=/tmp/new-compiled/bundle.json out=/tmp/new-replayed
```

Save the example in `/tmp/replay.wspl` and run it with the experiment's input model.

```sh
python -m engine.wsplang /tmp/replay.wspl --model /tmp/wsp-acceptance/symbolic-base.safetensors --run
```

**Repair.** Each example contains `ids` (context tokens) and `target` (next token). The JSON contains `discovery`, `heldout`, `preservation` and the tensor pattern `tensor`. For old checkpoints without metadata add `architecture` with `vocab`, `d`, `heads`, `layers`, `block`, `ff` and `bias`. The `ablate` method attenuates columns and `targeted` tries one direction per column obtained from the errors. `conditional` fits a sparse correction in the last MLP projection. `detector` selects one neuron of that MLP and fits its input, bias and output to activate the correction in similar contexts. These last two methods require a common discovery target and an independent `sealed_preservation` set. The detector requires an MLP with bias. The candidate must beat the base and the placebo by at least five points. `max_preservation_loss` accepts `0` to require preservation of all successes and is `0.02` by default.

**Composition.** The JSON contains `schema: 1`, the model SHA-256 in `source_sha256`, `preservation` examples and an ordered `groups` list. Each group has `name`, `patches`, `examples`, `min_accuracy` and `min_gain` over the base. The patches are the repository's `.weightpatch.json` files. The tensor hash before each change, the delta hash and the accumulated budgets are checked. At the end of each group, any loss of a previous success in the accepted tasks or of an original success in the controls rejects the result. `compile_parity` generates a portable example of this format.

**Compilation.** The model must declare `parity_layout` version 1. The JSON lists `skills` with their `slot`, `discovery` examples and `sealed` examples, as well as the global controls. The compiler solves the Boolean system and requires a unique solution. It checks that the held-out combinations are distinct even when the token order changes. It compares the reloaded new model against the base, a placebo of the same norm and removal of the new rule. It publishes `model.safetensors`, `patches/`, `bundle.json` and `report.json` when all the criteria are met.

## Negative results

Column ablation in Shakespeare corrected 7/128 errors versus 1/128 for the placebo. The difference of 4,69 points fell below the minimum of five. A specific direction corrected 34/381 in another split, versus 12/381 for the placebo, but lost 21/512 control successes. In Austen, the sparse linear correction was discarded during selection. The held-out Austen data were used to check the detector after selecting its neuron and its strength. These results measure concrete tasks in NanoGPT. Extension to other architectures and open language tasks remains pending.
