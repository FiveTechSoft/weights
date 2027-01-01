# Local logic test for MiMo

Runner: `rig/logic_probe.py`. It requires no additional libraries and does not download datasets.

## What it measures
120 synthetic propositional/Horn logic problems with facts and universal rules. The program computes the logical closure by forward chaining and asks whether a conclusion follows necessarily. There are 60 YES answers and 60 NO. Each case changes the order, names and surface wording of the facts/rules.

This measures a specific ability: applying rules and not asserting unproven conclusions. It is not a complete measure of formal logic, common sense or general reasoning.

## Running it on the PC
With the original MiMo llama.cpp server active on port 8090:

```powershell
python -m py_compile rig\\logic_probe.py
python rig\\logic_probe.py --selftest
python rig\\logic_probe.py --endpoint http://127.0.0.1:8090/v1/chat/completions --model mimo --n 120 --temperature 0 --parallel 1 --out rig_runs/logic-mimo-orig.json
```

The selftest must end with `selftest: OK`. The full run saves individual answers, errors, configuration and the set hash in `rig_runs/logic-mimo-orig.json`.

## Reading the result
- Overall accuracy: percentage of correct YES/NO answers.
- Also compare YES hits against NO hits: a bias toward always answering one option must not look like reasoning.
- Server errors are excluded from the denominator and reported separately.
- Do not edit weights based on this test. First keep the baseline and analyse the specific failures.

