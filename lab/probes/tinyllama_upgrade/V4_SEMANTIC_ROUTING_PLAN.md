# TinyLlama-WSP v4: bounded semantic routing baseline

T5D completed (run 47404627807) with NOT_SUPPORTED: original 6/64, native 8/64, wrong 5/64, matched random 6/64, direct wording 56/64. Do not sweep that native interface. T5C establishes a causal attention-output oracle, not autonomous reasoning transfer.

This separate practical baseline tests a deterministic full-message router for a narrowly defined subtraction phrasing. It only swaps textual operand positions into the equivalent direct question; it never calculates the answer. No weights, hooks, gradients or donor. Not a native WSP capability, not a v4 checkpoint. All unmatched requests are unchanged.

Before running: seed 20261208, 100 positive two-digit subtraction pairs, 100 positive three-digit subtraction pairs, 100 addition controls, no repeated unordered operand pairs within the cohort. Two-digit cases may overlap prior developmental experiments: do not call this sealed external evaluation. Three-digit cases test a new width. The strict integer-only instruction differs from T5B/T5D; therefore not a direct replication of their scores. Each changed question receives one greedy completion per arm, 16-token limit, EOS required and full integer answer required. Controls share identical inputs/results (not independent repeated generations). Publish all prompts, token IDs, answers, and hashes. No threshold tuning after seeing outputs.

Admission: target gain >=20 net correct out of 200, paired exact McNemar p<.05, >=98% retention of baseline-correct targets, no decrease in either width, exact control passthrough. If rejected, no promotion. CPU CI tests pinned original TinyLlama; local v3 must be evaluated separately, and broad factual/JSON/reasoning controls must pass before any deployment. No claim about native weight editing.

Commands:
```
python -m lab.probes.tinyllama_upgrade.semantic_routing --self-test
python -m lab.probes.tinyllama_upgrade.semantic_routing --model models/tinyllama_wsp_v3 --device cuda:0 --out lab/runs/tinyllama-v4-routing
```

Future native work: identify how equivalent forms alter attention Q/K routing before attempting a new bounded intervention; require an answer-blind causal oracle and an independent 200-case gate >=95% accuracy with <=2pp arithmetic preservation loss. Do not initiate another native edit merely because the router works.
