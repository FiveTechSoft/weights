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

## v1 closure and independent protocol v2 (2026-12-08)

Run [48042208343](https://github.com/FiveTechSoft/weights/actions/runs/48042208343), artifact 16161446687: strict result ROUTER_NOT_SUPPORTED, 0/200 both arms, 0/100 addition. All 8,100 router unit checks passed. Downloaded archive and verified records SHA256 ea3c68d228e95fcf7903d6d9192b6426330802bf8ebda93b5d3a011272041ad7. No strict integer-only outputs; 318/600 arm records did not reach EOS (counts include reused addition controls). Descriptive retrospective check of only EOS-terminated outputs ending with a number (not the preregistered judge): two-digit original 0/100, direct 74/100; three-digit 0/100 vs 5/100; addition 30/100 both. These are not promotion evidence: truncated original answers cannot be certified, and a final number can be an operand. Preserve v1 code, raw records, report and verdict.

v2 is a separate protocol (semantic_routing_v2.py). Use the same frozen T5B/T5D user instruction and assistant numeric cue ("The answer is "), greedy full-prefix argmax, 8 token cap and EOG or numeric delimiter; full integer (optional period) required. No gold answer is prefilled. Admission: 19/20 copy tasks (401..420) before arithmetic; require at least 95/100 parseable results in each of the six group/arm cells. Otherwise FORMAT_NOT_ADMITTED. New seed 20261209, 300 unique operand pairs disjoint from v1, not asserted disjoint from older T5 cohorts. All original behavioral gates unchanged. Record prompt and generation token IDs and explicit stop. No selection, sweep or post-run adjustment. This is a practical external router baseline only, not a native edit.

The runtime workflow in v1 separately failed 2 tests due to absent data/nanowsp_key.npz (1383 passed, 28 skipped); unrelated file outside scope of this PR, not silenced. Do not merge until main compatibility and tests are verified.
