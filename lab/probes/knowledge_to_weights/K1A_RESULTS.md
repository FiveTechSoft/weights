# K1a — measured native pilot, 2026-12-02
Source: [workflow 46795557026](https://github.com/FiveTechSoft/weights/actions/runs/46795557026), job 143168674658, commit f32e2f1b8700c6f23469c0df22297c717ca25051. All four unit tests and three seed executions completed; runner explicitly exits zero for a scientific negative. Job success is not scientific success.

| Seed | Base direct / alt / retention | Ridge | Wrong | Random | Outer | Scientific gate |
|---|---|---|---|---|---|---|
|0|0/0/40|10/2/37|0/1/37|0/1/0|0/0/0|FAIL preservation|
|1|0/1/40|10/3/40|0/1/40|0/0/0|1/1/0|PASS|
|2|0/0/40|10/3/38|0/1/36|0/0/4|3/2/0|PASS|

Direct and alternative denominators 10 each; retention denominator 40. Native direct 30/30 versus base/wrong/random 0/30, outer 4/30. Alternative 8/30 vs base 1/30. Native retention 115/120, but seed0 37/40 <38/40. Overall K1A_NOT_SUPPORTED under all-seed gate. Cold checkpoints reproduced in-process scores exactly; only writer tensor changed; rollback exact (assertions in executed runner). No sealed scores. Source facts mapped to single characters, not language understanding; background stability is not factual preservation. No independent artifact archive audit yet (results from execution logs). No K2 promotion.

Full runtime suite on the same head: [46795556786](https://github.com/FiveTechSoft/weights/actions/runs/46795556786) 1049 passed, 5 failed, 28 skipped; all five failures in test_wsp_train.py exact nanoGPT parity. K0 head suite had passed. K1a unit test set global torch thread count without cleanup, a plausible test isolation regression; fix 18783eed66e274c0a54527d4153e03833d8fe9c7 restores it. Full CI confirmation required before merge. No changes to training implementation.

## Read-only K1a geometry diagnostic (prospective)
Do not retune or write new candidate weights. Reconstruct the frozen K1a patch and compare exact direct/alternative/retention counts to the above log on pinned CPU torch. Use the same three seeds, same prompts, no sealed data. Analyze:
- cosine of each alternative prompt key to its corresponding direct key vs best other direct key, top1 identity and signed margin; report all ten values and median. Compute fraction of each alternative key norm in direct key column span (SVD tolerance 1e-8 relative).
- Measure actual patch push Xk on direct and alternatives, cosine to desired residual for that prompt using frozen output row and base residual, relative residual error; score correct/incorrect alternatives separately. Diagnose representation mismatch vs residual readout mismatch, not causal proof.
- For background prompts measure change in base top1 margin and actual patch norm at last token, preserve/flip flag; report all, check whether losing margin explains flips (not proof of general factual preservation).
- Report direct-key rank, background rank and condition, patch norm and actual changed tensor. No gate change or search; stop if replay differs. Use findings to design a distinct bounded representation experiment only afterwards.
