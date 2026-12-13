# FRT-1 — functional logical transfer (proposed, not executed)

Donor Qwen3.5-0.8B; recipient TinyLlama-1.1B. Freeze checkpoint hashes before execution. Use binary truth evaluation of propositional expressions, with balanced true/false labels and disjoint expression trees across discovery and acceptance. Verify answer labels are single tokens in both tokenizers.

Donor intervention: compare ordinary prompt with a fixed explicit truth-table reasoning instruction, measuring correct-minus-incorrect answer logit changes on identical expressions. This is a prompt-induced teacher response, not donor weight transplantation. Require positive mean heldout donor margin change and at least 5 percentage points accuracy improvement before recipient fitting.

Recipient: use fixed seeded orthonormal rank-one directions in one MLP output matrix, central differences, and existing constrained response compiler. Separate discovery and preservation observations. Four arms: base, donor response, shuffled response, constant positive response. Match realized weight Frobenius norms after dtype conversion within 1%; otherwise reject. No inference-time intervention.

Proposed acceptance: 200 sealed logical expressions; donor arm >=190/200, >=20 percentage points above base, >=10 points above each edited control, paired exact McNemar p<0.05 against each edited control (Holm correction), and <=2 percentage points arithmetic preservation loss on 200 separate items. Reload checkpoint and reproduce predictions. Report all arms and failures.

Before execution freeze exact generators, split seeds, tensor, rank, epsilon, ridge, norm cap, model revisions and evaluation harness in a reviewed manifest. No tuning on sealed data. No local agent dispatch authorized by this document.
