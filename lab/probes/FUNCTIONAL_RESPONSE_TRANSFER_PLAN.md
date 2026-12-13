# Functional response transfer — exploratory protocol
V2 failed all five gates. Do not tune against V2 or promote its directions.
Hypothesis: shared observable response coordinates can support transfer without a shared hidden-state geometry.
Use identical fresh multiple-choice prompts with verified single-token answer labels in both tokenizers. Measure correct-vs-incorrect logit margins, not hidden-state distances.
Discovery: on a fresh donor cohort, measure a specified causal intervention versus donor base; require positive heldout donor effect before attempting transfer. On recipient discovery prompts, estimate a response matrix by central finite differences along fixed seeded low-rank weight directions. Use independent preservation prompts to estimate a second response matrix.
Fit coefficients by ridge least squares in the nullspace of the preservation response matrix, targeting donor margin changes. No gradients. This is data-assisted recipient fitting, not direct donor weight transplantation.
Compare recipient base, donor-response target, shuffled donor-response target, and recipient-only constant positive-margin target, with matched edit norm and identical discovery budget. The latter is necessary to distinguish donor information from generic recipient optimization.
Before any real run freeze task, exact cohorts, layer, directions, epsilon, ridge, norm cap and numerical acceptance thresholds in a separate reviewed manifest. Do not reuse V2 acceptance examples. Evaluate heldout behavior, preservation, and checkpoint reload; report all arms, including failures.
Initial implementation is an algebra-only solver. Synthetic success does not establish real model transfer. No local agent changes, dispatch, downloads or model edits authorized by this protocol.
