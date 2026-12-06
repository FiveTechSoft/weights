# Local alignment v2 — independent concepts and stronger null

Status: proposed protocol, not yet implemented or executed; local authorization required. V1 remains NOT_SUPPORTED, with 29/32 heldout anchor retrieval, 13/16 transported, 10/16 shuffled and 8/16 projected native. Do not select rank/layers/seed on v1 test scores.

## Hypothesis
A donor-only semantic contrast in aligned coordinates transfers to a recipient on fresh concepts more accurately than shuffled anchor correspondences, with a meaningful native comparator.

## Fixed design
- Same locally fingerprinted Qwen3.5-0.8B and TinyLlama-1.1B, layers 12 and 11, rank 32, no gradients or model edits. Reject checkpoint fingerprint mismatch against v1.
- Fresh neutral anchors: 128 fit sentences and 64 heldout sentences with both subject and predicate families disjoint. No semantic task examples in the alignment fit.
- Three fresh contrasts: fruit vs vehicle, musical instrument vs furniture, body of water vs building. For each, 16 donor training pairs and 24 unseen test pairs; disjoint entities, two unseen paraphrase templates per heldout pair. Freeze all text, pair membership and order before executing.
- Fit centered PCA and RMS normalization separately, then orthogonal Procrustes on aligned fit anchors. Extract donor contrast only from donor labels. Compare source full-space and projected probes, transported probe, target projected and full-space native probes. The target-native probes alone may use target labels.
- Exactly 199 deterministic shuffled anchor alignments (seeds 2026120601 through 2026120799), with the same bases, source contrast, target states, and no selection. Report the full empirical null histogram and finite-sample exceedance fraction (1 + number >= observed)/(1 + 199).
- For each entity pair average the two template margins first and score one binary outcome (strictly positive is correct, ties fail). Publish per-concept counts and aggregate paired contingency tables comparing transported vs each native comparator, without activations or model contents.
- Predeclared criteria: heldout retrieval >=32/64 and above the 95th percentile of the shuffled null; each concept donor projected and target full-space native >=18/24; aggregate transported >=54/72 and >= each concept 16/24; aggregate shuffled empirical exceedance <=0.05; transported exceeds median shuffled count by >=12/72. All conditions required. A failed native comparator makes the diagnostic inconclusive for that concept, not evidence that the recipient lacks the concept.
- Fixed compute bound, no network download, no remote code, no checkpoint write. Exact cohort and implementation must be reviewed, tested and explicitly authorized locally. Do not dispatch via the existing v1 alignment task.

## Interpretation
This is a fresh readout-only diagnostic, not replication of Plato's Probe and not proof of causal skill transfer. If it passes, the next independently authorized experiment should compare signed interventions against matched-norm controls using heldout behavioral answers. Persistent weight compilation is a separate subsequent gate.
