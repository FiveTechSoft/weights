# K2W K0 — controlled corpus compiler

See [PLAN.md](PLAN.md) for the overall research plan. K0 is an isolated CPU fixture,
not a new neural model, a WTable-LM reproduction, or a native WSPLang operation.

From repository root, Python 3.10+ standard library only:

    python -m unittest discover -s tests -p test_k2w_k0.py -v
    python -m lab.probes.knowledge_to_weights.run --seed 0 --output k2w-evidence/seed0

Use a new output directory. The report is explicitly external structured lookup
only. Its query metadata already contains parsed subject/relation; it does not
test natural-language interpretation. There are 100 source facts, 100 direct,
100 paraphrase, 100 inverse, 50 two-hop, and 100 unknown development queries.
The sealed templates are constructed separately and never scored by the runner.
They share facts with development; disjoint template strings alone are not a
sealed generalization claim. K2 must freeze new calibration/sealed cohorts and
100 distinct two-hop evaluation cases before any native evaluation.

Grammar: lowercase ASCII identifiers, relations connects/owns, one assertion per
line with a final period. Both relations are deliberately functional/injective.
This is not arbitrary text extraction. Counts include prior assertion events;
active triples are separate and have source line provenance. Default conflicts
reject; explicit replace removes the previous inverse key; reverse collisions
always reject. Exact duplicate assertions are recorded. Canonical JSON hashes
and event replay check integrity, not external authenticity.

This implementation is original and imports no upstream WTable code. K1 must
inspect NanoWSP primitives and freeze writer dimensions, calibration keys and
controls before use. No gradients, model parameters, GPU or downloads used by K0.
