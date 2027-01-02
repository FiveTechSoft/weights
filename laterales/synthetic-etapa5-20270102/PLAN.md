# WSP Synthetic Learner 1.0, stage 5 (2027-01-02)

Off-chain lateral; round 187 untouched (sin tocar cadena); nothing
queued (nada encolado); no commit and no push by this agent (sin
push; staging only, parent launches the push card). Antonio said
"siguiente?": stage 5 of the strategy, compile what was learned into
weights. Stage 4 (main a17ea35) learned three successive hard worlds
into one versioned memory with 100 % retention from the artifact;
the law still lived in Python tables. Stage 5 materialises the
consolidated artifacts (three worlds plus the revised world-1
version: four slots) into ONE weight set of a small neural network
whose forward pass is pure matrix algebra, and checks that the
weights alone — no table lookup in the inference path — keep the
sealed scores, compose softly through the weights, accept a sparse
reversible delta patch for the contradiction revision with
byte-exact rollback, and survive int8/int4 quantisation. Compilation
is not learning, declared: the organism learned in stages 2-4; this
stage only writes its knowledge into weight space, which is exactly
the WSPLang claim being tested.

## Piece
New module engine/synthetic_weights.py: compile_artifacts(artifacts)
-> WeightNet with embedding weights E[slot,ctx,symbol,code] (one-hot
rows for reliable symbols, zero rows for unreliable ones, so
abstention is a zero activation, not a Python branch on a list) and
bilinear weights T[slot,ctx,code_x,code_y,code_out] (+1 at the
learned cell, 0 elsewhere, all-zero row for unknown cells).
Forward: code vectors by embedding matvec, logits by bilinear
contraction, prediction = argmax with margin; abstain when the top
logit is below 0.5 (unknown cell or unreliable input gives exactly
zero logits). Composition is soft: the mid distribution
softmax(logits/temp) feeds the second bilinear contraction directly,
never decoded to a symbol or code in Python. Delta patch:
patch = revised slot weights minus original slot weights (sparse,
only changed entries stored), apply/rollback with SHA-256 byte-exact
verification, other slots byte-identical (zero interference).
Quantisation: int8 and int4 packed round-trip of all weights.
synthetic_eval.py gains run_weights_seed/run_weights reusing the
stage-4 cumulative sequence; canonical program
programs/synthetic_learner_04.wspl declares and guards the result;
tests extend tests/test_synthetic_learner.py. No new operations for
the language.

Sequence (designer-given, declared): learn the three worlds and the
world-1 revision exactly as stage 4, consolidate the four artifacts,
compile them into one weight set, then score every slot on its
sealed pairs and sealed composition triples through the weights-only
forward. Then the patch experiment: start from weights compiled with
the ORIGINAL world-1 artifact in slot 0, apply the sparse delta to
the revised slot, re-score (must recover), roll back (must be
byte-exact and score as original), and verify slots 1-3 weights are
byte-identical throughout. World/context/slot identity given as
tokens, as before. No dictionary, no rule, no donor weights, no
backpropagation: weights are written closed-form from the artifact.

## Gate declared before measuring (puerta, umbral numerico)
1. MCP validate_plan (kind=lateral) valid before measuring;
   validate_syntax PASS on the .wspl; round_status reported.
2. Twenty independent seeds. Weights-only forward, every seed and
   every slot (worlds 1-original, 1-revised, 2, 3): sealed ctx0 and
   ctx1 >= 85 % and sealed composition >= 75 % (the stage-3/4
   lines), and within 1 point of the same artifact scored through
   tables (materialisation loses nothing). Held-out only
   (retenido OOD): sealed pairs/triples never lived.
3. Patch: applying the sparse delta recovers revised world-1
   ctx1 >= 85 %; rollback restores the exact SHA-256 of the
   pre-patch weights and the original scores; slots 1-3 weight
   bytes identical before/after patch and rollback (interference
   exactly 0). Patch stored bytes < 25 % of the full weight bytes.
4. Quantisation: int8 round-trip keeps every slot within 1 point of
   float weights; int4 packed likewise (weights are 0/1 and patch
   entries -1/0/+1, so this must be near-exact; reported honestly).
5. Controls (controles, brazos): zero weights (constante / no
   learning), shuffled weights (control revuelto: output axis
   permuted), placebo delta of equal norm applied to slot 0, and
   memorization of concrete examples — all <= 20 % sealed
   composition. Complete weights beat every control by >= 60
   points.
6. Presupuesto de bytes a igual coste: bytes counted at equal cost: float32 weight bytes, int8
   bytes, int4 packed bytes, sparse patch bytes, artifact nibble
   bytes and concrete experience bytes all reported; no byte gate
   is claimed for dense weights (they are expected to cost more
   than the nibble artifact — that is a declared limit, measured,
   not hidden). Checkpoint: results.json written before the
   verdict (veredicto). Secondary metric (metrica secundaria):
   abstentions, margin distribution, patch sparsity, agreement
   between weights-forward and table-forward predictions.
7. Unit tests green; staging SHA-256 verified, excluding
   data/nanowsp_key.npz and workflows.

## Controls, risks, stop rule (riesgos, parada)
- Arms (brazos): complete weights, zero, shuffled (revuelto),
  placebo equal-norm delta, memorization, int8, int4, patched,
  rolled back. Baseline constant floor 1/16 reported.
- Provenance: world generator, tokens, consolidation and the
  bilinear architecture are designer-given and declared; aliases,
  codes, laws, exceptions and the revision were discovered from
  experiences in stages 2-4. The bilinear tensor is functionally
  the learned table materialised as weights — exact by construction
  at full rank; what is tested is that inference, soft composition,
  patching, rollback and quantisation all work in weight space with
  zero interference, not that a smaller network could compress it.
  Low-rank compression of the tensor is a later candidate, not
  claimed here.
- Risks: still a synthetic miniature with exact concept structure,
  not open language, not an LLM, no general skill without donor
  demonstrated; dense float weights cost far more bytes than the
  nibble artifact; the .wspl declares and guards, the writing of
  weights lives in synthetic_weights.py (Python + numpy), declared
  honestly. WSPLang surface: what is .wspl/weights vs Python
  harness stated in the report.
- Stop rule (parada): if it does not cross, negative verdict,
  honest; return to the last positive, change one thing under a new
  gate declared first, repeat. The gate never moves. Nothing
  queued.
- MCP used for real work (validate_plan, round_status,
  validate_syntax) and improved if use reveals a fault, with tests,
  inside the staging.

Bytes counted at equal cost: weights float32/int8/int4, patch,
artifact, experiences. Checkpoint: results.json before verdict.
Secondary metric: abstentions, margins, sparsity, agreement.
Description that travels is the weight set (or its int4 packing)
plus the sparse patch; the materialised artifact is results.json
plus the compiled weights hash. Clock cost is negligible.
