# WSP Synthetic Learner 1.0, stage 2 (2027-01-02)

Off-chain lateral; round 187 untouched; nothing queued; no commit and
no push by this agent (staging only, parent launches the push card).
Antonio ordered the strategy implemented: stop widening WSPLang with
isolated experiments and concentrate on one synthetic organism that
learns a complete synthetic world by itself, discovers its rules and
generalizes to situations never seen. Stage 2 complete: the eight
modules, the canonical program and the blind evaluation battery.

## Piece
Implement in engine/: synthetic_world.py (reproducible worlds and
experiences), symbol_discovery.py (symbols, aliases, equivalences),
rule_induction.py (formulate and infer rules), hypothesis_engine.py
(alternative hypotheses and confidence), compositional_reasoner.py
(apply rules to new situations), knowledge_memory.py (consolidate
without destroying the previous), synthetic_eval.py (independent
evaluation and controls) and synthetic_compile.py (learned knowledge
to a WSP artifact). Canonical program
programs/synthetic_learner_01.wspl declares and guards the result.
Tests in tests/test_synthetic_learner.py.

World (designer-given, declared): 64 unknown symbols, 16 hidden
concepts with 4 aliases each, two contexts whose hidden operations
differ per seed from a family the learner is NOT told, 5% noise,
positive, negative and contradictory experiences, half of all pairs
sealed, compositions never presented during learning. The result of
an experience is itself a symbol (an alias of the result concept), so
composition chains in the learner's own discovered code space with no
shared-label interface given. The learner is given only generic
mechanisms: compare, group interchangeable-in-context, vote with
confidence, abstain. No dictionary, no rule, no donor weights, no
backpropagation.

## Gate declared before measuring
1. MCP validate_plan (kind=lateral) valid before measuring;
   round_status consistent; validate_syntax PASS on the .wspl.
2. Twenty independent seeds. Complete learner, every seed: sealed
   pair accuracy >= 90 % in each context, sealed composition
   accuracy >= 80 % on triples never lived, codes discovered 16/16,
   retention of the first world after learning a second >= 90 % of
   its sealed accuracy (no destructive forgetting).
3. Six configurations: A complete, B no learning, C memorization of
   concrete examples, D shuffled experiences, E symbols provided
   (dictionary given), F complete from zero (fresh, nothing
   inherited). Controls B, C and D <= 20 % on sealed composition;
   complete beats constant/memorization by >= 60 points; E reported
   as the dependency ceiling, F must match A (from zero, no donor).
4. Bytes: learned artifact < 25 % of concrete experience bytes at
   equal cost, both counted. False conclusions and abstentions
   reported per seed.
5. Held-out only: sealed pairs and triples never lived; results.json
   recountable; unit tests green; staging SHA-256 verified,
   excluding data/nanowsp_key.npz and workflows.

## Controls, risks, stop rule
- Arms: complete, no-learning, concrete memorization, shuffled,
  symbols-provided, from-zero. Baseline concrete memorization;
  shuffled and constant floors reported.
- Provenance: world generator, context tokens and the generic
  interchangeability bias are designer-given and declared; aliases,
  codes, both context laws and composition are discovered from
  experiences. Compilation is not learning, declared in the report.
- Risks: alias-exact miniature, not open language, not an LLM;
  context meanings are tokens, partial/contextual aliases and
  distribution change are stage 3, not claimed here. The law lives
  in the Python modules; the .wspl declares and guards, writes no
  weights, until a weight-space form exists (stage 5).
- Stop rule: if it does not cross, negative verdict, honest; return
  to the last positive, change one thing under a new gate declared
  first, repeat. The gate never moves. Nothing queued.
- MCP used for real work (validate_plan, round_status,
  validate_syntax) and improved if use reveals a fault, with tests,
  inside the staging. WSPLang surface declared honestly: what is
  .wspl/weights and what is Python harness.

Bytes counted at equal cost: artifact bytes vs concrete experience
bytes. Checkpoint: results.json written as checkpoint before the
verdict. Secondary metric: codes discovered vs true codes, false
conclusions, abstention rate. Description that travels is the code
assignment plus both context tables; the materialised artifact is
results.json plus the compiled JSON. Clock cost is negligible;
experience cost is the lived episodes, counted. Floor: no-learning
and shuffled arms reported.

## Return and correction v2 (declared before measuring v2)
V1 verdict NEGATIVE honest: sealed 98.8-100 %, composition
99.4-100 %, controls at floor, bytes 304 vs 69,604; but seed 14
over-splits codes 17 vs 16, under the codes gate. One change only:
symbol-discovery merge threshold 0.35 -> 0.28. Same gate as v1.

## Return and correction v3 (declared before measuring v3)
V2 verdict NEGATIVE honest: identical figures, seed 14 still 17
codes. Diagnosis: the split symbol shares only 19 column keys with
each alias, under the minimum-common 20 guard, so similarity read 0.
One change only: minimum common keys 20 -> 12. Same gate as v1/v2.
