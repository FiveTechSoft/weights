# WSP Synthetic Learner 1.0, stage 3 (2027-01-02)

Off-chain lateral; round 187 untouched; nothing queued; no commit and
no push by this agent (staging only, parent launches the push card).
Antonio said "Siguiente?": stage 3 of the strategy, hard learning.
Stage 2 (main 0c5be67) learned an exact-alias world; stage 3 removes
the easy conditions: partial aliases, ambiguity, context-dependent
meanings, exceptions, more noise and a distribution change the
organism is not warned about. No new operations for the language;
the organism modules grow only where the hard world demands it.

## Piece
Extend the stage-2 modules in engine/: synthetic_world.py gains a
hard world (make_hard_world), symbol_discovery.py gains
context-dependent codes with cross-context alignment,
rule_induction.py gains a context-code inducer with drift detection
and vote decay, hypothesis_engine.py gains vote decay,
synthetic_eval.py gains the hard battery and controls. Canonical
program programs/synthetic_learner_02.wspl declares and guards the
result. Tests extend tests/test_synthetic_learner.py.

Hard world (designer-given, declared): 64 unknown symbols, 16 hidden
concepts, two contexts whose hidden operations differ per seed from
a family the learner is NOT told, 10% contradictory noise, positive,
negative and contradictory experiences, half of all pairs sealed,
compositions never presented during learning. Hard conditions:
(1) partial aliases: alias frequency is skewed and some symbols only
ever appear in one input role per context; (2) polysemy: 8 symbols
mean a different concept in context 1 than in context 0, unannounced;
(3) ambiguity: 4 homonym symbols mean one of two concepts at random
on each appearance, never used as result symbols; (4) exceptions:
about 5% of concept-pair cells per context break the hidden law with
a fixed exceptional result; (5) distribution change: after phase A,
the context-1 law silently changes to a different hidden operation
and the organism receives phase-B experiences from training pairs
only, never from sealed pairs. The result of an experience is itself
a symbol, so composition chains in the learner's own discovered code
space. The learner is given only generic mechanisms: compare, group
interchangeable-in-context (now per context), align code spaces by
symbol overlap, vote with confidence, measure per-symbol reliability
and abstain on unreliable symbols, detect drift by prediction error
and decay stale votes. No dictionary, no rule, no donor weights, no
backpropagation.

## Gate declared before measuring
1. MCP validate_plan (kind=lateral) valid before measuring;
   round_status consistent; validate_syntax PASS on the .wspl.
2. Twenty independent seeds. Complete learner, every seed: sealed
   pair accuracy >= 85 % in each context on clean pairs (no homonym
   involved), sealed composition accuracy >= 75 % on clean triples
   never lived, clean-symbol code purity >= 95 % in each context,
   polysemy-subset sealed accuracy >= 80 %, and the complete learner
   beats the stage-2 global-code ablation by >= 20 points on that
   polysemy subset (context codes must earn their keep).
3. Ambiguity honesty: on sealed pairs involving a homonym, the
   organism abstains or reports low confidence in >= 50 % of cases
   instead of inventing certainty.
4. Distribution change: after the silent context-1 law change and
   phase-B experiences, context-1 sealed accuracy recovers to
   >= 85 %, while context-0 sealed accuracy retains >= 90 % of its
   phase-A value (adaptation without destructive forgetting). The
   pre-adaptation drop is reported, not gated.
5. Six configurations where they apply: A complete, B no learning,
   C memorization of concrete examples, D shuffled experiences,
   E symbols provided (dictionary given, dependency ceiling),
   F complete from zero (fresh, nothing inherited). Controls B, C
   and D <= 20 % on sealed composition; complete beats
   constant/memorization by >= 60 points; E reported as the
   dependency ceiling, F must match A (from zero, no donor).
6. Bytes: learned artifact < 25 % of concrete experience bytes at
   equal cost, both counted. False conclusions and abstentions
   reported per seed.
7. Held-out only: sealed pairs and triples never lived, phase-B
   training never touches sealed pairs; results.json recountable;
   unit tests green; staging SHA-256 verified, excluding
   data/nanowsp_key.npz and workflows.

## Controls, risks, stop rule
- Arms: complete, no-learning, concrete memorization, shuffled,
  symbols-provided, from-zero, plus the stage-2 global-code ablation
  as the mechanism control. Baseline concrete memorization; shuffled
  and constant floors reported.
- Provenance: world generator, context tokens, the generic
  interchangeability bias, reliability abstention and drift decay are
  designer-given and declared; aliases, per-context codes, both
  context laws, exceptions and composition are discovered from
  experiences. Compilation is not learning, declared in the report.
- Risks: still a synthetic miniature with exact concept structure
  under the hard conditions, not open language, not an LLM; homonyms
  are excluded from result symbols by construction; the drift is a
  whole-law change in one context, not gradual semantic drift. The
  law lives in the Python modules; the .wspl declares and guards,
  writes no weights, until a weight-space form exists (stage 5).
- Stop rule: if it does not cross, negative verdict, honest; return
  to the last positive, change one thing under a new gate declared
  first, repeat. The gate never moves. Nothing queued.
- MCP used for real work (validate_plan, round_status,
  validate_syntax) and improved if use reveals a fault, with tests,
  inside the staging. WSPLang surface declared honestly: what is
  .wspl/weights and what is Python harness.

Bytes counted at equal cost: artifact bytes vs concrete experience
bytes. Checkpoint: results.json written as checkpoint before the
verdict. Secondary metric: code purity, polysemy-subset accuracy,
homonym abstention, pre/post drift accuracy, false conclusions,
abstention rate. Description that travels is the per-context code
assignment plus both context tables; the materialised artifact is
results.json plus the compiled JSON. Clock cost is negligible;
experience cost is the lived episodes, counted. Floor: no-learning
and shuffled arms reported.

## Return and correction v2 (declared before measuring v2)
V1 verdict NEGATIVE honest on seed 0 (probe before the full battery):
sealed ctx0 97.4 %, ctx1 51.1 %, composition 58.8 %, purity ctx1
75 %, homonym honesty 100 %, drift detected but recovery 32.1 %.
Diagnosis: role-restricted symbols bridge two concepts in context 1:
under a law like 2a+b, concepts differing by 8 are indistinguishable
in the first role, and a symbol only ever seen in that role merges
both concept groups. One change only: per-context discovery also
compares interchangeability in the result role (which lived pairs
produce the symbol), and every observed side must agree before
merging. Same gate as v1.

## Return and correction v3 (declared before measuring v3)
V2 verdict NEGATIVE honest on seed 0: codes 58, sealed ctx0 4.8 %,
ctx1 2.8 %: the result-role Jaccard similarity lives on a lower
scale (aliases median about 0.22, different concepts at most 0.044
across seeds 0-2) and the shared 0.28 threshold blocked every merge.
One change only: the result side gets its own threshold, 0.08,
between the two distributions. Same gate as v1/v2.

## Return and correction v4 (declared before measuring v4)
V3 verdict NEGATIVE honest on the full battery: 15 of 20 seeds cross
every gate line; seeds 2, 10, 11, 17 and 18 fail (sealed as low as
74.4 %, composition 64.9 %). Diagnosis: a homonym bridges its two
concepts through union-find transitivity - its mixed profile is
similar to both concept groups, and merging it with each merges the
groups with each other, although the groups strongly contradict each
other. One change only: a group merge is blocked when any cross pair
strongly contradicts (an observed side below half its threshold),
and candidate merges are tried strongest-similarity first. Same gate
as v1-v3.
