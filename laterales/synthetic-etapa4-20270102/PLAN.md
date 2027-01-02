# WSP Synthetic Learner 1.0, stage 4 (2027-01-02)

Off-chain lateral; round 187 untouched; nothing queued; no commit and
no push by this agent (staging only, parent launches the push card).
Antonio said "siguiente?": stage 4 of the strategy, cumulative
learning. Stage 3 (main 791074d) learned one hard world and adapted
to a silent law change; stage 4 teaches several worlds successively
to one organism and checks it keeps every earlier world, identifies
contradictions, and revises hypotheses without destructive
forgetting. No new operations for the language; the organism modules
grow only where cumulative learning demands it.

## Piece
Extend the stage-3 modules in engine/: synthetic_world.py gains a
cumulative sequence of three successive hard worlds (same 64-symbol
surface, different hidden alias maps, laws, polysemy, homonyms and
exceptions per world, so later worlds genuinely interfere with
earlier ones if knowledge is merged naively), knowledge_memory.py
gains versioned recall and a contradiction log with detail,
rule_induction.py gains a table inducer rebuilt from a consolidated
artifact alone (recall must work from the artifact, not from a live
object kept in RAM), hypothesis_engine.py gains revision counting
when new evidence flips a leading hypothesis, synthetic_eval.py
gains the cumulative battery and controls. Canonical program
programs/synthetic_learner_03.wspl declares and guards the result.
Tests extend tests/test_synthetic_learner.py.

Sequence (designer-given, declared): one organism lives three hard
worlds in succession (world seeds offset per seed), each with its
own hidden dictionary and laws over the same symbol surface. After
learning each world it consolidates an artifact (per-context codes
plus tables) into one KnowledgeMemory. After every stage, every
world learned so far is re-measured on its sealed pairs and sealed
compositions, rebuilt from the recalled artifact alone. Then a
contradiction phase: world 1's context-1 law changes in silence
(the stage-3 drift), the organism receives phase-B experiences from
training pairs only, adapts, and consolidates the revised artifact
under the same world id. Memory must record the contradiction, keep
both versions, serve the revised one as current, and still recall
the original version intact; worlds 2 and 3 must be untouched.
Generic mechanisms given: consolidate per world, version, detect
contradiction by artifact difference, detect drift by prediction
error and decay stale votes (stage 3), count hypothesis revisions.
No dictionary, no rule, no donor weights, no backpropagation.
World identity is given as a token (declared limit: the organism is
told which world it is in, as it was told the context in stage 3;
discovering world boundaries unannounced is not claimed).

## Gate declared before measuring
1. MCP validate_plan (kind=lateral) valid before measuring;
   round_status consistent; validate_syntax PASS on the .wspl.
2. Twenty independent seeds. Cumulative learner, every seed: each
   of the three worlds, when first learned, crosses the stage-3
   lines (sealed >= 85 % in each context, sealed composition
   >= 75 %); after learning all three, every world recalled from
   its artifact alone retains >= 90 % of its initial sealed
   composition and stays >= 75 % absolute (no destructive
   forgetting across successive worlds).
3. Contradiction and revision: after the silent world-1 law change
   and phase-B experiences, the revised artifact recovers world-1
   context-1 sealed >= 85 % and retains context-0 >= 90 % of its
   initial value; memory records exactly the contradiction for
   world 1, keeps 2 versions of world 1, current recall is the
   revised artifact, version-0 recall still scores >= 90 % of
   world 1's initial composition under the original law, and
   worlds 2 and 3 recalled scores are unchanged by the revision.
   Hypothesis revisions are counted and > 0 in the changed context
   and 0 in the unchanged context (revision is surgical, not a
   reset).
4. Mechanism controls: a single-slot memory ablation (only the
   latest world kept) loses worlds 1 and 2 (recalled composition
   at the no-learning floor <= 20 %); an overwrite ablation (no
   versions kept) loses the original world-1 version. The complete
   memory beats the single-slot ablation by >= 60 points on
   retained world-1 composition.
5. Six configurations where they apply on the final world:
   A complete, B no learning, C memorization of concrete examples,
   D shuffled experiences, E symbols provided (dependency ceiling),
   F complete from zero. Controls B, C and D <= 20 % on sealed
   composition; F must match the fresh-learned final world.
6. Bytes: total consolidated artifacts (all worlds, both world-1
   versions) < 25 % of total concrete experience bytes at equal
   cost, both counted. False conclusions and abstentions reported.
7. Held-out only: sealed pairs and triples never lived, phase-B
   training never touches sealed pairs; results.json recountable;
   unit tests green; staging SHA-256 verified, excluding
   data/nanowsp_key.npz and workflows.

## Controls, risks, stop rule
- Arms: complete cumulative memory, single-slot ablation, overwrite
  ablation, plus B/C/D/E/F on the final world. Baseline concrete
  memorization; shuffled and constant floors reported.
- Provenance: world generator, world and context tokens, the
  generic interchangeability bias, consolidation, versioning and
  drift decay are designer-given and declared; aliases, per-context
  codes, laws, exceptions, composition and the contradiction
  itself are discovered from experiences. Compilation is not
  learning, declared in the report.
- Risks: still a synthetic miniature with exact concept structure,
  not open language, not an LLM; world identity is given, so
  retention is consolidation discipline, not unannounced boundary
  discovery; worlds share the symbol surface but not meanings, so
  no positive transfer is claimed. The law lives in the Python
  modules; the .wspl declares and guards, writes no weights, until
  a weight-space form exists (stage 5).
- Stop rule: if it does not cross, negative verdict, honest; return
  to the last positive, change one thing under a new gate declared
  first, repeat. The gate never moves. Nothing queued.
- MCP used for real work (validate_plan, round_status,
  validate_syntax) and improved if use reveals a fault, with tests,
  inside the staging. WSPLang surface declared honestly: what is
  .wspl/weights and what is Python harness.

Bytes counted at equal cost: artifact bytes vs concrete experience
bytes. Checkpoint: results.json written as checkpoint before the
verdict. Secondary metric: per-world retention ratio, contradiction
log, hypothesis revisions per context, false conclusions, abstention
rate. Description that travels is the per-world code assignment plus
tables, all versions; the materialised artifact is results.json plus
the compiled JSON. Clock cost is negligible; experience cost is the
lived episodes, counted. Floor: no-learning and shuffled arms
reported.

## Return and correction v2 (declared before measuring v2)
V1 verdict NEGATIVE honest on the full battery: 19 of 20 seeds cross
every gate line; seed 1, world 3 (hard world seed 2001) sealed
context-1 is 80.3 % against the 85 % line, composition 84.1 %.
Diagnosis: code purity is 100 % and every sealed failure is an
abstention, none is a wrong answer. In that world one concept is
split across two discovered codes in context 1 (a role-restricted
alias kept its own code), so result votes split between two codes
for the same concept; per-symbol reliability then marks clean
symbols of that concept unreliable and the organism abstains on
their sealed pairs. One change only: the context inducer merges
result codes that co-occur as results in the same table cells
across many cells (generic equivalence discovered from experiences;
homonyms never appear as results, so they cannot merge this way),
then relearns votes in the merged code space. Same gate as v1.
