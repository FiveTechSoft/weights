# WSP Synthetic Learner 1.0, stage 6 (2027-01-02)

Off-chain lateral; round 187 untouched (sin tocar cadena); nothing
queued (nada encolado); no commit and no push by this agent (sin
push; staging only, parent launches the push card). Antonio said
"siguiente?": stage 6 of the strategy, open language. Stages 2-5
(main up to 1336c41) learned synthetic worlds, composed, retained
across worlds and compiled into weights; barrio 3 (main ab9e6bc)
discovered word codes from 8,807 real Spanish sentences and guessed
masked words sealed at 31.9 %. Stage 6 transfers the organism to
real language: discover word symbols from lived real sentences,
induce linguistic relation rules in the discovered code space,
compose two rules softly on stems never lived in either relation,
retain the first rule while learning the second, and abstain on
words never lived. No dictionary of meanings, no rule given, no
donor weights, no backpropagation: codes by PPMI+SVD closed form,
relation laws by ridge closed form.

## Piece
New module engine/synthetic_language.py: build_codes(sentences,
vocab_n=4000, dim=16) discovers int8 word codes (16 bytes/word)
from lived sentences only; relation_pairs(vocab, freq) finds
morphological pairs present in the lived vocabulary (plural
+s/+es, gender -o->-a; the surface pattern is designer-given and
declared, the pairs and their code-space law are not);
induce_relation(codes, pairs) fits a ridge map W (16x16) in code
space; apply_relation / compose_relations run softly through code
vectors, never decoding the intermediate word; RelationMemory
keeps one slot per relation, learning a second relation leaves the
first slot byte-identical; predict returns None (abstention) for
words never lived. synthetic_eval.py gains run_language /
run_language_seed; canonical program
programs/synthetic_learner_05.wspl declares and guards the result;
tests extend tests/test_synthetic_learner.py. No new operations
for the language. Corpus: real Spanish sentences from the lateral
INFORME.md reports, lived/sealed split by hash 85/15 as barrio 3;
codes and laws are learned from lived sentences and lived pairs
only. Composition is stem-sealed: held-out stems are excluded from
BOTH relation trainings, so neither component pair of a composed
triple (sellado -> sellada -> selladas) was ever lived.

Exploratory probes before this plan (declared): a next-word
transition map did not beat raw context similarity (negative,
discarded); relation offsets worked and ridge maps worked better.
The gate below is declared before the official 20-seed run.

## Gate declared before measuring (puerta, umbral numerico)
1. MCP validate_plan (kind=lateral) valid before measuring;
   validate_syntax PASS on the .wspl; round_status reported.
2. Twenty independent seeds; every question is 1 target among 8
   frequency-near candidates (chance 12.5 %).
   - Plural relation, sealed pairs (30 % held out): mean >= 50 %.
   - Gender relation, sealed pairs: mean >= 42 %.
   - Each relation beats the identity control (no law, raw code
     similarity) by >= 5 points on the same questions.
   - Shuffled-code control <= 20 % and frequency control <= 25 %
     on both relations.
   - Composition gender-then-plural, stem-sealed triples:
     mean >= 40 % and >= identity + 10 points.
   - Retention: after learning gender into its slot, the plural
     slot is byte-identical (SHA-256) and its sealed score is
     unchanged exactly, 20/20 seeds.
   - Abstention: words never lived have no code and are rejected,
     100 %.
   - Bytes: codes 16 bytes/word; total model bytes (codes +
     relation maps int8) < 25 % of the co-occurrence table bytes.
   - Determinism: repeated run identical.
3. Honest limits declared in the report: technical-domain Spanish
   from our own reports, not open Spanish in general; the surface
   morphology pattern is designer-given; choosing among 8 is not
   speaking or generating; the law lives in Python+numpy and the
   .wspl declares and protects. A negative or partial verdict is
   reported as such; the gate does not move.

## Declaraciones MCP
- Presupuesto de bytes a igual coste: bytes leídos y contados del
  modelo (códigos + mapas int8) frente a la tabla de co-ocurrencia.
- Riesgos declarados antes de medir: corpus técnico pequeño,
  triples de composición escasos, patrón morfológico dado.
- Parada declarada si no cruza: veredicto negativo honesto y
  retorno y corrección con puerta nueva, sin mover esta.
- Control constante o sin-cambio declarado: identidad sin ley y
  frecuencia como controles constantes, revuelto como placebo.
- Checkpoint o reanudación de la medida declarada: results.json
  guarda cada semilla; la medida se reanuda desde ese checkpoint.
- Umbral de métrica secundaria declarado: vecinos del código y
  desviación int8 del mapa como métrica secundaria, sin puerta.
