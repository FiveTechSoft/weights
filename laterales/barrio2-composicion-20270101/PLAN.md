# Barrio 2: composition between neighbourhoods (2027-01-01)

Off-chain lateral; round 187 untouched; nothing queued; no commit and
no push by this agent (staging only, parent launches the push card).
Antonio ordered the open-language/scale plan implemented and tested;
barrio 0 (verbal law in bytes) and barrio 1 (facts in a minimal table
with abstention) are positive and pushed. This is barrio 2.

## Piece
Compose two independent fact neighbourhoods that were never composed
in episodes, plus the barrio 0 verbal law:
- A: person -> city (and person -> verb), as in barrio 1.
- B: city -> country, a separate table never shown joined with A.
- Law: regular Spanish verb endings discovered from episodes.
Sealed query, never seen as a whole: "{Name} vive en {city}
({country}) y {verb conjugated}", plus the two-hop question
"country of {Name}". Answering requires chaining A then B then law.
Scales: 24 / 96 / 384 persons reusing 24 cities, 6 countries and
24 verbs (generated names when scaling, declared). Bytes counted for
the model (index tables A+B, shared lexicons, discovered endings)
against the full table of all composed sentences in both tenses.

## Gate declared before measuring
1. MCP validate_plan (kind=lateral) valid before measuring;
   round_status consistent, next round 188, chain untouched.
2. Sealed composition >= 90 % at every scale (aim 100 %): sentences
   and two-hop country answers never seen composed.
3. Abstention >= 90 % (aim 100 %) outside the tables: unknown person,
   person whose city is missing from B, unknown city. No inventions.
4. Controls clearly worse, <= 20 % at the largest scale: shuffled A
   (cities permuted), shuffled B (countries permuted), random-site
   (verbs permuted), constant country, memorized sentence table < 90 %.
5. Retention >= 90 % (aim 100 %) for barrio 0 (verb law) and barrio 1
   (person -> city sentence) after adding neighbourhood B.
6. Bytes: model < 50 % of the full composed-sentence table at the
   largest scale, ratio decreasing with scale. Secondary metric:
   bytes per person, decreasing.
7. Held-out measure only: sealed combinations are out of distribution
   relative to episodes (never composed); checkpoint results.json
   with recountable figures; staging verified by SHA-256, excluding
   data/nanowsp_key.npz and workflows.

## Controls, risks, stop rule
- Arms: composed A+B+law, shuffled A, shuffled B, random-site,
  constant, memorized table. Baseline is the full sentence table.
- Provenance: keys, templates, worlds and the chaining rule are given
  by the designer and charged in bytes; verb endings are discovered
  from episodes; facts A and B are given tables (they do not deduce).
- Risks: closed world of names/cities/countries; generated names at
  scale; a typed lookup is not open language. Risk of dressing a
  dictionary chain as learning: declared plainly in the report.
- Stop rule: if it does not cross, negative verdict, honest; return to
  the last positive, change one thing under a new gate declared first,
  repeat. The gate never moves. Nothing queued; barrio 3 only named.
- MCP used for real work (validate_plan, round_status, and any tool
  the piece truly needs) and improved if use reveals a fault, with
  tests, inside the staging. WSPLang surface declared honestly: what
  is .wspl/weights and what is Python harness.
