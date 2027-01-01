# Barrio 2: composition between neighbourhoods (2027-01-01)

**POSITIVE, all through the MCP.** Off-chain lateral; round 187
untouched; nothing queued. Gate declared before measuring in
`PLAN.md`; recountable figures in `results.json`.

## Piece
Two independent fact tables never composed in episodes --
A: person -> city/verb, B: city -> country -- plus the barrio 0
verbal law (endings discovered from episodes) chain A then B then
law to answer sealed queries never seen as a whole:
"{Name} vive en {city} ({country}) y {verb conjugated}", plus the
two-hop question "country of {Name}". Scales 24 / 96 / 384 persons
reusing 24 cities, 6 countries and 24 verbs.

## Results
- Sealed composition **100 %** (sentence and two-hop country) at
  every scale: 24, 96 and 384 sealed queries.
- Abstention **100 %** outside the tables (unknown person, city
  missing from B, unknown person's country). No inventions.
- Controls at 384: shuffled A 0 %, shuffled B 0 %, random-site
  0 %, constant country 16.7 %, memorized sentence table 0 %.
  Shuffled arms are deranged permutations (no fixed points), so
  they measure broken chaining, not lucky fixed points.
- Retention: barrio 0 verb law 100 %, barrio 1 sentence 100 %.
- Bytes: model 1,155 -> 2,325 -> 7,149 vs full composed-sentence
  table 2,075 -> 8,441 -> 34,193; ratio 55.7 % -> 27.5 % ->
  **20.9 %**, decreasing; bytes per person 48.1 -> 24.2 -> 18.6.

## MCP use, and an MCP fix
`validate_plan` first returned invalid for this plan: repo
documentation is now written in English, but the lateral needles
were Spanish-only, so six declared items (bytes counted, risks,
stop rule, nothing queued, chain untouched, secondary metric) were
reported missing. Reproduced through the MCP interface, fixed by
adding the English equivalents (including provenance warnings),
with new tests in `tests/test_wsplang_mcp_english_plan.py`; the
existing profile tests stay green (15 passed, 1 skipped). After
the fix the plan validates 16/16. `round_status` consistent
(last round 187, next 188); `validate_syntax` PASS on
`barrio2.wspl`; `server_info` responding. Evidence:
`mcp_validate.json` in the lateral workspace (not staged).

## Provenance and surface, plainly
Given by the designer and charged in bytes: keys, templates,
worlds and the A-then-B-then-law chaining rule. Discovered from
episodes: verb endings. Facts A and B are given tables; they do
not deduce. Composition lives in the Python harness
(`miniatura.py`); no weights and no .wspl execution compose the
sentence -- `barrio2.wspl` is a checked declaration guarding the
result with `require`. Closed world, generated names at scale:
typed lookup chaining, not open language and not a general LLM.

Next step with its own gate, not queued: barrio 3, scale by
repeating the pattern.
