# Barrio 3: scale on real sentences (2027-01-02)

Off-chain lateral; round 187 untouched; nothing queued; no commit and
no push by this agent (staging only, parent launches the push card).
Antonio ordered: scale it to real open language. Barrios 0-2 were
closed worlds with given keys. This piece leaves the closed world:
real Spanish sentences, no templates, no given keys.

## Piece
Corpus: every real sentence from the 217 lateral INFORME.md reports
written over the last weeks (8,807 unique sentences, 5-25 words;
code, URLs and inline code stripped). Nothing invented, no law
generating the text. Sentences split by hash: 85 % lived episodes,
15 % sealed, never lived.
Learner: counts which words live together (window +-4) in lived
sentences only, elaborates a code per word (PPMI + SVD, int8), and
with that code guesses the masked word in sealed sentences among 8
frequency-matched candidates (rank window +-15). Scales: vocabulary
500 / 1000 / 2000 / 4000 most frequent words; code dimension 8 bytes
per word. Bytes counted: codes + vocabulary strings, against the
full co-occurrence table the codes compress.
Abstention: a word never lived has no code and is rejected, never
guessed. Retention: barrio 0-2 results stand untouched; this piece
adds a neighbourhood, rewrites nothing.

## Gate declared before measuring
1. MCP validate_plan (kind=lateral) valid before measuring;
   round_status consistent, next round 188, chain untouched.
2. Sealed masked-word accuracy >= 30 % at vocabulary 2000 (chance
   12.5 %; the 945-sentence miniature reached 45.8 % at vocabulary
   131, a far easier world) and >= 25 % at vocabulary 4000.
3. Controls clearly worse at every scale: shuffled codes (same
   bytes), frequency, constant and chance each <= 20 %, and the
   candidate >= 2x the shuffled control at vocabulary 2000.
4. Abstention 100 % on words never lived.
5. Bytes: <= 8 bytes of code per word; model bytes < 25 % of the
   full co-occurrence table at vocabulary 2000. Secondary metric:
   bytes per word and accuracy across scales (the scale curve).
6. Held-out measure only: sealed sentences never lived, 10 seeds,
   200 sealed questions per seed per scale, determinism repeated
   identical. Checkpoint results.json with recountable figures;
   staging verified by SHA-256, excluding data/nanowsp_key.npz
   and workflows.

## Controls, risks, stop rule
- Arms: real codes, shuffled codes, frequency, constant, chance.
  Baseline is chance among 8 candidates (12.5 %).
- Provenance: sentences are real report text (technical Spanish
  domain, declared); no structure is given except the window and
  the code dimension, charged in bytes. Codes are discovered from
  lived sentences only.
- Risks: technical-domain corpus, not open Spanish; guessing a
  masked word among 8 is not speaking; a word never lived has no
  code. Risk of dressing statistics as language: declared plainly.
- Stop rule: if it does not cross, negative verdict, honest; return
  to the last positive, change one thing under a new gate declared
  first, repeat. The gate never moves. Nothing queued; barrio 4
  (open generation with blind judgement) only named.
- MCP used for real work (validate_plan, round_status, and any tool
  the piece truly needs) and improved if use reveals a fault, with
  tests, inside the staging. WSPLang surface declared honestly: what
  is .wspl/weights and what is Python harness.
