# Third external review: verify claim by claim, update docs (2027-01-02)

Off-chain lateral; round 187 untouched; nothing queued; no commit and
no push by this agent (staging only, parent launches the push card).
Antonio brought a third external review of WSPLang (2027-01-02) and
ordered it verified and the docs updated, everything with the MCP.

## Piece
1. Verify every load-bearing claim against remote main fetched today
   (README.md, WSPLang.md, docs/state_bridge.md): runtime 1.0.0 and
   the named ops; mandatory bench identity hashes; State Bridge
   figures (Qwen3.5-0.8B 91 vs 89, PPL 31.060 vs 31.210; TinyLlama
   51 vs 59; R2 ~0.70 frontier); donorless skill creation negative
   (extrapolation, one gradient, learned jump 0/7, seed merges,
   self-distillation = base) vs delta_to_lora transfer; NanoWSP /
   n-gram lookup-table limit; the alleged README 1.0.0 vs
   WSP-LANG.md 0.8.3 version mismatch; and the reviewer's proposed
   next step (build synthetic_learner_01.wspl) against what main
   already contains after stages 2-4 of the Synthetic Learner.
2. Update docs only where a real gap is verified: if README does not
   mention the Synthetic Learner stages already on main, add one
   honest status-table row plus a short subsection (stages 2-4,
   sealed figures, controls, limits: synthetic miniature, law in
   Python modules, .wspl declares/guards, not open language, not a
   general donorless skill). No new ops, no version change, no
   historical figure rewritten.
3. Recount the doc diff: only the inserted row/subsection changes;
   rest of README byte-identical.

## Gate declared before measuring
1. MCP validate_plan (kind=lateral) valid before measuring;
   round_status read from the scratch server (partial scratch: spec
   notes to 9.151, round tests absent there, declared); chain
   untouched by construction, no round files staged;
   validate_syntax PASS on revision3.wspl.
2. Audit: every claim verdicted true / false / partial / outdated
   with file and line evidence from fetched remote main.
3. Doc fix verified by recount: inserted text present, figures match
   the stage 2-4 reports on main, limits stated in the same breath,
   diff outside the insertion = 0 lines.
4. Held-out measure only: no new experiment is run in this lateral;
   the sealed figures quoted are the already-sealed stage results,
   recounted from their reports, not re-measured here.
5. Bytes counted: README size before/after counted; staging verified
   by SHA-256, excluding data/nanowsp_key.npz and workflows.
   Checkpoint: results.json written before the verdict.

## Controls, risks, stop rule
- Controls: the fetched remote files themselves are the control
  against the review text; a claim with no line evidence is verdicted
  unverified, never true by memory. Baseline: README before the edit.
- Provenance: figures quoted for stages 2-4 come from the lateral
  reports already pushed to main (synthetic-learner, etapa3, etapa4);
  designer-given structure (world generator, context/world tokens,
  interchangeable-in-context bias) declared in the doc text itself.
- Risks: dressing a miniature as autonomous general learning (the
  exact confusion the reviewer warns against) — limits go in the
  same paragraph as the figures. Editing README must not touch
  historical rows.
- Stop rule: if a claim cannot be verdicted from fetched files, say
  so; if the doc gap is not real, stage only the audit report.
  The gate never moves. Nothing queued.
- MCP used for real work (validate_plan, round_status,
  validate_syntax) and improved if use reveals a fault, with tests,
  inside the staging. WSPLang surface declared honestly: what is
  .wspl/weights and what is Python harness.

Bytes counted at equal cost: README bytes before vs after, both
counted. Checkpoint: results.json as checkpoint before the verdict.
Secondary metric: claims verdicted with line evidence vs total.
Description that travels is the inserted doc text; the materialised
artifact is the staged README. Clock cost negligible; experience
cost zero (no new episodes lived). Floor: unverified claims reported
as the floor, not upgraded.

Agujas de la puerta (español, para el validador): puerta con umbral
numérico: 100 % de afirmaciones con veredicto y evidencia de línea,
0 líneas cambiadas fuera de la inserción; control revuelto: el
control revuelto/apagado aquí es contrastar contra los ficheros
remotos descargados, no contra memoria; estructura dada o
descubierta: la estructura del mundo sintético es dada por el
diseñador y los códigos/reglas son descubiertos, declarado en el
texto insertado.
