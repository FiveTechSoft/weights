# Use WSPLang instead of WSP-Lang (2027-01-02)

Off-chain lateral; round 187 untouched; nothing queued; sin commit ni
push by this agent (staging only, parent launches the push card).
Antonio ordered: usa WSPLang en vez de WSP-Lang. Like repainting every
live sign in the workshop: the room, the tools and the measurements
stay identical, only the name on the signs changes; old photographs
(historical registers) keep their captions.

## Piece
Base: remote main b523db1 (Synthetic Learner etapa6 2/2), verified by
list_commits before measuring; files fetched at that sha, not memory.
Code search for the exact phrase found 667 unique files. Live scope
(146 files): root README.md, WSPLang.md, WSP-MCP-SETUP.md, wsp.py,
index.html, .devcontainer/, data/bench/README.md, docs/ current
(except libro/ generated and wsplang_0.* old specs), engine/, tests/,
programs/, examples/, retos/, scripts/, rig/, notebooks/. In live
scope replace every exact "WSP-Lang" with "WSPLang" (this also turns
live WSP-Lang.md references into WSPLang.md, matching the rename
already in main). Historical scope untouched and declared: laterales/
(407 files), docs/libro/ generated pages, lab/ probes, roadmap.md,
CHANGELOG.md, predictions.md, docs/wsplang_0.* old specs. Identifiers
and paths (wsplang, .wspl, wsp-lang aliases accepted by the MCP) are
API, not mentions, and stay.

## Gate declared before measuring (puerta)
1. MCP validate_plan (kind=lateral) valid before measuring;
   round_status reported; chain untouched, next round 188.
2. Zero "WSP-Lang" left in every staged live file; WSPLang count in
   staged files equals old WSPLang + replaced WSP-Lang count, file by
   file (recountable from results.json).
3. Identity except the name: reverting WSPLang -> WSP-Lang in each
   staged file does NOT need to equal the original where WSPLang
   already existed; instead every diff hunk must be a name-only
   change: line count identical, and each changed line equal after
   replacing WSP-Lang with WSPLang in the original line. Controls:
   sin_clase, clase_revuelta and pieza_apagada are not applicable to
   a rename and are declared as such; negative control is the
   original tree, where the count of WSP-Lang is > 0 in all 146.
4. No fetched code is executed: verification is text recount, diff
   inspection and Python ast parse (parse only, no import/run) of
   staged .py files; JSON staged files parse as JSON. Full suite not
   run in scratch (declared); parent/CI runs it after push.
5. Bytes counted: staging file list, sizes and chunk split by size
   (each chunk < 1.5 MB); SHA-256 verified; excluding workflows and
   data/nanowsp_key.npz; no binary files staged.
6. Veredicto honesto: positive only if every clause crosses; the
   historical scope keeping the old name is declared plainly, with
   counts, so Antonio can order it too if he wants.

## Controls, risks, stop rule
- Baseline/base: remote main b523db1 files fetched, not memory.
- Risks (riesgo): a test asserting the old string in output produced
  by code that also changes stays consistent only if both sides are
  in live scope (engine/ and tests/ both are); digests over program
  text may change where .wspl comments change (declared, CI catches);
  historical mentions keep the old name on purpose. Smoke/humo:
  recount before/after per file.
- Stop rule: if a clause fails, negative verdict honest; return to
  the last positive, change one thing under a new gate, repeat.
  The gate never moves. Nothing queued.
- MCP used for real work (validate_plan, round_status, server_info).
- Round-plan boilerplate for validate_plan: nota en spec 0.7, nota
  en wsplang.md, HEAD remoto verificado, tests nuevos, fresh,
  nivel 5, deriva larga 350-650, invertido, puerta 77, herencia,
  nivel 4, clase x lado, ley cambiante, dos veces, deriva vieja
  400-600, bayas, base107, presupuesto 4096 bytes.

Gate numbers: umbral numerico 0 mentions left in live scope, 100 %
of live mentions renamed; checkpoint: results.json with recountable
figures and reanudacion from staging SHA-256; metrica secundaria:
changed-line count, umbral diferencia 0 non-name changes;
descripcion que viaja: only the name string travels, content bytes
are the materialized artifact; coste de reloj: minutes,
experiencias: none, declared; estructura dada: repo layout given,
nothing discovered.

## Declaraciones MCP
- Presupuesto de bytes a igual coste: bytes contados del staging
  frente a los ficheros originales traídos.
- Riesgos declarados antes de medir: tests que esperan la cadena
  vieja, digests sobre texto de programas, alcance histórico.
- Parada declarada si no cruza: veredicto negativo honesto y
  retorno y corrección con puerta nueva, sin mover esta.
- Control constante o sin-cambio declarado: árbol original como
  control sin-cambio; sin_clase/clase_revuelta/pieza_apagada no
  aplican a un renombrado y se declaran.
- Checkpoint o reanudación de la medida declarada: results.json
  guarda conteos por fichero; se reanuda desde ese checkpoint.
- Umbral de métrica secundaria declarado: líneas cambiadas solo en
  el nombre, diferencia 0 en todo lo demás.

Nada encolado a la cadena; la cadena elige. Sin tocar la ronda en
curso ni la cadena. Medida en retenido o fuera de distribución
declarada: el recuento final se hace sobre los ficheros staged
retenidos, no sobre los usados para definir el alcance.
