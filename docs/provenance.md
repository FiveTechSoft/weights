# Provenance chain (external review 2027-01-02)

One chain per result: experiment -> program -> artifact -> test ->
recorded result. `results.md` is the historical lab notebook (last
entry 2026-11-16, Spanish register, never rewritten); December and
January laterals live in `laterales/` with their own PLAN (gate
declared before measuring), results.json (recountable figures) and
INFORME. This file is the index that connects them.

| Result | Program / harness | Artifact | Test / gate | Record |
|---|---|---|---|---|
| Symbol elaboration, 99.8 % held-out, 113 B (2026-12-26) | `laterales/` elaboration lateral | results.json in the lateral | gate 9/9, MCP validate_plan 17/17 | `roadmap.md` §28 |
| Alias+context world 7/7; inheritance/composition 6/6; phase vectors 99.90 % OOD (2026-12-27/28) | `laterales/` dated laterals | results.json per lateral | declared gates, MCP | `roadmap.md` §28 update |
| 30+ relation/organisation miniatures (2026-12-29) | `laterales/` dated laterals | results.json per lateral | I = (sealed - shuffled) / bytes | `roadmap.md` §28 update |
| Open-language codes, primitives, law+facts (2026-12-30) | `laterales/` dated laterals | results.json per lateral | sealed gates, abstention | `roadmap.md` §28 update |
| Round 187 closed NEGATIVE honest (2026-12-31) | round chain, next 188 | spec §9.151 | long-drift 80.0 %/88.3 % vs 90 % gate | `docs/wsplang_0.7_spec.md` §9.151 |
| Barrio 0 verbal law, 100 % sealed to 48 verbs (2027-01-01) | `laterales/lenguaje-abierto-escala-20270101/` | results.json | declared gate, MCP | lateral INFORME |
| Barrio 1 facts+abstention, 100 %/100 % at 96 (2027-01-01) | `laterales/barrio1-hechos-20270101/` | results.json | declared gate, MCP | lateral INFORME |
| Barrio 2 composition, 100 %/100 % to 384 (2027-01-01) | `laterales/barrio2-composicion-20270101/barrio2.wspl` + miniatura.py | results.json | declared gate, MCP validate_plan | lateral INFORME |
| Vorpal miniature, 100 % sealed, 32 B (2027-01-01) | `laterales/vorpal-auditoria-20270101/` | results.json | declared gate, MCP | lateral INFORME |
| Unwritten rule, 91.3-100 % sealed, 5 seeds (2027-01-02) | `laterales/revision-externa-20270102/revision.wspl` + miniatura.py | results.json | gate v5 after return-and-correction, MCP validate_plan 16/16 | lateral INFORME |
| Spec contract fixes: 12 ops documented, writes-new-model kind, tier column (2027-01-02) | `docs/wsplang_specification.md` §5.0/§5.1a, `engine/wsplang.py` NEW_MODEL_OPS | — | `tests/test_wsplang_spec.py` 4 passed | this file |

Rules that keep the chain honest: gates are declared before
measuring and never move; negative and partial verdicts are recorded
as such; historical figures are preserved with dated notes, never
rewritten; compilation of knowledge is not learning, and lateral
experiments are not consolidated WSPLang functionality until their
tier in §5.0 says core.
