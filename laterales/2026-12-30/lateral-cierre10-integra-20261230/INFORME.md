# Integra cierre WSP-Lang 1.0 + MCP + roadmap §28 (2026-12-30): POSITIVO 6/6

Todo con MCP: puerta en PLAN.md validada con MCP real
(`validate_plan` 17/17, mas `server_info`/`round_status`)
antes de medir. Scratch autorizado: clon somero main
`1b95d1a`. Fuera de cadena, ronda 187 intacta, nada encolado,
sin push, repo vivo intacto. Sin retorno necesario: los dos
parches aplicaron limpios sobre el main de hoy.

Facil: las tres piezas que esperaban al cierre 187 ya viven
juntas y verificadas en un solo parche listo para aplicar.

## Que integra (integra10.patch, 54.483 B, 9 ficheros)

- Parche cierre 1.0 (positivo hoy): falsos exitos 3->0 en
  CLI/MCP, stubs bloqueados por defecto, esquemas 109/109,
  pyproject 1.0.0.
- Parche MCP verificado 2026-12-26: perfiles opt-in
  externo/formula/entrenamiento/comparacion/edicion en
  `validate_plan`, warnings universales, `base_note_stale`,
  `wsp_stats('*')` error limpio; tests llevados a
  `tests/test_wsplang_mcp_perfiles.py` (12 tests, 5 subtests)
  y documentado en `WSP-MCP-SETUP.md`.
- Roadmap §28 elaboracion tras §27, actualizada con
  veredictos 2026-12-27/28/29 y limite lenguaje abierto;
  historia previa intacta, diff solo anade.

## Verificacion

- Sondas e2e propias (probes.py, 2/2 identicas): valido
  `--plan/--check` exit 0; invalido y stub exit 1; MCP stdio
  27 tools, `compile_program` invalido ok=false exit 1,
  `validate_plan` base 17/17 con 4 warnings, perfil
  inventado error limpio, perfiles externo+formula exigen
  sus 15 comprobaciones, `wsp_stats blk.*` error limpio.
  Esquemas 109/109, versiones 1.0.0, §28 presente tras §27.
- Tests MCP+cierre: **45 passed, 5 subtests** (27+12+6).
- Suite completa integrada: **3046 passed, 28 skipped, 328
  subtests, exit 0** (24m37s); 1 deseleccionado declarado:
  `test_record_v6` sha exige historia git ausente en clon
  somero, preexistente.
- Ruff limpio segun puerta repo (`ruff check scripts tests`).
- Parche `git apply --check` OK sobre clon limpio `1b95d1a`
  y sus 18 tests nuevos pasan alli.
- No tocados: `tests/test_wsplang_model_fails.py`, workflows,
  `data/nanowsp_key.npz`, ronda 187.

## Limite honesto

No se declara 1.0 hoy: falta aplicar este parche al cerrar
la 187 trasplantado sobre el main de entonces (con suite y
push proactivo) y el timeout CI 45->75 sigue bloqueado por
permiso de la app de GitHub, en manos de Antonio.

Evidencia: PLAN.md, mcp_validate.json, probes.py,
probes-1.json/probes-2.json, suite-integra.log, results.json,
integra10.patch. El clon scratch es regenerable y no viaja.
