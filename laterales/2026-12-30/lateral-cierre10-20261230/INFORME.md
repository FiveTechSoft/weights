# Auditoría cierre WSP-Lang 1.0 + MCP (2026-12-30)

Remoto main `6214a2b` (clon somero, borrado tras medir,
regenerable; inventario determinista 2/2). MCP
`validate_plan` 17/17 antes de medir, más `server_info` y
`round_status` (ronda 187 viva, consistente). Fuera de
cadena, 187 intacta, nada encolado, sin push.

**Veredicto puerta: POSITIVO auditoría 4/4. Cierre 1.0 NO
declarable hoy**: la versión dice 1.0.0 pero quedan falsos
éxitos medidos. Fácil: la casa está construida; falta que
la puerta no diga «bien» cuando algo está mal.

## Lo que ya está cerrado (medido)

- Runtime: `__version__` 1.0.0, 121 ops permitidas, 109
  implementadas, 109 handlers, paridad exacta 0 huérfanas.
- Spec: `docs/wsplang_specification.md` 1.0.0, tabla de ops
  y ejemplo §9 guardados por `tests/test_wsplang_spec.py`.
- MCP: 27 tools, 27/27 documentadas, 2 ficheros de tests.
- Tests: 350 ficheros (194 wsplang, 149 de ronda), CI suite
  completa con cobertura ≥75% y ruff.
- E2E: 90 programas `.wspl` con matriz `--check` versionada.

## Huecos bloqueantes exactos

1. **Falso éxito `--plan`** (sonda propia OOD): programa
   inválido `--check` exit 1 pero `--plan` exit 0; stub
   igual exit 0. MCP `compile_program` hereda ese exit:
   el MCP certifica planes inválidos. Bloqueante nº 1.
2. **`run_exit_code`** no cuenta `skipped*`/`stub_result`
   como fallo (auditoría 2026-12-28; hay tests que esperan
   stub=0: cambiar con decisión explícita, no en silencio).
3. **CLI `forbid_stubs=false`** por defecto; la API sí lo
   prohíbe. CLI y API deben decir lo mismo en 1.0.
4. **39/109 ops sin esquema** de argumentos (lista en
   `inventario.json`): validación devuelve [] sin esquema.
5. **Modelo heurístico**: sonda válida `--dry-run` exit 1
   buscando el GGUF por defecto inexistente en clon limpio;
   en escritura ya se exige `--model`, falta cerrar el resto
   con identidad SHA en manifiesto (spec §556: el manifiesto
   1.0.0 no lleva fingerprint/hash).
6. **`pyproject.toml` dice 0.8.3** contra engine/spec 1.0.0.
7. **`max_delta_norm`** es max|delta|, no norma: renombrar
   `max_abs_delta` con alias deprecado.
8. **Parche MCP verificado 2026-12-26 sin aplicar**
   (perfiles laterales, `wsp_stats('*')` error limpio,
   39 tests+5 subtests) y nota roadmap §28 pendiente:
   esperan cierre de la 187 por diseño, no por olvido.
9. **CI timeout 45 min** (debe ser 75; bloqueado por permiso
   Workflows de la app GitHub, decisión de Antonio ya dada).
10. **E2E con modelo real no reproducible en clon limpio**:
    artefactos gitignoreados se saltan en CI; no hay fichero
    e2e nombrado. Falta humo e2e sin modelo heurístico.

No bloqueantes declarados: 2 stubs (`leace_erase`,
`surprise_fwp`) y 12 ops de protocolo skipped están
declarados en spec; en 1.0 deben fallar salvo autorización
explícita registrada, no desaparecer.

## Candidato de cierre con puerta (sin encolar)

Al cerrar la 187, en este orden, trasplantado sobre el main
de entonces: (1) parche auditoría (`--plan` con errors+exit,
exit_code con skipped/stub, CLI forbid_stubs, esquemas 39,
`max_abs_delta`, SHA en manifiesto); (2) parche MCP
2026-12-26 + nota roadmap §28 actualizada; (3) pyproject
1.0.0; (4) humo e2e clon limpio. Puerta falsable: falsos
éxitos 3→0 en tests de contrato, control válido sigue 0,
suite completa verde, ruff limpio, MCP 27+ tools con tests,
timeout CI 75 aplicado por Antonio/app. Si una cláusula
falla: retorno y corrección, no se declara 1.0. Coste
estimado: ~6 ficheros de código + tests + 3 docs.
