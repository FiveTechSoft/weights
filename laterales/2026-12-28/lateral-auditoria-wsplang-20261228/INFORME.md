# Auditoría ChatGPT WSPLang verificada (2026-12-28)

Remoto main `4d0d000` (clon somero leído como texto, sin
ejecutar su código; local desincronizado ronda 68 no usado).
MCP validate_plan 17/17 antes de medir. Ronda 187 intacta,
nada encolado, sin commit ni push.

## Veredicto por hallazgo

1. **--plan éxito inválido: CONFIRMADO P1.**
   `engine/wsplang.py:2976-78` imprime plan y `sys.exit(0)`
   sin mirar `errors`; API `run_program_text` plan sí da 1.
   Agravante no visto por la auditoría: MCP `compile_program`
   usa ese CLI y `_run` marca ok por returncode: el MCP
   certifica planes inválidos.
2. **Handlers/skipped: PARCIAL, garantía FALSA.**
   Hoy paridad exacta: OPS_ALLOWED 121, IMPLEMENTED 109,
   OP_HANDLERS 109, diferencia vacía en ambos sentidos;
   las 12 no implementadas son exactamente SKIPPED_OPS de
   protocolo, y check_feasibility rechaza no implementadas.
   Y sí hay guarda automática que la auditoría no vio:
   tests/test_wsplang_executor_for_every_op.py y
   test_wsplang_093.py:36 / test_wsplang_ops_dispatch.py:35
   exigen `set(OP_HANDLERS)==set(IMPLEMENTED_OPS)`.
   Cierto solo: `run_exit_code` no cuenta `skipped*` ni
   `stub_result` como fallo (decisión testeada, no descuido:
   test_wsp_write_guard.py:264 espera stub=0).
3. **Stubs CLI vs API: CONFIRMADO.** API forbid_stubs=True
   por defecto; CLI budgets forbid_stubs=False por defecto,
   --check solo avisa, stub_result exit 0. MCP hereda CLI.
   Matiz: leace_erase tiene handler real con covarianza
   (round 35/41/46); llamarlo stub es clasificación
   conservadora, no ausencia de ejecutor.
4. **Modelo heurístico: PARCIAL.** execute_plan_v4 resuelve
   por subcadena (tinyllama/qwen/nanowsp) con defaults y
   sustitución silenciosa si falta el fichero. Pero las ops
   de escritura WRITE_BACKEND/DUAL ya exigen --model
   explícito en check_feasibility: el riesgo vivo es ops
   clasificadas READ_ONLY que escriben artefactos usando
   target_path heurístico, no la edición principal.
5. **Esquemas: CONFIRMADO.** 70/109 con esquema, 39 sin él
   (lista en inventarios.json); validate_step_args devuelve
   [] sin esquema. Matiz: hay validaciones específicas y
   test AST de claves (test_wsplang_094).
6. **max_delta_norm: CONFIRMADO.** Es max|delta| en guard
   (wsplang.py:323-25) y en ops (actual_delta_norm =
   max abs); alias max_norm_delta. Nombre engañoso, límite
   en sí más estricto por peso que Frobenius repartida.
Extra: versión spec ya unificada 1.0.0 en
docs/wsplang_specification.md (= __version__): la queja
0.8.3 de la primera revisión está desactualizada.

## Corrección paso 1 (scratch, no aplicada)

Inventarios automáticos deterministas (inventarios.py,
md5 idéntico al repetir) + tests de contrato simulados
antes/después: falsos éxitos 3 -> 0, control válido sigue
0. PROPUESTA-PARCHE.md: --plan con errors+exit, exit_code
con skipped/stub salvo autorización, CLI forbid_stubs por
defecto, renombrar max_abs_delta, esquemas generados,
identidad SHA. Aplicar al cerrar 187, actualizando los
tests que hoy esperan stub=0 con decisión explícita.

Veredicto puerta: POSITIVO verificación (6/6 clasificados,
corrección cierra 3/3 falsos en simulación); aplicación
pendiente de cadena, nada encolado.
