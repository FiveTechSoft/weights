# Corrección mínima propuesta (no aplicada; espera cierre 187 / cadena)

1. `engine/wsplang.py` main `--plan`: incluir `errors`/`validated`
   en el JSON y `sys.exit(1 if errors else 0)` — mismo contrato
   que `run_program_text(mode="plan")`. Arregla también MCP
   `compile_program`, que hereda el exit 0 vía `_run`.
2. `run_exit_code`: añadir `skipped*` como fallo salvo lista
   explícita de pasos de protocolo declarados en el programa;
   `stub_result` fallo salvo `allow_stubs=true` registrado.
   Ojo: tests existentes esperan stub=0
   (test_wsp_write_guard.py:264, test_wsplang_093.py:111):
   actualizarlos con la decisión, no en silencio.
3. CLI: `forbid_stubs` por defecto como API (inyectar budget
   si el programa no lo declara); `--allow-stubs` explícito.
4. Renombrar presupuesto a `max_abs_delta` (alias
   `max_delta_norm`/`max_norm_delta` deprecados con aviso) o
   implementar Frobenius como presupuesto separado.
5. Esquemas: generar esquema mínimo para las 39 ops sin él
   desde las claves que cada handler lee (test_wsplang_094 ya
   hace AST de claves 1-a-1: extender a registro).
6. Modelo: en escritura exigir ruta explícita ya lo hace
   check_feasibility para WRITE_BACKEND/DUAL; cerrar el resto
   (ops READ_ONLY que escriben artefactos y usan target_path
   heurístico) con identidad SHA en manifiesto.
Registro único: OP_REGISTRY ya existe derivado; generarlo
desde OP_HANDLERS+tiers en vez de listas paralelas, con el
test de paridad ya existente como guarda.
