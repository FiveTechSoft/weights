# Parche cierre WSP-Lang 1.0 + MCP (2026-12-30): POSITIVO tras retorno y correccion

Antonio autorizo ejecutar/probar el clon scratch. Puerta en
PLAN.md validada con MCP real (`validate_plan` 17/17, mas
`server_info`/`round_status`); correccion en PLAN-CORRECCION.md
tambien validada antes de medir. Fuera de cadena, ronda 187
intacta, nada encolado, sin push, repo vivo intacto. Parche
sobre clon somero main `8d6fbf1`, listo para aplicar al cerrar
la 187 trasplantado sobre el main de entonces. No se declara
1.0 hoy: faltan parche MCP 2026-12-26, nota §28 y timeout CI.

Facil: la puerta ya no dice «bien» cuando algo esta mal.

## Antes -> despues (sondas propias, probes.py)

| Sonda | Antes | Despues |
|---|---|---|
| `--plan` invalido | exit 0, sin errors | exit 1, errors+validated=false |
| `--plan` stub sin autorizar | exit 0 | exit 1, bloqueado por defecto en CLI |
| MCP `compile_program` invalido | ok=true | ok=false, exit_code=1 |
| `run_exit_code` stub sin autorizar | 0 | 1 (autorizado: 0) |
| `run_exit_code` skipped/skipped_confirm | 0 | 1 |
| Control valido `--plan` | 0 | 0, errors=[] |
| Esquemas ops implementadas | 70/109 | **109/109**, arg inventado rechazado en las 39 |
| pyproject | 0.8.3 | **1.0.0** = engine = spec |

Falsos exitos **3->0**. Stub autorizado explicito
(`allow_stubs=true`/`--allow-stubs`) sigue permitido y registrado
(`stub_authorized`, exit 0 en ejecucion; test 093). Nota honesta:
`--plan` de stub autorizado puede seguir exit 1 por backend/modelo
ausente, ya no por stub.

## Que cambia el parche (cierre10.patch, 17.876 B, 5 ficheros)

- `engine/wsplang.py`: `--plan` lleva errors/warnings/validated/
  exit_code y sale con ese codigo; CLI bloquea stubs por defecto
  (como la API) sin reescribir budgets del plan, `--allow-stubs`
  autoriza; `run_exit_code` cuenta `skipped*`, stub sin autorizar
  y `unsupported_backend` como fallo; esquemas de las 39 ops que
  faltaban (claves que lee cada handler por AST + usos reales).
- `pyproject.toml`: 0.8.3 -> 1.0.0.
- Tests: nuevo `test_wsplang_cierre10.py` (6 contrato);
  `test_wsp_write_guard` stub sin autorizar 0->1 con decision
  explicita; `test_wsp_train` missing/unknown ahora en validate.

## Verificacion

- Suite completa con parche: **3034 passed, 28 skipped, 323
  subtests, exit 0** (23m34s), 1 deseleccionado declarado:
  `test_record_v6` sha_at_commit exige historia git ausente en
  clon somero (preexistente, no del parche; clausula 5).
- Principal honesto: 18 failed/3019 passed por cambiar el
  defecto global forbid_stubs; retorno y correccion sin mover la
  puerta (PLAN-CORRECCION.md) hasta la suite verde de arriba.
- Ruff limpio en ficheros tocados. Parche `git apply --check`
  OK sobre clon limpio `8d6fbf1` y sus 6 tests pasan alli.
  Sondas repetidas identicas 2/2.
- No tocados: `tests/test_wsplang_model_fails.py`, workflows,
  `data/nanowsp_key.npz`, ronda 187.

Evidencia: probes-antes.json, probes-despues.json,
suite-despues.log (principal), suite-correccion.log,
mcp_validate.json, mcp_validate_correccion.json, cierre10.patch.
