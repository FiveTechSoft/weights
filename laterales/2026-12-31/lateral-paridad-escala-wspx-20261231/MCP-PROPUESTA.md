# Propuesta MCP desde el uso (2026-12-31)

Usado de verdad: `validate_plan` 17/17, `server_info`,
`round_status` por stdio antes de construir.

Mejora propuesta: registrar `fit_tensor_closed_form` como op de
paso permitida en `.wspl` (hoy `check_program` la rechaza:
`operacion de paso no permitida`), con placebo misma norma y
manifiesto obligatorios en el esquema, y una tool
`live_swap_status` de solo lectura para versión activa/hash en
serving. Nada encolado: la cadena elige.
