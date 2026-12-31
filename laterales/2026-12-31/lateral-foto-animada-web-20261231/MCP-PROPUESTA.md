# Propuesta MCP (foto animada web, 2026-12-31)

Uso real: `validate_plan` kind='lateral' antes de construir
(primera vez faltó retenido_ood; corregido el plan, ok),
`server_info` y `round_status` de solo lectura. Evidencia en
`mcp_validate.json`.

Mejora propuesta desde el uso: que `validate_plan` sugiera la
frase exacta que falta por chequeo (p. ej. «retenido OOD»),
como ya nombra el chequeo; ahorraría una iteración por lateral.
Sin encolar: la cadena elige.
