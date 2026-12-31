# MCP: propuesta desde el uso (2026-12-31)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
construir (tras declarar retenido_ood), `server_info` y
`round_status` de solo lectura (ronda 187, siguiente 188,
consistente). Evidencia en `mcp_validate.json`.

Fricción: ninguna nueva. El servidor sigue necesitando el
venv del workspace (con el python3 del sistema muere al
importar `mcp` y el cliente solo ve BrokenPipe), ya anotado
en laterales anteriores.

Propuesta sin encolar: que `validate_plan` avise en el
propio mensaje de error qué frase literal espera cada
cláusula (p. ej. `retenido_ood`), para no adivinar el
término exacto en planes de interfaz web.
