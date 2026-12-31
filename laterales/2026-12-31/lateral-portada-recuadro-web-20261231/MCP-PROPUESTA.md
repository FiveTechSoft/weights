# Propuesta MCP desde el uso (2026-12-31)

Usado de verdad: `validate_plan` kind='lateral' 17/17 sobre
PLAN.md antes de construir, `server_info` y `round_status`
(187 última, 188 siguiente, consistente), por stdio contra
`engine/wsplang_mcp_server.py`. Sin fricción nueva: el plan
cruzó a la primera con las declaraciones habituales.

Propuesta sin encolar: una herramienta `preview_check` que,
dada la vista previa y una lista de marcadores, devuelva
presencia/ausencia y hash de páginas embebidas (PAGES) sin
ejecutar código, para no reescribir el mismo verify.js en
cada lateral web. Solo propuesta; nada encolado en la cadena.
