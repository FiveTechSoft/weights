# Propuesta MCP desde el uso (2026-12-31)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
construir, `server_info` y `round_status` de solo lectura,
por stdio contra `engine/wsplang_mcp_server.py`. Sin fricción
nueva: el plan con declaraciones completas validó a la
primera, como en los laterales anteriores.

Propuesta menor, sin encolar: una herramienta
`preview_pages` de solo lectura que liste las páginas
embebidas de la vista previa web y su hash, para verificar
que un lateral solo toca su página sin reimplementar el
parseo de `const PAGES=` en cada `update_preview.py` (ya van
muchos laterales copiando ese bloque). Con puerta: hash de
páginas no tocadas idéntico antes/después.
