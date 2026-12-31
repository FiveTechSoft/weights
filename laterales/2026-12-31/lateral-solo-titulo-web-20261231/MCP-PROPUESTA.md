# Mejora MCP propuesta desde el uso (2026-12-31)

Uso real: `validate_plan` kind='lateral' (17/17),
`server_info` y `round_status` por stdio sobre
`engine/wsplang_mcp_server.py`, sin fricción nueva.

Propuesta que se repite en estos laterales de web: una
herramienta `check_pages_gate` de solo lectura que, dado
un HTML con páginas embebidas en base64, devuelva por
página título h1, conteos de elementos prohibidos antes
del primer canvas y hash SHA-256 de sus scripts, para no
reescribir el mismo conteo en cada lateral. Con tests:
página limpia, resto de cabecera presente y base64
inválido declarado sin falso éxito. Sin encolar; entra
solo si la cadena o Antonio lo eligen.
