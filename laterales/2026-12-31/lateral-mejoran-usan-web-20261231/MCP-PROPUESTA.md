# Mejora MCP propuesta desde el uso (2026-12-31)

Uso real: `validate_plan` kind='lateral' (17/17),
`server_info` y `round_status` por stdio sobre
`engine/wsplang_mcp_server.py`, sin fricción nueva.

Propuesta que se repite en estos laterales de texto web:
una herramienta `check_text_gate` de solo lectura que, dado
un fichero y pares (texto_exacto_esperado, veces) /
(texto_prohibido, 0), devuelva conteos exactos y hash
SHA-256, para no reescribir el mismo conteo en cada
lateral. Con tests: acierto, prohibido presente y fichero
ausente declarado sin falso éxito. Sin encolar; entra solo
si la cadena o Antonio lo eligen.
