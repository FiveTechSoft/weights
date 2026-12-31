# MCP: propuesta desde el uso (mundo aventura, 2026-12-31)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
construir, mas `server_info` y `round_status` de solo
lectura (ronda 187 consistente, siguiente 188).

Friccion observada: el plan declara rasgos visuales y su
umbral, pero el validador no puede comprobar que la pagina
los cumpla; esa puerta vive en verify.js local. Propuesta
sin encolar: una herramienta MCP `check_page_traits` que
reciba pagina y lista de marcadores prohibidos/obligatorios
y devuelva presentes/ausentes con hash del nucleo embebido,
para que la puerta visual quede registrada por el MCP igual
que la del plan. Sin tocar la cadena; candidato con puerta
si la cadena lo elige.
