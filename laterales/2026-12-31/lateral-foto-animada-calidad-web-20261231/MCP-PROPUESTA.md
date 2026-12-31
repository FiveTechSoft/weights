# Propuesta MCP (foto animada calidad, 2026-12-31)

Uso real: `validate_plan` kind='lateral' 17/17 antes de construir, más
`server_info` y `round_status` de solo lectura (evidencia en
`mcp_validate.json`).

Mejora que el uso revela: una herramienta `check_page` que ejecute el
núcleo JS embebido de una página del libro en node con stub de canvas y
devuelva frames sin errores, llamadas de dibujo y hash del núcleo, para
que «página verificada» no dependa de un verify.js artesanal por lateral.
Sin encolar: entra solo si la cadena la elige, con puerta declarada.
