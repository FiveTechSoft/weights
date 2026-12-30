# Propuesta MCP desde sudoku grande (2026-12-30)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir, más `server_info` y `round_status` de solo lectura
(evidencia en mcp_validate.json). Ronda 187 intacta.

Fricción encontrada: la primera validación dio 16/17,
faltaba el check `bytes` aunque el plan declaraba «8 bytes
que viajan» varias veces; hizo falta la frase literal
«Presupuesto de bytes a igual coste». Propuesta: que
`validate_plan` acepte «bytes que viajan» con cifra como
presupuesto declarado, o que el mensaje de falta sugiera
la frase exacta que busca.

Propuesta de perfil: en laterales de escala (mismo proceso,
mundos crecientes) pedir por mundo: celdas, familia de
hipótesis, pistas objetivo, dolor de deriva declarado
aunque no sea cláusula, y presupuesto CPU por mundo. Aquí
16x16 costó 394 s de 451 s totales sin que el plan lo
anticipara; un check de escala lo habría declarado antes.
