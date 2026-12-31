# Propuesta MCP (desde el uso, 2026-12-31)

`validate_plan` 17/17 tras añadir el umbral numérico
explícito; la primera pasada dio 16/17 por
`umbral_numerico` aunque el plan ya traía cifras (≥40
pares, 12 casos, 53, 231) en la puerta. Mejora sugerida:
que el chequeo reconozca umbrales numéricos dentro de la
sección de puerta, o que el mensaje de falta diga el
formato que busca (p. ej. «umbral numérico: ≥ N») para no
adivinar la frase exacta.
