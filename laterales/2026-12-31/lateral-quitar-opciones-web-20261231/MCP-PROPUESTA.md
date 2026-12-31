# Propuesta MCP (desde el uso, 2026-12-31)

`validate_plan` 17/17 a la primera con la plantilla de
declaraciones ya conocida. Fricción real del lateral: el
bloque a borrar llevaba saltos de línea y el primer patrón
exacto falló (0 coincidencias); lo cazó la aserción de
conteo exacto antes de escribir, sin tocar la vista previa.
Propuesta: una herramienta `preview_patch` que, dado un
fragmento buscado, devuelva conteo y contexto con blancos
visibles antes de aplicar, para no adivinar el formato.
