# Propuesta MCP (desde el uso, 2026-12-31)

`validate_plan` rechazó el primer plan por `umbral_numerico`
aunque la puerta ya traía cifras exactas («exactamente 1
botón», «30 pulsaciones», «12 ejemplos»): solo reconoce
patrones tipo «≥ 1». Propuesta: aceptar también «exactamente
N», «N pulsaciones/ejemplos» y contadores «n / N» como
umbral numérico, o decir en el mensaje qué patrón espera.
Corregido añadiendo «≥ 1» explícito; puerta sin mover.
