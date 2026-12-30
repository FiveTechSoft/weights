# Propuesta MCP desde Sudoku aprende (2026-12-30)

Uso real: `validate_plan` kind='lateral' 17/17 antes de
medir en plan principal y en las dos correcciones, mas
`server_info` y `round_status` de solo lectura.

Friccion que el uso revelo: la puerta exigia que la
deriva doliera >= 10 puntos en sellado, pero nada en el
plan obligaba a declarar que la sonda sellada mira donde
actua el peldano que deriva. Resultado: dos correcciones
gastadas en descubrir que la deriva diagonal en 4x4
duele 0,6 puntos en sellado denso, 3,1 en ralo y 7,1
dirigido a diagonales.

Mejora propuesta, sin aplicar (ronda 187 intacta):
check lateral nuevo `sonda_deriva` que pida declarar,
cuando un plan tenga deriva/correccion, la cobertura de
la sonda sobre el peldano que cambia (fraccion de
preguntas selladas donde la ley vieja y la nueva pueden
discrepar) o una clausula de dolor medido en la sonda
dirigida. Asi la puerta distingue «la correccion no
funciona» de «la sonda no mira el cambio» antes de
medir, no despues.
