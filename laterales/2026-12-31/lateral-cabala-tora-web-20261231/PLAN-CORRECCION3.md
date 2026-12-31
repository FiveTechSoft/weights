# Corrección 3 — retorno y corrección (2026-12-31)

Pasadas: 7,9 puntos (matriz sola), 5,6 (respaldo unigrama),
4,0 (corpus 265 palabras). Predecir la siguiente letra solo
desde la anterior es débil en hebreo con corpus pequeño.

Diagnóstico: la herramienta de la captura muestra la palabra
entera en el círculo; leerla usa contexto de ambos lados.
Corrección única: la tarea sellada pasa a ser la letra tapada
— predecir cada letra interior de palabras selladas desde sus
dos vecinas, puntuación W[izquierda][x] + W[x][derecha] con
el mismo respaldo unigrama, mismos pesos, bytes y brazos.
Es la misma matriz viviendo las mismas palabras; cambia solo
cómo se interroga, declarado antes de medir.

Puerta: la misma, sin mover — sellado supera al revuelto en
≥ 10 puntos y a la base uniforme. Una medición; si no cruza,
PARCIAL honesto con las cuatro pasadas contadas.

Nada encolado a la cadena; la cadena elige.
