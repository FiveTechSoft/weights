# Corrección 5 — retorno y corrección (2026-12-31)

Corrección 4 (palabra real frente a revuelta): aprendiz
45,6 % frente a revuelto 43,0 % — ni siquiera supera el 50 %.
Diagnóstico: con transiciones selladas casi todas no vistas,
el denominador por fila penaliza salir de letras frecuentes
y premia salir de letras raras: artefacto de suavizado, no
aprendizaje.

Corrección única, forma estándar de modelo de lenguaje:
puntuación interpolada con respaldo unigrama,
P(siguiente|actual) = (conteo + 2·frecuencia_unigrama) /
(total_fila + 2), frecuencia derivada de la propia matriz.
Misma tarea, mismos pesos, bytes y brazos. Declarado antes
de medir.

Puerta: la misma, sin mover — ≥ 10 puntos sobre el revuelto
y sobre el 50 %. Una medición; si no cruza, PARCIAL honesto
con todas las pasadas contadas y la reproducción visual como
entrega principal.

Nada encolado a la cadena; la cadena elige.
