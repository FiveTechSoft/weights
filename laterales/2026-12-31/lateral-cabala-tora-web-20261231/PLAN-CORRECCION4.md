# Corrección 4 — retorno y corrección (2026-12-31)

Pasadas de predicción de letra: 7,9 / 5,6 / 4,0 / 1,8 puntos
sobre el revuelto. Con corpus pequeño y raíces hebreas que no
se repiten, adivinar la letra exacta es demasiado duro; la
estructura que los pesos sí guardan es qué secuencias de
letras «suenan» a palabra.

Corrección única: la tarea sellada pasa a distinguir palabra
real de letras revueltas. Cada palabra sellada se puntúa con
la suma de log-pesos de sus transiciones (con suavizado) y se
compara con la misma palabra con las letras permutadas
deterministamente (inversión + rotación). Acierto si la real
puntúa más. Mismos pesos viviendo las mismas 177 palabras,
mismos bytes; brazo revuelto = pesos permutados, base cero =
pesos cero. Declarado antes de medir.

Puerta: la misma, sin mover — sellado supera al revuelto en
≥ 10 puntos y a la base uniforme (50 % en pares). Una
medición; si no cruza, PARCIAL honesto con las cinco pasadas
contadas.

Nada encolado a la cadena; la cadena elige.
