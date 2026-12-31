# Corrección 8 — retorno y corrección (2026-12-31)

Corrección 7 (Génesis 1): aprendiz 50,7 % frente a revuelto
44,5 % (6,2 puntos). Diagnóstico: la puntuación interpolada
casi no separa, porque la palabra permutada conserva las
mismas letras: el término unigrama y los denominadores por
fila son casi idénticos en ambos brazos del par, y el conteo
de transición, mayoritariamente cero, apenas pesa.

Corrección única: puntuar solo la evidencia de transiciones
vividas, suma de log(1 + conteo) por transición. Una palabra
real reutiliza transiciones vividas en Génesis 1; su
permutación, no. Misma tarea, sellado sin solape, pesos,
bytes y brazos. Declarado antes de medir.

Puerta: la misma, sin mover — ≥ 10 puntos sobre el revuelto
y sobre el 50 %. Una medición; si no cruza, PARCIAL honesto
con todas las pasadas contadas.

Nada encolado a la cadena; la cadena elige.
