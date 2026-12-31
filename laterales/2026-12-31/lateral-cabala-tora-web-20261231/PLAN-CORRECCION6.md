# Corrección 6 — retorno y corrección (2026-12-31)

Corrección 5: aprendiz 50,6 % frente a revuelto 48,1 %
(2,5 puntos). Diagnóstico: la «palabra revuelta» por
inversión en hebreo a menudo sigue siendo plausible
(שלום → מולש: transiciones frecuentes), así que el par no
separa estructura de azar.

Corrección única: la palabra de control se permuta al azar
con semilla fija determinista (LCG, semilla 20261231, una
permutación por palabra sellada en orden), rechazando la
permutación identidad. Misma tarea, puntuación interpolada,
pesos, bytes y brazos. Declarado antes de medir.

Puerta: la misma, sin mover — ≥ 10 puntos sobre el revuelto
y sobre el 50 %. Una medición; si no cruza, PARCIAL honesto
con todas las pasadas contadas.

Nada encolado a la cadena; la cadena elige.
