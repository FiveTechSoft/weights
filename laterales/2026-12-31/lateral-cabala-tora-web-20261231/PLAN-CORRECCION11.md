# Corrección 11 — retorno y corrección (2026-12-31)

Corrección 10: aprendiz 53,8 % frente a revuelto 52,3 %
(1,5 puntos). Diagnóstico: los bigramas de letras en hebreo
apenas separan, porque las letras frecuentes (י ה ו מ ת)
forman bigramas comunes también al permutar. La estructura
hebrea vive en trigramas: prefijos y sufijos de tres letras.

Corrección única: pesos de trigramas de letras (22³ =
10.648 pesos, 42.592 bytes en float32, mismos bytes en
todos los brazos), vividos en la primera mitad de Génesis 1
con marcas de inicio/fin de palabra; puntuación suma de
log(1+conteo) de trigramas. Sellado: palabras únicas de la
segunda mitad no vistas en la primera, real frente a
permutada con semilla, empate medio. Declarado antes de
medir.

Puerta: la misma, sin mover — ≥ 10 puntos sobre el revuelto
y sobre el 50 %. Una medición; si no cruza, PARCIAL honesto
con todas las pasadas contadas y la reproducción como
entrega principal.

Nada encolado a la cadena; la cadena elige.
