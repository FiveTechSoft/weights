# Corrección — retorno y corrección (2026-12-31)

Primera pasada: aprendiz 11,2 % (10/89) frente a revuelto
3,4 % (3/89): diferencia 7,9 puntos, bajo la puerta de 10.
Veredicto de esa pasada: no cruza.

Diagnóstico: la matriz de transición es dispersa (74 palabras);
cuando la letra actual nunca se vivió con continuación, el
argmax cae en la primera letra. Corrección única, principista:
respaldo (backoff) a la frecuencia general de cada letra como
siguiente — puntuación = conteo de transición + 0,5 ×
frecuencia unigrama normalizada de la letra candidata, todo
contado viviendo las mismas palabras de entrenamiento. Mismos
bytes de pesos declarados (la frecuencia es la suma por
columnas de la propia matriz más conteo de inicios, derivada,
sin pesos extra).

Puerta: la misma, sin mover — sellado supera al revuelto en
≥ 10 puntos y a la base uniforme. Una sola medición tras la
corrección; si no cruza, PARCIAL honesto.
