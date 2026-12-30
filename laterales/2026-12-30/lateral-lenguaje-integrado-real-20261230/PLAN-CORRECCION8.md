# Correccion 8: coeficientes que reparten (2026-12-30)

Correccion 7, puerta de PLAN.md no movida: clausulas
1, 3 y 4 cruzadas (enmascarada 39,70%, pureza 73,72%,
composicion 52,39/53,73%, I = 46,4), nivel 1 53,39%
cerca de 55, clausula 5 no por controles revuelto
25,37% y frecuencia 27,77% en profundidad 3. El sesgo
de tamanos de grupo sigue concentrando la salida con
coeficientes 1,1,1. Retorno a la correccion 7 y
correccion de una sola cosa.

Cambio unico declarado antes de medir: coeficientes de
la ley verdadera que reparten modulo 8, y = (3*xa +
5*xb + z + 4*I(xa mod 3 == xb mod 3) + excepcion) mod 8,
misma familia buscada por el motor. Todo lo demas
identico a la correccion 7: corpus 945 frases reales,
semillas, vocabulario, PPMI+SVD 16, pq4x16 libro int4,
8 familias, excepcion solo confirmada, hechos, brazos,
controles control_revuelto/frecuencia/constante,
retenido_ood sellado, presupuesto de bytes a igual
coste, metrica_secundaria pureza con umbral de metrica
secundaria declarado en la clausula 1, umbral_numerico
identico, checkpoint results-correccion8.json, parada y
veredicto honesto. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin_push, sin commit, nada encolado a
la cadena; la cadena elige. mcp validate_plan
kind='lateral' antes de medir. Riesgos: repartir puede
no bastar si un grupo domina el vocabulario; veredicto
honesto si no cruza; la ley depende del grupo del codigo
real, forma declarada; no es espanol abierto todavia.

## Puerta (la misma, no se mueve)

POSITIVO si todo, medias de 10 semillas:
1. enmascarada >= 35%, pureza >= 65%, coste <= 4,5
   B/palabra.
2. nivel 1 >= 55%.
3. hechos >= 95%, excepciones >= 90%, abstencion >= 95%.
4. profundidad 2 >= 50%, profundidad 3 >= 45%.
5. controles <= 20% profundidad 3, <= 22% enmascarada,
   I >= 40 bytes enteros.
PARCIAL si cruzan 1, 3 y 5. NEGATIVO en otro caso.
Determinismo repetido identico salvo cpu_seconds.
