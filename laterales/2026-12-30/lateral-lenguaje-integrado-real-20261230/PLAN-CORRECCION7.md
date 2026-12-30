# Correccion 7: coeficientes impares (2026-12-30)

Correccion 6 (8 familias), puerta de PLAN.md no movida:
clausulas 1, 3 y 4 cruzadas (enmascarada 39,70%, pureza
73,72%, composicion 50,78/51,39%, hechos/excepciones/
abstencion 100%), nivel 1 51,99% cerca de 55, clausula 5
no: controles profundidad 3 revuelto 28,16%, frecuencia
30,22%, I = 37,9. Diagnostico medido en toda la serie:
con coeficientes 2,2 y primitiva par, la paridad de la
salida es la paridad de xa, y xa hereda el sesgo de
tamanos de grupo; adivinar frecuencia acierta ~30% en
6 y 8 familias. En 12 familias el sesgo era menor
(frecuencia 17,6%) pero la pureza caia a 66,81%.
Retorno a la correccion 6 y correccion de una sola cosa.

Cambio unico declarado antes de medir: coeficientes de
la ley verdadera impares, y = (xa + xb + z + 4*I(xa mod 3
== xb mod 3) + excepcion) mod 8, misma familia buscada
por el motor. Todo lo demas identico a la correccion 6:
corpus 945 frases reales, semillas, vocabulario,
PPMI+SVD 16, pq4x16 libro int4, 8 familias, excepcion
solo confirmada, hechos, brazos, controles
control_revuelto/frecuencia/constante, retenido_ood
sellado, presupuesto de bytes a igual coste,
metrica_secundaria pureza con umbral de metrica
secundaria declarado en la clausula 1, umbral_numerico
identico, checkpoint results-correccion7.json, parada y
veredicto honesto. Fuera de la cadena, sin_tocar_cadena,
ronda 187 intacta, sin_push, sin commit, nada encolado a
la cadena; la cadena elige. mcp validate_plan
kind='lateral' antes de medir. Riesgos: si la salida
sigue sesgada o el nivel 1 no cruza 55%, veredicto
honesto con el cuello medido; la ley depende del grupo
del codigo real, forma declarada; no es espanol abierto.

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
