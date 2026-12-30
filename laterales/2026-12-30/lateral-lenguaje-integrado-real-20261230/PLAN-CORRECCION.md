# Correccion: agrupar por coseno (2026-12-30)

Principal NEGATIVO honesto, puerta de PLAN.md no movida:
enmascarada real 40,05% y pureza 66,81% cruzaron la
clausula 1, hechos/excepciones/abstencion 100%, pero ley
nivel 1 39,58% (< 55), composicion 41,56/41,72%
(< 50/45), I = 14,8 (< 40) porque la tabla de excepciones
se hincho a 491,6 entradas y los bytes enteros a 2106,9.
Diagnostico: el codigo real PPMI+SVD guarda vecindario
por angulo (la enmascarada que salio positiva usa coseno),
pero el agrupado euclideo mezcla por norma, que en estos
codigos sigue a la frecuencia; el grupo duro pierde un
tercio de las palabras y la ley paga dos palabras por
pregunta. Retorno al ultimo positivo (codigos reales
enmascarada 41,85% comprimido; integrado sonda 98,64%) y
correccion de una sola cosa.

Cambio unico declarado antes de medir: agrupar en la
esfera unidad, normalizando cada codigo antes de k-means,
tanto el grupo verdadero del codigo real sin comprimir
como el grupo del motor sobre lo decodificado. Todo lo
demas identico: corpus 945 frases reales, semillas,
vocabulario, PPMI+SVD 16, compresion pq4x16 libro int4,
ley, primitiva, hechos, excepciones, brazos, controles
control_revuelto/frecuencia/constante, retenido_ood
sellado, bytes enteros, metrica_secundaria pureza,
umbral_numerico identico en cada clausula, checkpoint
results-correccion.json, parada y veredicto honesto como
en PLAN.md. Definicion I identica. Fuera de la cadena,
sin_tocar_cadena, ronda 187 intacta, sin_push, sin
commit, nada encolado a la cadena; la cadena elige,
presupuesto de bytes a igual coste, umbral de metrica
secundaria declarado en la clausula 1, mcp validate_plan
kind='lateral'
antes de medir, riesgos: si el angulo no era el cuello,
la pureza no subira y el veredicto seguira negativo sin
maquillar; la ley sigue dependiendo del grupo del codigo
real, forma declarada, no es espanol abierto.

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
