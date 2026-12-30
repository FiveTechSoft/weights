# Correccion 2: excepcion confirmada, no ruido (2026-12-30)

Principal NEGATIVO y correccion coseno NEGATIVA (pureza
62,38%, peor que 66,81% euclidea: el angulo no era el
cuello), puerta de PLAN.md no movida en ninguna. Retorno
al principal euclideo, ultimo mejor, y correccion de una
sola cosa. Diagnostico nuevo: la tabla de excepciones
anotaba 491,6 residuos de la vida, casi todos error de
grupo, no excepcion verdadera (1,5% de pares); esos
1475 B hundian I a 14,8 y casi nunca aciertan en sellado
porque el par sellado no es el par vivido. Anotar ruido
no es aprender.

Cambio unico declarado antes de medir: la tabla minima
solo anota la excepcion de un par vivido con los dos
valores de z y el mismo residuo no nulo en ambos
(excepcion confirmada dos veces). Todo lo demas identico
al principal: corpus 945 frases reales, semillas,
vocabulario, PPMI+SVD 16, pq4x16 libro int4, agrupado
euclideo 12 grupos, ley, primitiva, hechos, brazos,
controles control_revuelto/frecuencia/constante,
retenido_ood sellado, presupuesto de bytes a igual coste
contando la tabla resultante, metrica_secundaria pureza
con umbral de metrica secundaria declarado en la
clausula 1, umbral_numerico identico, checkpoint
results-correccion2.json, parada y veredicto honesto.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado a la cadena; la
cadena elige. mcp validate_plan kind='lateral' antes de
medir. Riesgos: la ley puede seguir bajo puerta porque
el grupo duro pierde un tercio de palabras; si solo
cruza I, veredicto parcial o negativo honesto, sin
maquillar. No es espanol abierto todavia.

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
