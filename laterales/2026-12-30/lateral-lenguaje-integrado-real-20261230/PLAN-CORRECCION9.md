# Correccion 9: preguntas equilibradas por familia (2026-12-30)

Correccion 8, puerta de PLAN.md no movida: clausulas
1-4 cruzadas (enmascarada 39,70%, pureza 73,72%, nivel 1
55,14%, composicion 53,53/54,21%, hechos/excepciones/
abstencion 100%, I = 41,3), clausula 5 no por controles
revuelto 28,91% y frecuencia 31,27% en profundidad 3.
Diagnostico de la serie: un grupo real domina el
vocabulario y cualquier ley sobre grupos hereda su
sesgo en la salida si las preguntas muestrean palabras
uniformes; el control de frecuencia acierta la clase
del grupo gigante, no una ley. En piezas anteriores
(Go) la prueba sellada equilibrada por clase separo ley
de frecuencia. Retorno a la correccion 8, correccion de
una sola cosa.

Cambio unico declarado antes de medir: vida y sellado de
relacion/composicion muestrean palabra equilibrada por
familia verdadera (familia uniforme, luego palabra de la
familia); enmascarada y hechos sin cambio. Todo lo demas
identico a la correccion 8: corpus 945 frases reales,
semillas, vocabulario, PPMI+SVD 16, pq4x16 libro int4,
8 familias, ley 3*xa+5*xb+z+4*I, excepcion solo
confirmada, brazos, controles control_revuelto/
frecuencia/constante, retenido_ood sellado, presupuesto
de bytes a igual coste, metrica_secundaria pureza con
umbral de metrica secundaria declarado en la clausula
1, umbral_numerico identico, checkpoint
results-correccion9.json, parada y veredicto honesto.
Fuera de la cadena, sin_tocar_cadena, ronda 187 intacta,
sin_push, sin commit, nada encolado a la cadena; la
cadena elige. mcp validate_plan kind='lateral' antes de
medir. Riesgos: equilibrar por familia verdadera es
diseno de prueba declarado, no distribucion natural del
espanol; si aun asi controles > 20% o nivel 1 cae,
veredicto honesto; la ley depende del grupo del codigo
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
